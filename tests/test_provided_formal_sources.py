import json
from pathlib import Path
import tempfile
from unittest.mock import patch

from test_literature_identity import OfflineTestCase, record, load_agent_without_llm
from utils.literature_resolution import resolve_candidate
from utils.paper_metadata import bibtex, citation_map
from utils.scholar_utils import PaperLookupResult


def formal_source(**updates):
    url = "https://publisher.example/record/test#page=1"
    source = dict(title=record()["title"], authors=["Alice Example"], year=2026,
                  identifiers={"doi": "10.5555/test"}, journal="Verified Journal", volume="12", pages="1-4",
                  publication_date="2026-11", source_urls=[url], abstract="Formally published evidence and its limitations.",
                  abstract_source={"source_type": "formal_abstract", "provider": "publisher_pdf", "source_url": url,
                                   "version": "version_of_record", "source_locator": "Physical page1, Abstract"},
                  verification={**{k: True for k in ["source", "identifiers", "title", "authors", "publication_date"]},
                                "evidence": {"source_url": url, "locator": "Physical page1, title/authors/date/abstract"}})
    source.update(updates)
    return source


def candidate():
    return {"title": record()["title"], "year": 2026, "authors": ["Alice Example"], "doi": "10.5555/test"}


class VerifiedProvidedSourceTests(OfflineTestCase):
    def resolve(self, source, status="api_error", paper=None, cutoff="2026-12-04"):
        result = PaperLookupResult(status, paper, attempts=[{"method": "title", "status": status, "http_status": 429}])
        with patch("utils.literature_resolution.s2_resolve_paper", return_value=result):
            return resolve_candidate(candidate(), cutoff, source_records=[source])

    def test_official_handoff_survives_s2_outage_without_claiming_s2_success(self):
        for status in ["api_error", "no_results", "title_mismatch"]:
            stored, receipt = self.resolve(formal_source(), status)
            self.assertEqual(stored["reading_status"], "abstract_available")
            self.assertEqual(receipt["status"], status)
            self.assertEqual(stored["provider_status"]["semantic_scholar"], status)
            self.assertEqual(receipt["attempts"][0]["http_status"], 429)
            self.assertNotIn("s2_id", stored["identifiers"])
            self.assertEqual(stored["publication_date"], "2026-11")
            self.assertTrue(stored["citation_key"].startswith("Formal"))
            exported = citation_map([stored])[stored["citation_key"]]
            self.assertEqual(exported["metadata_source"]["source_url"], formal_source()["abstract_source"]["source_url"])
            self.assertIn("doi={10.5555/test}", bibtex([stored]))

    def test_incomplete_or_unverified_sources_remain_pending_metadata(self):
        for change in [{"verification": {}}, {"authors": []}, {"journal": ""}, {"publication_date": None}]:
            stored, receipt = self.resolve(formal_source(**change))
            self.assertIsNone(stored)
            self.assertEqual(receipt["reading_status"], "pending_metadata")
            self.assertTrue(receipt["provided_source_attempts"])

    def test_wrong_source_identity_and_signed_unit_do_not_bypass_s2_outage(self):
        changes = [{"identifiers": {"doi": "10.5555/other"}}, {"title": "Unrelated spectroscopic engineering"},
                   {"authors": ["Bob Different"]}, {"title": record()["title"] + ". Reply.", "authors": ["Bob Different"]}]
        for change in changes:
            stored, receipt = self.resolve(formal_source(**change))
            self.assertIsNone(stored)
            self.assertEqual(receipt["status"], "api_error")

    def test_author_explanation_is_not_a_formal_abstract_even_with_verification_flags(self):
        source = formal_source()
        source["abstract_source"]["source_type"] = "author_explanation"
        stored, receipt = self.resolve(source)
        self.assertIsNone(stored)
        self.assertEqual(receipt["provided_source_attempts"][0]["status"], "not_a_formal_source")

    def test_evidence_must_point_to_the_same_formal_source(self):
        source = formal_source(); source["verification"]["evidence"]["source_url"] = "https://other.example/explanation"
        self.assertIsNone(self.resolve(source)[0])

    def test_formal_source_url_requires_a_host_and_no_userinfo(self):
        for url in ["https:broken", "https:///record", "https://reader:secret@publisher.example/record",
                    "https://publisher.example:invalid/record", "https://publisher.example:99999/record"]:
            source = formal_source()
            source["abstract_source"]["source_url"] = url
            source["verification"]["evidence"]["source_url"] = url
            stored, receipt = self.resolve(source)
            self.assertIsNone(stored)
            self.assertEqual(receipt["provided_source_attempts"][0]["status"], "not_a_formal_source")

    def test_multiple_dates_refine_precision_without_losing_source_evidence(self):
        sources = [formal_source(publication_date="2026-11"), formal_source(publication_date="2026-11-12")]
        with patch("utils.literature_resolution.s2_resolve_paper", return_value=PaperLookupResult("api_error")):
            stored, receipt = resolve_candidate(candidate(), "2026-12-04", source_records=sources)
        self.assertEqual(stored["publication_date"], "2026-11-12")
        self.assertEqual([x["publication_date"] for x in stored["metadata_source"]["supporting_sources"]],
                         ["2026-11", "2026-11-12"])
        self.assertTrue(all(x["verification"]["evidence"] for x in stored["metadata_source"]["supporting_sources"]))

    def test_contradictory_formal_dates_do_not_silently_pick_the_first(self):
        sources = [formal_source(publication_date="2026-11-11"), formal_source(publication_date="2026-11-12")]
        for cutoff in ["2026-12-04", "2026-11-11"]:
            with patch("utils.literature_resolution.s2_resolve_paper", return_value=PaperLookupResult("api_error")):
                stored, receipt = resolve_candidate(candidate(), cutoff, source_records=sources)
            self.assertIsNone(stored)
            self.assertEqual(receipt["provided_source_attempts"][-1]["status"], "conflicting_formal_publication_dates")

    def test_verified_missing_abstract_is_pending_without_fabrication(self):
        source = formal_source(abstract="")
        source["metadata_source"] = source.pop("abstract_source")
        source["metadata_source"]["source_type"] = "formal_record"
        stored, receipt = self.resolve(source)
        self.assertEqual(stored["reading_status"], "pending_full_text")
        self.assertEqual(stored["pending_reason"], "verified_source_missing_abstract")
        self.assertEqual(stored["abstract"], "")
        self.assertEqual(citation_map([stored]), {})

    def test_month_precision_does_not_invent_a_day_or_widen_historical_cutoff(self):
        for cutoff, expected in [("2026-10-31", "date_filtered"), ("2026-11-15", "date_unknown")]:
            stored, receipt = self.resolve(formal_source(), cutoff=cutoff)
            self.assertIsNone(stored)
            self.assertEqual(receipt["provided_source_attempts"][0]["status"], expected)

    def test_explicit_s2_conflicts_and_cutoff_rejections_are_not_overridden(self):
        for status in ["identity_conflict", "candidate_author_conflict", "date_filtered", "invalid_cutoff"]:
            stored, receipt = self.resolve(formal_source(), status)
            self.assertIsNone(stored)
            self.assertNotIn("provided_source_attempts", receipt)

    def test_verified_date_fills_only_unknown_s2_date_and_preserves_original_record(self):
        original = record(publicationDate=None)
        source = formal_source(publication_date="2026-06-15", abstract="")
        source["metadata_source"] = source.pop("abstract_source"); source["metadata_source"]["source_type"] = "formal_record"
        stored, receipt = self.resolve(source, "date_unknown", original)
        self.assertEqual(stored["publication_date"], "2026-06-15")
        self.assertIsNone(original["publicationDate"])
        self.assertIsNone(receipt["returned_record"]["publicationDate"])
        self.assertEqual(receipt["status"], "date_unknown")
        self.assertEqual(stored["identifiers"]["s2_id"], original["paperId"])
        self.assertEqual(stored["abstract"], original["abstract"])
        self.assertEqual(stored["metadata_source"]["fields"], ["publication_date"])
        rejected, history = self.resolve(source, "date_unknown", original, "2026-01-01")
        self.assertIsNone(rejected)
        self.assertEqual(history["provided_source_attempts"][0]["status"], "date_filtered")
        explicit, receipt = self.resolve(source, "date_unknown", record(publicationDate="2026-08-01"))
        self.assertIsNone(explicit)
        self.assertNotIn("provided_source_attempts", receipt)

    def test_date_source_must_also_match_the_resolved_signed_record(self):
        request = candidate(); request.pop("authors")
        source = formal_source(authors=["Bob Different"], publication_date="2026-06-15")
        lookup = PaperLookupResult("date_unknown", record(publicationDate=None))
        with patch("utils.literature_resolution.s2_resolve_paper", return_value=lookup):
            stored, receipt = resolve_candidate(request, "2026-12-04", source_records=[source])
        self.assertIsNone(stored)
        self.assertEqual(receipt["provided_source_attempts"][-1]["status"], "resolved_record_author_conflict")

    def test_actual_agent_accepts_verified_source_with_api_error_provenance(self):
        module = load_agent_without_llm()
        with tempfile.TemporaryDirectory() as out:
            path = Path(out) / "sources.json"; path.write_text(json.dumps([formal_source()]), encoding="utf8")
            agent = module.HybridLiteratureAgent("missing", "missing", "missing", "missing", out, source_records_path=str(path))
            failed = PaperLookupResult("api_error", attempts=[{"method": "title", "status": "api_error", "http_status": 429}])
            with patch("utils.literature_resolution.s2_resolve_paper", return_value=failed):
                papers = {}; agent._enrich_and_register_paper(candidate(), {"section": "Introduction"}, papers, "2026-12-04")
            self.assertEqual(len(papers), 1)
            stored = next(iter(papers.values()))
            self.assertEqual(stored.provider_status, {"semantic_scholar": "api_error"})
            self.assertEqual(stored.metadata_source["source_type"], "formal_publication")
            self.assertNotIn("s2_id", stored.identifiers)
