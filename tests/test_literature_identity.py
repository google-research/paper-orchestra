"""No credentials, network, model, LaTeX, or plotting are used by these tests."""
import contextlib
import importlib
import io
import json
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import requests
import utils.literature_resolution  # import before temporary SDK stubs restore sys.modules
from utils.paper_metadata import build_paper_record, identifiers_for, citation_map, bibtex, merge_paper_records, find_record_key
from utils.scholar_utils import s2_resolve_paper, PaperLookupResult


def record(**updates):
    paper = dict(paperId="a" * 40, title="Reliable cardiovascular evidence",
                 authors=[{"name": "Alice Example"}], year=2026, publicationDate="2026-11-04",
                 abstract="Observed evidence, including its material limitations.",
                 externalIds={"DOI": "10.5555/test", "PubMed": "12345"},
                 url="https://www.semanticscholar.org/paper/" + "a" * 40,
                 venue="Example Journal")
    paper.update(updates)
    return paper


def response(data=None, status=200):
    result = Mock(status_code=status)
    result.json.return_value = data
    return result


class OfflineTestCase(unittest.TestCase):
    def setUp(self):
        self.network_guard = patch("requests.sessions.Session.request", side_effect=AssertionError("Network forbidden in unit tests"))
        self.network_guard.start()
        self.addCleanup(self.network_guard.stop)


class ResolutionTests(OfflineTestCase):
    def test_doi_lookup_precedes_title_search(self):
        session = Mock(); session.get.return_value = response(record())
        result = s2_resolve_paper(record()["title"], identifiers={"doi": "https://doi.org/10.5555/TEST"}, session=session)
        self.assertEqual(result.status, "matched")
        self.assertEqual(result.method, "DOI")
        self.assertEqual(session.get.call_count, 1)
        self.assertIn("DOI%3A10.5555%2Ftest", session.get.call_args.args[0])

    def test_404_falls_back_to_title_without_losing_id_constraint(self):
        session = Mock(); session.get.side_effect = [response(status=404), response({"data": [record()]})]
        result = s2_resolve_paper(record()["title"], identifiers={"doi": "10.5555/test"}, session=session)
        self.assertEqual((result.status, result.method), ("matched", "title"))
        self.assertEqual(result.attempts[0]["status"], "no_results")

    def test_title_fallback_cannot_replace_a_conflicting_doi(self):
        session = Mock(); session.get.side_effect = [response(status=404), response({"data": [record(externalIds={"DOI": "10.5555/other"})]})]
        result = s2_resolve_paper(record()["title"], identifiers={"doi": "10.5555/test"}, session=session)
        self.assertEqual(result.status, "identity_conflict")
        self.assertIsNone(result.paper)

    def test_shared_doi_does_not_overwrite_different_signed_title(self):
        session = Mock(); session.get.return_value = response(record(title="Authors reply about unrelated spectroscopy"))
        result = s2_resolve_paper(record()["title"], identifiers={"doi": "10.5555/test"}, session=session)
        self.assertEqual(result.status, "candidate_title_conflict")
        self.assertIsNotNone(result.paper)  # returned evidence retained for diagnosis

    def test_shared_doi_with_disjoint_authors_is_not_silently_merged(self):
        session = Mock(); session.get.return_value = response(record())
        result = s2_resolve_paper(record()["title"], authors=["Bob Different"], identifiers={"doi": "10.5555/test"}, session=session)
        self.assertEqual(result.status, "candidate_author_conflict")

    def test_reply_marker_requires_signed_unit_confirmation_even_when_base_title_matches(self):
        session = Mock(); session.get.return_value = response(record(title=record()["title"] + ". Reply."))
        result = s2_resolve_paper(record()["title"], identifiers={"doi": "10.5555/test"}, session=session)
        self.assertEqual(result.status, "candidate_source_unit_conflict")

    def test_surname_initial_order_is_not_a_false_author_conflict(self):
        session = Mock(); session.get.return_value = response(record())
        result = s2_resolve_paper(record()["title"], authors=["Example A"], identifiers={"doi": "10.5555/test"}, session=session)
        self.assertEqual(result.status, "matched")

    def test_429_is_api_failure_and_does_not_trigger_more_requests(self):
        session = Mock(); session.get.return_value = response(status=429)
        result = s2_resolve_paper(record()["title"], identifiers={"doi": "10.5555/test"}, session=session)
        self.assertEqual(result.status, "api_error")
        self.assertEqual(result.attempts[0]["http_status"], 429)
        self.assertEqual(session.get.call_count, 1)

    def test_timeout_and_invalid_json_are_not_no_results(self):
        for failure in [requests.Timeout("do not expose request credentials"), ValueError("bad json")]:
            session = Mock()
            if isinstance(failure, requests.RequestException):
                session.get.side_effect = failure
            else:
                session.get.return_value = response(); session.get.return_value.json.side_effect = failure
            result = s2_resolve_paper("a title", session=session)
            self.assertEqual(result.status, "api_error")
            self.assertNotIn("credentials", json.dumps(result.attempts))

    def test_no_result_and_title_mismatch_are_distinct(self):
        session = Mock(); session.get.return_value = response({"data": []})
        self.assertEqual(s2_resolve_paper("other", session=session).status, "no_results")
        session.get.return_value = response({"data": [record()]})
        self.assertEqual(s2_resolve_paper("unrelated spectroscopy", session=session).status, "title_mismatch")

    def test_month_cutoff_is_inclusive_without_admitting_future_month(self):
        session = Mock(); session.get.return_value = response({"data": [record()]})
        self.assertEqual(s2_resolve_paper(record()["title"], cutoff_date="2026-11", session=session).status, "matched")
        self.assertEqual(s2_resolve_paper(record()["title"], cutoff_date="2026-11-01", session=session).status, "date_filtered")

    def test_uncertain_date_and_invalid_cutoff_are_explicit(self):
        session = Mock(); session.get.return_value = response({"data": [record(publicationDate=None)]})
        self.assertEqual(s2_resolve_paper(record()["title"], cutoff_date="2026-06", session=session).status, "date_unknown")
        session.reset_mock()
        self.assertEqual(s2_resolve_paper("x", cutoff_date="2026-99", session=session).status, "invalid_cutoff")
        session.get.assert_not_called()

    def test_id_urls_normalize_without_guessing_a_publisher_id(self):
        ids = identifiers_for({}, ["https://doi.org/10.5555/TEST?source=search", "https://pubmed.ncbi.nlm.nih.gov/12345/", "https://pmc.ncbi.nlm.nih.gov/articles/PMC98765/", "https://publisher.example/article/777"])
        self.assertEqual(ids, {"doi": "10.5555/test", "pmid": "12345", "pmcid": "98765"})

    def test_import_does_not_print_a_key(self):
        with patch.dict(os.environ, {"SEMANTIC_SCHOLAR_API_KEY": "TEST_SECRET_NOT_A_REAL_KEY"}):
            with contextlib.redirect_stdout(io.StringIO()) as output:
                import utils.scholar_utils as module
                importlib.reload(module)
            self.assertNotIn("TEST_SECRET", output.getvalue())
        importlib.reload(module)


class HandoffTests(OfflineTestCase):
    def build(self, paper=None, sources=()):
        paper = paper or record()
        return build_paper_record(paper, {"title": paper["title"], "year": paper["year"]}, "Introduction", "Example2026Evidence", "DOI", sources)

    def source(self, **updates):
        source = dict(title=record()["title"], identifiers={"doi": "10.5555/test"}, abstract="Verbatim formal abstract.", abstract_source={"source_type": "formal_abstract", "source_url": "https://pubmed.ncbi.nlm.nih.gov/12345/"})
        source.update(updates); return source

    def test_missing_abstract_is_pending_with_identity_and_fulltext_route(self):
        result = self.build(record(abstract=None, openAccessPdf={"url": "https://repository.example/paper.pdf"}))
        self.assertEqual(result["reading_status"], "pending_full_text")
        self.assertEqual(result["identifiers"]["doi"], "10.5555/test")
        self.assertEqual(len(result["full_text_sources"]), 1)
        self.assertEqual(citation_map([result]), {})

    def test_same_identity_formal_source_recovers_abstract_with_provenance(self):
        result = self.build(record(abstract=None), [self.source()])
        self.assertEqual(result["reading_status"], "abstract_available")
        self.assertEqual(result["abstract_source"]["source_type"], "formal_abstract")
        self.assertEqual(result["abstract"], "Verbatim formal abstract.")

    def test_author_summary_never_becomes_formal_abstract(self):
        source = self.source(abstract_source={"source_type": "author_explanation", "source_url": "https://author.example/summary"})
        self.assertEqual(self.build(record(abstract=None), [source])["reading_status"], "pending_full_text")

    def test_different_doi_or_source_unit_cannot_supply_an_abstract(self):
        for source in [self.source(identifiers={"doi": "10.5555/other"}), self.source(title="Unrelated author reply"), self.source(title=None)]:
            self.assertEqual(self.build(record(abstract=None), [source])["reading_status"], "pending_full_text")

    def test_signed_reply_overlay_cannot_supply_abstract_or_routes_under_shared_doi(self):
        title = "Aspirin after PCI in Acute Coronary Syndromes"
        paper = record(title=title, abstract=None, authors=[{"name": "Li"}, {"name": "Ge Zhang"}, {"name": "Liu"}])
        source = self.source(title=title + ". Reply.",
                             abstract="SYNTHETIC NEGATIVE TEST MARKER, not a real abstract",
                             full_text_sources=[{"url": "https://example.test/reply", "source_type": "test"}])
        result = self.build(paper, [source])
        self.assertEqual(result["reading_status"], "pending_full_text")
        self.assertEqual(result["full_text_sources"], [])
        self.assertEqual(result["source_handoff_diagnostics"][0]["status"], "handoff_source_unit_conflict")

    def test_provider_abstract_is_preserved_in_full(self):
        abstract = "Known evidence. " * 300 + "Material limitation at the end."
        result = self.build(record(abstract=abstract))
        self.assertGreater(len(result["abstract"]), 1500)
        self.assertTrue(result["abstract"].endswith("Material limitation at the end."))
        self.assertEqual(result["abstract_source"]["source_type"], "provider_abstract")

    def test_s2_pubmedcentral_id_provides_route_without_abstract_fallback(self):
        result = self.build(record(externalIds={"DOI": "10.5555/test", "PubMedCentral": "PMC98765"}))
        self.assertEqual(result["identifiers"]["pmcid"], "98765")
        self.assertTrue(any(r["url"] == "https://pmc.ncbi.nlm.nih.gov/articles/PMC98765/" and r["content_status"] == "not_read"
                            for r in result["full_text_sources"]))

    def test_provider_pdf_field_does_not_prove_a_doi_landing_is_a_pdf(self):
        result = self.build(record(openAccessPdf={"url": "https://doi.org/10.5555/test"}))
        self.assertEqual(result["full_text_sources"][0]["source_type"], "provider_open_access_link")
        self.assertEqual(result["full_text_sources"][0]["content_type"], "unverified")

    def test_citation_outputs_retain_ids_and_formal_source(self):
        result = self.build(record(abstract=None), [self.source()])
        text = bibtex([result]); citations = citation_map([result])
        self.assertIn("doi={10.5555/test}", text)
        self.assertIn("pmid={12345}", text)
        self.assertIn("s2id={" + "a" * 40 + "}", text)
        self.assertIn("url={https://doi.org/10.5555/test}", text)
        self.assertEqual(citations[result["citation_key"]]["abstract_source"]["source_type"], "formal_abstract")

    def test_same_identity_promotion_preserves_provenance_sections_and_cannot_downgrade(self):
        pending = self.build(record(abstract=None))
        ready = self.build(); ready["found_in_section"] = "Related Work"
        pending["source_urls"].append("https://repository.example/first-source")
        promoted, status = merge_paper_records(pending, ready)
        self.assertEqual(status, "duplicate_upgraded_evidence")
        self.assertEqual(promoted["reading_status"], "abstract_available")
        self.assertEqual(promoted["found_in_sections"], ["Introduction", "Related Work"])
        self.assertIn("https://repository.example/first-source", promoted["source_urls"])
        retained, status = merge_paper_records(promoted, pending)
        self.assertEqual(retained["abstract"], ready["abstract"])
        self.assertIsNone(retained["pending_reason"])

    def test_new_doi_alias_finds_the_existing_s2_identity(self):
        old = self.build(record(externalIds={}))
        new = self.build()
        self.assertEqual(find_record_key({"s2:first": old}, new), "s2:first")


def load_agent_without_llm():
    # Stub only the external model SDK boundary; exercise the real agent code.
    sdk = types.ModuleType("google.genai")
    sdk.types = types.SimpleNamespace(Tool=lambda **kw: kw, GoogleSearch=lambda: object())
    google = types.ModuleType("google"); google.genai = sdk
    gemini = types.ModuleType("utils.gemini_utils")
    gemini.call_gemini_with_contents = Mock(side_effect=AssertionError("A model call is forbidden in metadata tests"))
    gemini.parse_gemini_latex_results = lambda value: value
    with patch.dict("sys.modules", {"google": google, "google.genai": sdk, "utils.gemini_utils": gemini}):
        return importlib.import_module("methods.agents.literature_review_agent")


class AgentIntegrationTests(OfflineTestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_agent_without_llm()

    def test_agent_keeps_pending_and_records_original_conflicting_candidate(self):
        with tempfile.TemporaryDirectory() as out:
            agent = self.module.HybridLiteratureAgent("missing", "missing", "missing", "missing", out)
            agent.formal_abstract_reader = Mock()
            agent.formal_abstract_reader.resolve.return_value = types.SimpleNamespace(status="no_abstract", record=None, attempts=[])
            papers = {}
            with patch("utils.literature_resolution.s2_resolve_paper", return_value=PaperLookupResult("matched", record(abstract=None), "DOI")):
                agent._enrich_and_register_paper({"title": record()["title"], "year": 2026, "doi": "10.5555/test"}, {"section": "Introduction"}, papers, None)
            self.assertEqual(next(iter(papers.values())).reading_status, "pending_full_text")
            self.assertEqual(next(iter(papers.values())).pending_reason, "no_abstract")
            candidate = {"title": "Different signed letter", "year": 2026, "doi": "10.5555/test"}
            with patch("utils.literature_resolution.s2_resolve_paper", return_value=PaperLookupResult("candidate_title_conflict", record(), "DOI")):
                agent._enrich_and_register_paper(candidate, {"section": "Introduction"}, papers, None)
            self.assertEqual(agent.lookup_events[-1]["candidate"], candidate)
            self.assertIsNotNone(agent.lookup_events[-1]["returned_record"])
            self.assertEqual(len(papers), 1)

    def test_pending_only_run_saves_receipts_before_stopping_model_stage(self):
        with tempfile.TemporaryDirectory() as out:
            agent = self.module.HybridLiteratureAgent("missing", "missing", "missing", "missing", out)
            outline = Path(out) / "outline.json"; outline.write_text("{}", encoding="utf8")
            def seed(tasks, outline, registry, processed, cutoff):
                data = build_paper_record(record(abstract=None), {}, "Introduction", "Example2026", "DOI")
                registry["doi:10.5555/test"] = self.module.PaperData(**data)
            with patch.object(agent, "_execute_tasks_in_parallel", side_effect=seed):
                with self.assertRaisesRegex(ValueError, "No verified abstracts"):
                    agent.run(str(outline))
            self.assertEqual(len(json.loads((Path(out) / "pending_full_text.json").read_text())), 1)
            self.assertTrue((Path(out) / "lookup_diagnostics.json").exists())

    def test_actual_agent_promotes_pending_after_a_later_same_identity_success(self):
        with tempfile.TemporaryDirectory() as out:
            agent = self.module.HybridLiteratureAgent("missing", "missing", "missing", "missing", out)
            agent.formal_abstract_reader = Mock()
            agent.formal_abstract_reader.resolve.return_value = types.SimpleNamespace(status="api_error", record=None, attempts=[])
            registry = {}; candidate = {"title": record()["title"], "year": 2026, "doi": "10.5555/test"}
            with patch("utils.literature_resolution.s2_resolve_paper", side_effect=[PaperLookupResult("matched", record(abstract=None), "DOI"), PaperLookupResult("matched", record(), "DOI")]):
                agent._enrich_and_register_paper(candidate, {"section": "Introduction"}, registry, None)
                self.assertEqual(next(iter(registry.values())).pending_reason, "api_error")
                agent._enrich_and_register_paper(candidate, {"section": "Related Work"}, registry, None)
            self.assertEqual(len(registry), 1)
            stored = next(iter(registry.values()))
            self.assertEqual(stored.reading_status, "abstract_available")
            self.assertEqual(stored.found_in_sections, ["Introduction", "Related Work"])
            self.assertEqual(agent.lookup_events[-1]["status"], "duplicate_upgraded_evidence")

    def test_metadata_cli_uses_the_same_promotion_rule(self):
        import literature_metadata_cli
        with tempfile.TemporaryDirectory() as out:
            candidates = Path(out) / "candidates.json"; candidates.write_text('[{}, {}]', encoding="utf8")
            pending = build_paper_record(record(abstract=None), {}, "Introduction", "Key", "DOI")
            ready = build_paper_record(record(), {}, "Related Work", "Key", "DOI")
            with patch("sys.argv", ["metadata", "--candidates", str(candidates), "--output_dir", out]):
                with patch.object(literature_metadata_cli, "resolve_candidate", side_effect=[(pending, {}), (ready, {})]):
                    literature_metadata_cli.main()
            self.assertEqual(len(json.loads((Path(out) / "citation_map.json").read_text())), 1)
            self.assertEqual(json.loads((Path(out) / "pending_full_text.json").read_text()), [])


if __name__ == "__main__":
    unittest.main()
