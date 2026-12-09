# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from methods.agents.extension_planning_agent import (
    ExtensionPlanningAgent, assessment_context, cutoff_boundary, publication_interval,
    temporal_classification, validate_roadmap,
)
from tests.test_paper_assessment import workflow_config
from utils.literature_cache import LiteratureCache
from utils.llm_adapters import InvalidOutputError
from utils.scholar_utils import CitationResolutionError, ScholarlySearchError


def source_assessment() -> dict:
    return {
        "summary": [{"id": "S0001", "statement": "A comparison is reported."}],
        "contributions": [], "findings": [],
    }


def paper_record(**overrides) -> dict:
    return {
        "paperId": "https://openalex.org/W123", "title": "Repeated measurement study",
        "authors": [{"name": "Example Researcher"}], "year": 2024,
        "publicationDate": "2024-06-01", "abstract": "We evaluate measurement stability.",
        "url": "https://doi.org/10.example/study", **overrides,
    }


def roadmap_output(*, literature: bool = True) -> dict:
    return {
        "comparisons": [{
            "literature_id": "L0001", "source_id": "S0001",
            "statement": "The abstract describes a stability evaluation.",
            "quote": "We evaluate measurement stability.",
        }] if literature else [],
        "items": [{
            "id": "E1", "source_ids": ["S0001"],
            "proposed_contribution": "Evaluate robustness under repeated measurements.",
            "difference_from_reported_work": "Extend the reported comparison to repeated trials.",
            "literature_ids": ["L0001"] if literature else [],
            "evidence_limits": "Abstract only; full-paper support and proposed results remain unverified.",
            "required_work": ["Collect repeated trials and compare variance."],
            "success_criteria": ["Report uncertainty intervals under the same evaluation protocol."],
            "priority": "high", "depends_on": [],
            "journal_guidance": "Not supplied; suitability unassessed.",
        }],
    }


class ExtensionPlanningTests(unittest.TestCase):
    def test_strict_cutoff_and_uncertain_historical_dates(self):
        boundary = cutoff_boundary("2026-12")
        self.assertEqual(publication_interval({"publicationDate": "2026-12-01"})[0], boundary)
        interval = publication_interval({"year": 2024})
        self.assertEqual(temporal_classification(interval, date(2024, 6, 1)), "unknown")
        self.assertEqual(temporal_classification(interval, date(2025, 1, 1)), "available_at_publication")
        self.assertEqual(temporal_classification(interval, date(2023, 1, 1)), "subsequent")
        self.assertEqual(temporal_classification(interval, None), "unknown")
        for value in ("2026-1", "2026-13", "0000-01"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                cutoff_boundary(value)
        with self.assertRaises(InvalidOutputError):
            publication_interval({"publicationDate": "2024-02-31"})

    def test_discovery_uses_selected_backend_and_reuses_successful_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            agent = ExtensionPlanningAgent(workflow_config(), LiteratureCache(Path(directory)))
            with patch(
                "methods.agents.extension_planning_agent.search_openalex_papers",
                return_value=[paper_record()],
            ) as search, patch(
                "methods.agents.extension_planning_agent.generate_for_agent",
                side_effect=[
                    SimpleNamespace(output={"queries": ["measurement stability"]}),
                    SimpleNamespace(output=roadmap_output()),
                ] * 2,
            ):
                for _ in range(2):
                    literature, unresolved, roadmap = agent.run(
                        source_assessment(), cutoff="2026-12",
                        publication_date=date(2023, 1, 1), on_progress=lambda *_: None,
                    )
            search.assert_called_once_with("measurement stability", limit=5)
            self.assertEqual(literature["papers"][0]["historical_classification"], "subsequent")
            self.assertEqual(literature["papers"][0]["evidence_scope"], "abstract_only")
            self.assertEqual(unresolved["status"], "citations_resolved")
            self.assertTrue(roadmap["requires_researcher_approval"])
            self.assertEqual(roadmap["journal_policy_status"], "not_assessed")

    def test_cutoff_boundary_and_year_only_ambiguity_become_persisted_misses(self):
        with tempfile.TemporaryDirectory() as directory, patch(
            "methods.agents.extension_planning_agent.generate_for_agent",
            side_effect=[
                SimpleNamespace(output={"queries": ["stability"]}),
                SimpleNamespace(output=roadmap_output(literature=False)),
            ],
        ), patch.object(
            ExtensionPlanningAgent, "_search", return_value=[
                paper_record(publicationDate="2026-12-01"),
                paper_record(paperId="other", publicationDate=None, year=2026),
            ],
        ):
            agent = ExtensionPlanningAgent(workflow_config(), LiteratureCache(Path(directory)))
            literature, unresolved, _ = agent.run(
                source_assessment(), cutoff="2026-12", on_progress=lambda *_: None,
            )
        self.assertEqual(literature["papers"], [])
        self.assertEqual(unresolved["status"], "partial_assessment")
        self.assertTrue(any(
            issue["reason"] == "not_verified_before_cutoff"
            for issue in unresolved["unresolved_citations"]
        ))

    def test_citation_misses_persist_before_later_service_failure(self):
        snapshots = []
        with tempfile.TemporaryDirectory() as directory, patch(
            "methods.agents.extension_planning_agent.generate_for_agent",
            return_value=SimpleNamespace(output={"queries": ["one", "two"]}),
        ), patch.object(
            ExtensionPlanningAgent, "_search",
            side_effect=[[paper_record(abstract=None)], ScholarlySearchError("HTTP 429")],
        ), patch(
            "methods.agents.extension_planning_agent.fetch_openalex_arxiv_abstract",
            side_effect=CitationResolutionError("no linked evidence"),
        ):
            agent = ExtensionPlanningAgent(workflow_config(), LiteratureCache(Path(directory)))
            with self.assertRaises(ScholarlySearchError):
                agent.run(
                    source_assessment(), cutoff="2026-12",
                    on_progress=lambda literature, unresolved: snapshots.append(copy.deepcopy(unresolved)),
                )
        self.assertTrue(snapshots[-1]["unresolved_citations"])
        self.assertEqual(snapshots[-1]["status"], "discovery_in_progress")

    def test_roadmap_rejects_bad_evidence_unknown_ids_and_dependency_cycles(self):
        papers = [{"id": "L0001", "abstract": paper_record()["abstract"]}]
        for invalid in ("quote", "source", "literature", "cycle", "duplicate"):
            output = roadmap_output()
            if invalid == "quote":
                output["comparisons"][0]["quote"] = "Unreported numerical result."
            elif invalid == "source":
                output["items"][0]["source_ids"] = ["F9999"]
            elif invalid == "literature":
                output["items"][0]["literature_ids"] = ["L9999"]
            elif invalid == "cycle":
                output["items"][0]["depends_on"] = ["E1"]
            else:
                output["items"].append(copy.deepcopy(output["items"][0]))
            with self.subTest(invalid=invalid), self.assertRaises(InvalidOutputError):
                validate_roadmap(output, {"S0001"}, papers)

    def test_malformed_provider_metadata_is_fatal_not_an_empty_success(self):
        with tempfile.TemporaryDirectory() as directory, patch(
            "methods.agents.extension_planning_agent.generate_for_agent",
            return_value=SimpleNamespace(output={"queries": ["stability"]}),
        ), patch.object(
            ExtensionPlanningAgent, "_search", return_value=[paper_record(authors="invalid")],
        ):
            agent = ExtensionPlanningAgent(workflow_config(), LiteratureCache(Path(directory)))
            with self.assertRaises(InvalidOutputError):
                agent.run(source_assessment(), cutoff="2026-12", on_progress=lambda *_: None)

    def test_semantic_scholar_and_google_keep_discovery_separate_from_synthesis(self):
        for backend in ("semantic_scholar", "gemini_google"):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as directory, patch(
                "methods.agents.extension_planning_agent.search_scholarly_papers",
                return_value=[paper_record()],
            ) as scholar, patch(
                "utils.llm_backend_utils.call_llm_with_text_prompt",
                return_value={"parsed_response": {"titles": [paper_record()["title"]]}},
            ) as google:
                agent = ExtensionPlanningAgent(
                    workflow_config(backend), LiteratureCache(Path(directory)),
                )
                records = agent._search("measurement", "2026-12")
                self.assertEqual(records[0]["paperId"], paper_record()["paperId"])
                if backend == "semantic_scholar":
                    google.assert_not_called()
                    scholar.assert_called_once_with("measurement", limit=5)
                else:
                    google.assert_called_once()
                    self.assertIn("tools", google.call_args.kwargs["generation_configs"])
                    scholar.assert_called_once_with(paper_record()["title"], limit=3)

    def test_planning_context_budget_includes_json_container_and_separators(self):
        item = {"id": "S0001", "statement": ""}
        item["statement"] = "x" * (24000 - len(json.dumps([item], ensure_ascii=False)))
        assessment = {
            "summary": [item, {"id": "S0002", "statement": "More evidence."}],
            "contributions": [], "findings": [],
        }
        selected, omitted = assessment_context(assessment)
        self.assertLessEqual(len(json.dumps(selected, ensure_ascii=False)), 24000)
        self.assertEqual(omitted, ["S0002"])
        item["statement"] += "x"
        selected, omitted = assessment_context(assessment)
        self.assertLessEqual(len(json.dumps(selected, ensure_ascii=False)), 24000)
        self.assertEqual(omitted, ["S0001"])

    def test_google_does_not_arbitrarily_resolve_ambiguous_exact_titles(self):
        with tempfile.TemporaryDirectory() as directory, patch(
            "methods.agents.extension_planning_agent.search_scholarly_papers",
            return_value=[paper_record(), paper_record(paperId="different-paper")],
        ), patch(
            "utils.llm_backend_utils.call_llm_with_text_prompt",
            return_value={"parsed_response": {"titles": [paper_record()["title"]]}},
        ):
            agent = ExtensionPlanningAgent(
                workflow_config("gemini_google"), LiteratureCache(Path(directory)),
            )
            records = agent._search("measurement", "2026-12")
        self.assertEqual(len(records), 1)
        self.assertIsNone(records[0]["paperId"])


if __name__ == "__main__":
    unittest.main()
