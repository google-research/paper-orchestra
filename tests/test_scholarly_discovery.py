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

import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from utils.scholar_utils import ScholarlySearchError, search_scholarly_papers
from utils.workflow_config import resolve_workflow_config
from methods.agents.literature_review_agent import HybridLiteratureAgent


class ScholarlyDiscoveryTests(unittest.TestCase):
    def test_search_returns_provider_records_and_preserves_task_size(self):
        records = [{"paperId": "id", "title": "Example", "year": 2020}]
        with patch("utils.scholar_utils.requests.get") as get:
            get.return_value.status_code = 200
            get.return_value.json.return_value = {"data": records}
            result = search_scholarly_papers("example query", limit=1)
        self.assertEqual(result, records)
        self.assertEqual(get.call_args.kwargs["params"]["limit"], 1)

    def test_search_errors_are_explicit_and_do_not_echo_query(self):
        with patch("utils.scholar_utils.requests.get") as get, \
             patch("utils.scholar_utils.time.sleep"):
            get.return_value.status_code = 429
            with self.assertRaises(ScholarlySearchError) as caught:
                search_scholarly_papers("private research query")
            self.assertEqual(get.call_count, 4)
        self.assertIn("429", str(caught.exception))
        self.assertNotIn("private research query", str(caught.exception))

    def test_search_retries_rate_limit_using_retry_after(self):
        from unittest.mock import Mock

        limited = Mock(status_code=429, headers={"Retry-After": "2"})
        success = Mock(status_code=200)
        success.json.return_value = {"data": [{"paperId": "id"}]}
        with patch("utils.scholar_utils.requests.get", side_effect=[limited, success]) as get, \
             patch("utils.scholar_utils.time.sleep") as sleep:
            self.assertEqual(search_scholarly_papers("query"), [{"paperId": "id"}])
        self.assertEqual(get.call_count, 2)
        sleep.assert_called_once_with(2)

    def test_copilot_literature_search_uses_scholarly_records_without_gemini(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("idea", "log", "template", "guidelines"):
                (root / name).write_text(name, encoding="utf-8")
            outline = root / "outline.json"
            outline.write_text(json.dumps({
                "intro_related_work_plan": {
                    "introduction_strategy": {"search_directions": ["foundations"]},
                    "related_work_strategy": {"subsections": []},
                },
                "section_plan": [],
            }))
            config = resolve_workflow_config(
                provider_override="copilot", default_model="fusion",
                dotenv_path=root / ".env",
            )
            agent = HybridLiteratureAgent(
                str(root / "idea"), str(root / "log"), str(root / "template"),
                str(root / "guidelines"), str(root / "output"),
                workflow_config=config,
            )
            records = [
                {"paperId": "id", "url": "https://example.org/id", "title": "Example",
                 "year": 2020, "authors": [{"name": "A Author"}], "abstract": "Abstract",
                 "venue": "Conference", "publicationDate": "2020-01-01"},
                {"paperId": "future", "title": "Future", "year": 2025,
                 "authors": [{"name": "B Author"}], "abstract": "Future",
                 "publicationDate": "2025-01-01"},
                {"paperId": "unknown-month", "title": "Unknown Month", "year": 2024,
                 "authors": [{"name": "C Author"}], "abstract": "Unknown date",
                 "publicationDate": None},
            ]
            with patch("methods.agents.literature_review_agent.search_scholarly_papers",
                       return_value=records) as search, \
                 patch("utils.workflow_config.generate") as generate, \
                 patch("methods.agents.literature_review_agent.call_gemini_with_contents") as gemini:
                from utils.llm_adapters import LLMResponse
                generate.side_effect = lambda request: LLMResponse(
                    "response", {"paper_ids": ["id"]} if request.output_mode == "json"
                    else "Literature LaTeX", "copilot", "fusion"
                )
                agent.run(str(outline), cutoff_date="2024-09")
            search.assert_called_once()
            gemini.assert_not_called()
            citation_map = json.loads((root / "output" / "citation_map.json").read_text())
            self.assertEqual([paper["title"] for paper in citation_map.values()], ["Example"])
            self.assertEqual(next(iter(citation_map.values()))["url"], "https://example.org/id")
            self.assertIn("Example", (root / "output" / "references.bib").read_text())

    def test_targeted_search_only_registers_the_selected_verified_record(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("idea", "log", "template", "guidelines"):
                (root / name).write_text(name, encoding="utf-8")
            outline = root / "outline.json"
            outline.write_text(json.dumps({
                "intro_related_work_plan": {},
                "section_plan": [{
                    "section_title": "Methods",
                    "subsections": [{"subsection_title": "Baseline",
                                     "citation_hints": ["the original method"],
                                     "content_bullets": []}],
                }],
            }))
            config = resolve_workflow_config(
                provider_override="copilot", default_model="fusion",
                dotenv_path=root / ".env",
            )
            agent = HybridLiteratureAgent(
                str(root / "idea"), str(root / "log"), str(root / "template"),
                str(root / "guidelines"), str(root / "output"),
                workflow_config=config,
            )
            records = [
                {"paperId": "first", "title": "Unrelated", "year": 2020,
                 "authors": [{"name": "A Author"}], "abstract": "A"},
                {"paperId": "second", "title": "Original method", "year": 2019,
                 "authors": [{"name": "B Author"}], "abstract": "B"},
            ]
            def generate(request):
                from utils.llm_adapters import LLMResponse
                result = {"paper_id": "second"} if request.output_mode == "json" else "LaTeX"
                return LLMResponse("response", result, "copilot", "fusion")
            with patch("methods.agents.literature_review_agent.search_scholarly_papers",
                       return_value=records), patch("utils.workflow_config.generate", side_effect=generate):
                agent.run(str(outline), cutoff_date="2024-09")
            citations = json.loads((root / "output" / "citation_map.json").read_text())
            self.assertEqual([paper["title"] for paper in citations.values()], ["Original method"])
            self.assertNotIn("arXiv", (root / "output" / "references.bib").read_text())

    def test_broad_search_registers_only_selected_relevant_results(self):
        from utils.llm_adapters import LLMResponse

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outline = root / "outline.json"
            outline.write_text(json.dumps({
                "intro_related_work_plan": {
                    "introduction_strategy": {"search_directions": ["quantum computing"]},
                },
            }))
            config = resolve_workflow_config(
                provider_override="copilot", default_model="fusion", dotenv_path=root / ".env",
            )
            agent = HybridLiteratureAgent(
                str(root / "idea"), str(root / "log"), str(root / "template"),
                str(root / "guidelines"), str(root / "output"), workflow_config=config,
            )
            records = [
                {"paperId": "relevant", "title": "Quantum Computing", "year": 2020,
                 "authors": [{"name": "A Author"}], "abstract": "Quantum algorithms"},
                {"paperId": "unrelated", "title": "French Bread", "year": 2019,
                 "authors": [{"name": "B Baker"}], "abstract": "Baking recipes"},
            ]
            def generate(request):
                result = {"paper_ids": ["relevant"]} if request.output_mode == "json" else "LaTeX"
                return LLMResponse("response", result, "copilot", "fusion")
            with patch("methods.agents.literature_review_agent.search_scholarly_papers",
                       return_value=records), patch("utils.workflow_config.generate", side_effect=generate):
                agent.run(str(outline), cutoff_date="2024-09")
            citations = json.loads((root / "output" / "citation_map.json").read_text())
            self.assertEqual([paper["title"] for paper in citations.values()], ["Quantum Computing"])

    def test_broad_search_rejects_ids_not_in_search_results(self):
        from utils.llm_adapters import InvalidOutputError, LLMResponse

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outline = root / "outline.json"
            outline.write_text(json.dumps({
                "intro_related_work_plan": {
                    "introduction_strategy": {"search_directions": ["query"]},
                },
            }))
            config = resolve_workflow_config(
                provider_override="copilot", default_model="fusion", dotenv_path=root / ".env",
            )
            agent = HybridLiteratureAgent(
                str(root / "idea"), str(root / "log"), str(root / "template"),
                str(root / "guidelines"), str(root / "output"), workflow_config=config,
            )
            record = {"paperId": "real", "title": "Real", "year": 2020,
                      "authors": [{"name": "A Author"}], "abstract": "Abstract"}
            with patch("methods.agents.literature_review_agent.search_scholarly_papers",
                       return_value=[record]), patch(
                "utils.workflow_config.generate",
                return_value=LLMResponse("response", {"paper_ids": ["invented"]}, "copilot", "fusion"),
            ), self.assertRaises(InvalidOutputError):
                agent.run(str(outline), cutoff_date="2024-09")

    def test_empty_discovery_does_not_produce_a_successful_empty_bibliography(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outline = root / "outline.json"
            outline.write_text(json.dumps({
                "intro_related_work_plan": {
                    "introduction_strategy": {"search_directions": ["query"]},
                },
            }))
            config = resolve_workflow_config(
                provider_override="copilot", default_model="fusion",
                dotenv_path=root / ".env",
            )
            agent = HybridLiteratureAgent(
                str(root / "idea"), str(root / "log"), str(root / "template"),
                str(root / "guidelines"), str(root / "output"),
                workflow_config=config,
            )
            with patch("methods.agents.literature_review_agent.search_scholarly_papers",
                       return_value=[]), patch("utils.workflow_config.generate") as generate:
                from utils.llm_adapters import ProviderError
                with self.assertRaises(ProviderError):
                    agent.run(str(outline), cutoff_date="2024-09")
                generate.assert_not_called()

    def test_explicit_google_search_reports_exhausted_empty_results(self):
        from utils.llm_adapters import ProviderError

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outline = root / "outline.json"
            outline.write_text(json.dumps({
                "intro_related_work_plan": {
                    "introduction_strategy": {"search_directions": ["query"]},
                },
            }))
            config = resolve_workflow_config(provider_override="gemini", dotenv_path=root / ".env")
            agent = HybridLiteratureAgent(
                str(root / "idea"), str(root / "log"), str(root / "template"),
                str(root / "guidelines"), str(root / "output"),
                workflow_config=config,
            )
            with patch("methods.agents.literature_review_agent.call_gemini_with_contents",
                       return_value={"parsed_response": {}}):
                with self.assertRaises(ProviderError):
                    agent.run(str(outline), cutoff_date="2024-09")

    def test_one_paper_can_satisfy_both_broad_and_targeted_citation_tasks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outline = root / "outline.json"
            outline.write_text(json.dumps({
                "intro_related_work_plan": {
                    "introduction_strategy": {"search_directions": ["query"]},
                },
                "section_plan": [{
                    "section_title": "Methods",
                    "subsections": [{"subsection_title": "Baseline",
                                     "citation_hints": ["original method"],
                                     "content_bullets": []}],
                }],
            }))
            config = resolve_workflow_config(
                provider_override="copilot", default_model="fusion",
                dotenv_path=root / ".env",
            )
            agent = HybridLiteratureAgent(
                str(root / "idea"), str(root / "log"), str(root / "template"),
                str(root / "guidelines"), str(root / "output"),
                workflow_config=config,
            )
            paper = {"paperId": "id", "title": "Original method", "year": 2020,
                     "authors": [{"name": "A Author"}], "abstract": "Abstract"}
            def generate(request):
                from utils.llm_adapters import LLMResponse
                result = (
                    {"paper_ids": ["id"]} if request.output_mode == "json"
                    and "paper_ids" in request.inputs[0].text else
                    {"paper_id": "id"} if request.output_mode == "json" else "LaTeX"
                )
                return LLMResponse("response", result, "copilot", "fusion")
            with patch("methods.agents.literature_review_agent.search_scholarly_papers",
                       return_value=[paper]), patch("utils.workflow_config.generate", side_effect=generate):
                agent.run(str(outline), cutoff_date="2024-09")
            updated = json.loads((root / "output" / "outline_v1.json").read_text())
            intro = updated["intro_related_work_plan"]["introduction_strategy"]["citation_candidates"]
            targeted = updated["section_plan"][0]["subsections"][0]["citation_candidates"]
            self.assertEqual(len(intro), 1)
            self.assertEqual(targeted, intro)


if __name__ == "__main__":
    unittest.main()
