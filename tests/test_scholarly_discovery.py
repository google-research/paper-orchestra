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
import os
from pathlib import Path
from unittest.mock import patch

from utils.scholar_utils import CitationResolutionError, ScholarlySearchError, search_scholarly_papers
from utils.workflow_config import resolve_workflow_config
from methods.agents.literature_review_agent import HybridLiteratureAgent


class ScholarlyDiscoveryTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop("LITERATURE_SEARCH", None)

    def test_openalex_search_normalizes_metadata_and_sends_optional_key_safely(self):
        from utils.scholar_utils import search_openalex_papers
        work = {
            "id": "https://openalex.org/W123", "doi": "https://doi.org/10.1/example",
            "title": "Example", "publication_year": 2020, "publication_date": "2020-03-01",
            "authorships": [{"author": {"display_name": "A Author"}}],
            "primary_location": {"source": {"display_name": "Journal"}},
            "biblio": {"volume": "4", "first_page": "10", "last_page": "20"},
            "abstract_inverted_index": {"world": [1], "Hello": [0]},
            "cited_by_count": 5,
        }
        with patch("utils.scholar_utils.requests.get") as get, \
             patch.dict("os.environ", {"OPENALEX_API_KEY": "test-key"}, clear=True):
            get.return_value.status_code = 200
            get.return_value.json.return_value = {"results": [work]}
            result = search_openalex_papers("example query", limit=1)
        self.assertEqual(result, [{
            "paperId": "https://openalex.org/W123", "url": "https://doi.org/10.1/example",
            "title": "Example", "year": 2020, "publicationDate": "2020-03-01",
            "authors": [{"name": "A Author"}], "abstract": "Hello world",
            "venue": "Journal", "journal": {"name": "Journal", "volume": "4", "pages": "10-20"},
            "citationCount": 5,
        }])
        self.assertEqual(get.call_args.kwargs["headers"], {"Authorization": "Bearer test-key"})
        self.assertNotIn("api_key", get.call_args.kwargs["params"])

    def test_openalex_errors_are_explicit_and_never_switch_providers(self):
        from utils.scholar_utils import search_openalex_papers
        with patch("utils.scholar_utils.requests.get") as get, \
             patch("utils.scholar_utils.time.sleep"), \
             patch("utils.scholar_utils.search_scholarly_papers") as other:
            get.return_value.status_code = 429
            with self.assertRaises(ScholarlySearchError) as caught:
                search_openalex_papers("private query")
            self.assertEqual(get.call_count, 4)
        self.assertIn("429", str(caught.exception))
        self.assertNotIn("private query", str(caught.exception))
        other.assert_not_called()

    def test_openalex_rejects_malformed_results_and_abstract_indexes(self):
        from utils.scholar_utils import search_openalex_papers
        malformed = [
            {"results": {}},
            {"results": ["not a work"]},
            {"results": [{"abstract_inverted_index": {"word": [1]}}]},
            {"results": [{"abstract_inverted_index": {"word": [0], "other": [0]}}]},
        ]
        with patch("utils.scholar_utils.requests.get") as get:
            get.return_value.status_code = 200
            for response in malformed:
                with self.subTest(response=response):
                    get.return_value.json.return_value = response
                    with self.assertRaises(ScholarlySearchError):
                        search_openalex_papers("query", api_key="")

    def test_openalex_optional_key_respects_environment_and_dotenv(self):
        from utils.scholar_utils import search_openalex_papers
        with patch("utils.scholar_utils.requests.get") as get, \
             patch("utils.scholar_utils.dotenv_values", return_value={"OPENALEX_API_KEY": "file-key"}), \
             patch.dict("os.environ", {}, clear=True):
            get.return_value.status_code = 200
            get.return_value.json.return_value = {"results": []}
            search_openalex_papers("query")
            self.assertEqual(get.call_args.kwargs["headers"], {"Authorization": "Bearer file-key"})
            with patch.dict("os.environ", {"OPENALEX_API_KEY": "env-key"}):
                search_openalex_papers("query")
                self.assertEqual(get.call_args.kwargs["headers"], {"Authorization": "Bearer env-key"})
            with patch.dict("os.environ", {"OPENALEX_API_KEY": ""}):
                search_openalex_papers("query")
                self.assertEqual(get.call_args.kwargs["headers"], {})

    def test_openalex_writing_workflow_preserves_screening_cutoff_and_citations(self):
        from utils.llm_adapters import LLMResponse

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("idea", "log", "template", "guidelines"):
                (root / name).write_text(name, encoding="utf-8")
            outline = root / "outline.json"
            outline.write_text(json.dumps({
                "intro_related_work_plan": {
                    "introduction_strategy": {"search_directions": ["topic"]},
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
                search_provider="openalex", dotenv_path=root / ".env",
            )
            agent = HybridLiteratureAgent(
                str(root / "idea"), str(root / "log"), str(root / "template"),
                str(root / "guidelines"), str(root / "output"), workflow_config=config,
            )
            def work(identifier, title, year):
                return {
                    "id": f"https://openalex.org/{identifier}", "title": title,
                    "publication_year": year, "publication_date": f"{year}-01-01",
                    "authorships": [{"author": {"display_name": "A Author"}}],
                    "abstract_inverted_index": {"Evidence": [0]},
                }
            records = [work("W1", "Original method", 2020),
                       work("W2", "Unrelated paper", 2019),
                       work("W3", "Future paper", 2025)]
            def generate(request):
                result = (
                    {"paper_ids": ["https://openalex.org/W1"]} if request.output_mode == "json"
                    and "paper_ids" in request.inputs[0].text else
                    {"paper_id": "https://openalex.org/W1"} if request.output_mode == "json" else "LaTeX"
                )
                return LLMResponse("response", result, "copilot", "fusion")
            with patch("utils.scholar_utils.requests.get") as get, \
                 patch("utils.workflow_config.generate", side_effect=generate), \
                 patch("methods.agents.literature_review_agent.search_scholarly_papers") as scholar, \
                 patch("methods.agents.literature_review_agent.call_gemini_with_contents") as gemini:
                get.return_value.status_code = 200
                get.return_value.json.return_value = {"results": records}
                agent.run(str(outline), cutoff_date="2024-09")
            self.assertEqual(get.call_count, 2)
            scholar.assert_not_called()
            gemini.assert_not_called()
            citations = json.loads((root / "output" / "citation_map.json").read_text())
            self.assertEqual([paper["title"] for paper in citations.values()], ["Original method"])
            self.assertEqual(next(iter(citations.values()))["url"], "https://openalex.org/W1")
            self.assertIn("Original method", (root / "output" / "references.bib").read_text())
            updated = json.loads((root / "output" / "outline_v1.json").read_text())
            intro = updated["intro_related_work_plan"]["introduction_strategy"]["citation_candidates"]
            targeted = updated["section_plan"][0]["subsections"][0]["citation_candidates"]
            self.assertEqual(targeted, intro)

    def test_targeted_openalex_citation_enriches_missing_abstract_from_linked_arxiv(self):
        from unittest.mock import Mock
        from utils.llm_adapters import LLMResponse

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outline = root / "outline.json"
            outline.write_text(json.dumps({"section_plan": [{
                "section_title": "Methods",
                "subsections": [{"subsection_title": "Baseline",
                                 "citation_hints": ["original paper"], "content_bullets": []}],
            }]}))
            config = resolve_workflow_config(
                provider_override="copilot", default_model="fusion",
                search_provider="openalex", dotenv_path=root / ".env",
            )
            agent = HybridLiteratureAgent(
                str(root / "idea"), str(root / "log"), str(root / "template"),
                str(root / "guidelines"), str(root / "output"), workflow_config=config,
            )
            work = {
                "id": "https://openalex.org/W123", "title": "Original Paper",
                "publication_year": 2020, "publication_date": "2020-06-01",
                "authorships": [{"author": {"display_name": "A Author"}}],
                "locations": [{"landing_page_url": "http://arxiv.org/abs/2001.01234"}],
                "abstract_inverted_index": None,
            }
            atom = b'''<feed xmlns="http://www.w3.org/2005/Atom"><entry>
              <id>http://arxiv.org/abs/2001.01234v1</id><title>Original Paper</title>
              <published>2020-01-02T00:00:00Z</published><updated>2020-01-02T00:00:00Z</updated>
              <author><name>A Author</name></author><summary>Verified abstract.</summary>
            </entry></feed>'''
            openalex = Mock(status_code=200)
            openalex.json.return_value = {"results": [work]}
            arxiv = Mock(status_code=200, content=atom)

            def generate(request):
                result = {"paper_id": "https://openalex.org/W123"} if request.output_mode == "json" else "LaTeX"
                return LLMResponse("response", result, "copilot", "fusion")

            with patch("utils.scholar_utils.requests.get", side_effect=[openalex, arxiv]) as get, \
                 patch("utils.workflow_config.generate", side_effect=generate), \
                 patch("methods.agents.literature_review_agent.search_scholarly_papers") as scholar:
                agent.run(str(outline), cutoff_date="2024-09")
            scholar.assert_not_called()
            self.assertEqual(get.call_args_list[1].args[0], "https://export.arxiv.org/api/query")
            self.assertEqual(get.call_args_list[1].kwargs["params"]["id_list"], "2001.01234v1")
            citations = json.loads((root / "output" / "citation_map.json").read_text())
            paper = next(iter(citations.values()))
            self.assertEqual(paper["abstract"], "Verified abstract.")
            self.assertEqual(paper["url"], "https://openalex.org/W123")
            self.assertEqual(paper["abstract_source"], "https://arxiv.org/abs/2001.01234v1")

    def test_arxiv_enrichment_rejects_unverified_or_late_papers(self):
        from unittest.mock import Mock
        from utils.scholar_utils import fetch_openalex_arxiv_abstract

        record = {"title": "Original Paper", "authors": [{"name": "A Author"}],
                  "locations": [{"landing_page_url": "https://arxiv.org/abs/2001.01234"}]}
        template = '''<feed xmlns="http://www.w3.org/2005/Atom"><entry>
          <id>{id}</id><title>{title}</title><published>{published}</published>
          <updated>{updated}</updated><author><name>{author}</name></author>
          <summary>{abstract}</summary></entry></feed>'''
        valid = {"id": "http://arxiv.org/abs/2001.01234v1", "title": "Original Paper",
                 "published": "2020-01-02T00:00:00Z", "updated": "2020-01-02T00:00:00Z",
                 "author": "A Author", "abstract": "Abstract"}
        invalid = [
            {"id": "http://arxiv.org/abs/2001.01234v2"},
            {"title": "Different Paper"},
            {"author": "Other Author"},
            {"published": "2024-09-01T00:00:00Z"},
            {"updated": "2024-09-01T00:00:00Z"},
            {"abstract": ""},
        ]
        for change in invalid:
            with self.subTest(change=change), patch("utils.scholar_utils._last_arxiv_request", None), \
                 patch("utils.scholar_utils.requests.get", return_value=Mock(
                     status_code=200, content=template.format(**(valid | change)).encode()
                 )):
                with self.assertRaises(ScholarlySearchError):
                    fetch_openalex_arxiv_abstract(record, "2024-09")

        for locations in ([], [{"landing_page_url": "https://arxiv.org.evil.example/abs/2001.01234"}],
                          [{"landing_page_url": "https://arxiv.org/abs/2001.01234"},
                           {"landing_page_url": "https://arxiv.org/abs/2001.05678"}]):
            with self.subTest(locations=locations), patch("utils.scholar_utils.requests.get") as get:
                with self.assertRaises(ScholarlySearchError):
                    fetch_openalex_arxiv_abstract({**record, "locations": locations}, "2024-09")
                get.assert_not_called()

        with patch("utils.scholar_utils._last_arxiv_request", None), patch(
            "utils.scholar_utils.requests.get", return_value=Mock(status_code=503),
        ), self.assertRaises(ScholarlySearchError) as caught:
            fetch_openalex_arxiv_abstract(record, "2024-09")
        self.assertIn("503", str(caught.exception))
        self.assertNotIsInstance(caught.exception, CitationResolutionError)
        with patch("utils.scholar_utils._last_arxiv_request", None), patch(
            "utils.scholar_utils.requests.get", return_value=Mock(status_code=404),
        ), self.assertRaises(CitationResolutionError):
            fetch_openalex_arxiv_abstract(record, "2024-09")

    def test_missing_arxiv_link_marks_draft_without_switching(self):
        from utils.llm_adapters import LLMResponse

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outline = root / "outline.json"
            outline.write_text(json.dumps({"section_plan": [{
                "subsections": [{"citation_hints": ["original paper"]}],
            }]}))
            config = resolve_workflow_config(
                provider_override="copilot", default_model="fusion",
                search_provider="openalex", dotenv_path=root / ".env",
            )
            agent = HybridLiteratureAgent(
                str(root / "idea"), str(root / "log"), str(root / "template"),
                str(root / "guidelines"), str(root / "output"), workflow_config=config,
            )
            record = {"paperId": "id", "title": "Original", "year": 2020,
                      "authors": [{"name": "A Author"}], "abstract": None}
            with patch("methods.agents.literature_review_agent.search_openalex_papers",
                       return_value=[record]), patch(
                "methods.agents.literature_review_agent.search_scholarly_papers",
            ) as scholar, patch("utils.scholar_utils.requests.get") as get, patch(
                "utils.workflow_config.generate",
                side_effect=[
                    LLMResponse("response", {"paper_id": "id"}, "copilot", "fusion"),
                    LLMResponse("response", "Draft LaTeX", "copilot", "fusion"),
                ],
            ):
                agent.run(str(outline), cutoff_date="2024-09")
            scholar.assert_not_called()
            get.assert_not_called()
            output = root / "output"
            self.assertEqual(json.loads((output / "citation_map.json").read_text()), {})
            report = json.loads((output / "unresolved_citations.json").read_text())
            self.assertEqual(report["status"], "incomplete_draft")
            self.assertEqual(report["unresolved_citations"][0]["reason"], "unverified_abstract")

    def test_arxiv_requests_are_serialized_and_spaced(self):
        from unittest.mock import Mock
        from utils.scholar_utils import fetch_openalex_arxiv_abstract

        record = {"title": "Original", "authors": [{"name": "A Author"}],
                  "locations": [{"landing_page_url": "https://arxiv.org/abs/2001.01234"}]}
        atom = b'''<feed xmlns="http://www.w3.org/2005/Atom"><entry>
          <id>https://arxiv.org/abs/2001.01234v1</id><title>Original</title>
          <published>2020-01-01T00:00:00Z</published><updated>2020-01-01T00:00:00Z</updated>
          <author><name>A Author</name></author><summary>Abstract</summary></entry></feed>'''
        with patch("utils.scholar_utils._last_arxiv_request", None), \
             patch("utils.scholar_utils.requests.get", return_value=Mock(status_code=200, content=atom)), \
             patch("utils.scholar_utils.time.monotonic", side_effect=[100.0, 101.0, 103.0]), \
             patch("utils.scholar_utils.time.sleep") as sleep:
            fetch_openalex_arxiv_abstract(record, "2024-09")
            fetch_openalex_arxiv_abstract(record, "2024-09")
        sleep.assert_called_once_with(2.0)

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

    def test_targeted_search_retries_unmatched_verbose_hint_with_focused_query(self):
        from utils.llm_adapters import LLMResponse

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outline = root / "outline.json"
            hint = "research paper or technical report introducing 'Segment Anything Model (SAM)'"
            outline.write_text(json.dumps({"section_plan": [{
                "section_title": "Methods",
                "subsections": [{"subsection_title": "Baseline",
                                 "citation_hints": [hint], "content_bullets": []}],
            }]}))
            config = resolve_workflow_config(
                provider_override="copilot", default_model="fusion",
                search_provider="openalex", dotenv_path=root / ".env",
            )
            agent = HybridLiteratureAgent(
                str(root / "idea"), str(root / "log"), str(root / "template"),
                str(root / "guidelines"), str(root / "output"), workflow_config=config,
            )
            other = {"paperId": "other", "title": "Unrelated", "year": 2020,
                     "authors": [{"name": "A Author"}], "abstract": "Abstract"}
            original = {"paperId": "original", "title": "Segment Anything", "year": 2023,
                        "authors": [{"name": "B Author"}], "abstract": "Abstract"}

            def search(query, limit):
                return [original] if query == "Segment Anything" else [other]

            responses = iter([
                {"paper_id": None}, {"query": "Segment Anything"},
                {"paper_id": "original"}, "LaTeX",
            ])
            def generate(request):
                return LLMResponse("response", next(responses), "copilot", "fusion")

            with patch("methods.agents.literature_review_agent.search_openalex_papers",
                       side_effect=search) as openalex, patch(
                "methods.agents.literature_review_agent.search_scholarly_papers",
            ) as scholar, patch("utils.workflow_config.generate", side_effect=generate):
                agent.run(str(outline), cutoff_date="2024-09")
            self.assertEqual([call.args[0] for call in openalex.call_args_list],
                             [hint, "Segment Anything"])
            scholar.assert_not_called()
            citations = json.loads((root / "output" / "citation_map.json").read_text())
            self.assertEqual([paper["title"] for paper in citations.values()], ["Segment Anything"])

    def test_targeted_retry_handles_empty_results_and_rejects_invalid_output(self):
        from utils.llm_adapters import InvalidOutputError, LLMResponse, ProviderError

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = resolve_workflow_config(
                provider_override="copilot", default_model="fusion",
                search_provider="openalex", dotenv_path=root / ".env",
            )
            agent = HybridLiteratureAgent(
                str(root / "idea"), str(root / "log"), str(root / "template"),
                str(root / "guidelines"), str(root / "output"), workflow_config=config,
            )
            task = {"focus": "verbose hint", "context": "", "source": "test"}
            future = {"paperId": "future", "title": "Future", "year": 2025}
            valid = {"paperId": "valid", "title": "Original", "year": 2020}
            with patch("utils.workflow_config.generate", side_effect=[
                LLMResponse("response", {"query": "short query"}, "copilot", "fusion"),
                LLMResponse("response", {"paper_id": "valid"}, "copilot", "fusion"),
            ]), patch("methods.agents.literature_review_agent.search_openalex_papers",
                      side_effect=[[future], [future, valid]]) as search:
                selected, _ = agent._search_targeted_citation(
                    task, search, "2024-09", "OpenAlex", True
                )
            self.assertEqual(selected, [valid])
            self.assertEqual(search.call_count, 2)

            with patch("utils.workflow_config.generate", return_value=LLMResponse(
                "response", {"query": ""}, "copilot", "fusion",
            )), patch("methods.agents.literature_review_agent.search_openalex_papers",
                      return_value=[]) as search, self.assertRaises(InvalidOutputError):
                agent._search_targeted_citation(task, search, "2024-09", "OpenAlex", True)
            self.assertEqual(search.call_count, 1)

            with patch("utils.workflow_config.generate", side_effect=[
                LLMResponse("response", {"query": "short query"}, "copilot", "fusion"),
                LLMResponse("response", {"paper_id": None}, "copilot", "fusion"),
            ]), patch("methods.agents.literature_review_agent.search_openalex_papers",
                      side_effect=[[], [valid]]) as search, self.assertRaises(CitationResolutionError):
                agent._search_targeted_citation(task, search, "2024-09", "OpenAlex", True)
            self.assertEqual(search.call_count, 2)

    def test_targeted_refinement_uses_research_context_to_disambiguate_acronyms(self):
        from utils.llm_adapters import LLMResponse

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "idea").write_text("The Segment Anything Model (SAM) is our backbone.")
            config = resolve_workflow_config(
                provider_override="copilot", default_model="fusion",
                search_provider="openalex", dotenv_path=root / ".env",
            )
            agent = HybridLiteratureAgent(
                str(root / "idea"), str(root / "log"), str(root / "template"),
                str(root / "guidelines"), str(root / "output"), workflow_config=config,
            )
            task = {"focus": "research paper introducing 'SAM'", "context": "SAM backbone"}
            record = {"paperId": "id", "title": "Segment Anything", "year": 2020}
            prompts = []

            def generate(request):
                prompt = request.inputs[0].text
                prompts.append(prompt)
                if "one nonempty string field, query" in prompt:
                    query = "Segment Anything" if "Segment Anything Model (SAM)" in prompt else "SAM"
                    result = {"query": query}
                else:
                    result = {"paper_id": "id"}
                return LLMResponse("response", result, "copilot", "fusion")

            def search(query, limit):
                return [record] if query == "Segment Anything" else []

            with patch("utils.workflow_config.generate", side_effect=generate), patch(
                "methods.agents.literature_review_agent.search_openalex_papers", side_effect=search,
            ) as search_mock:
                selected, _ = agent._search_targeted_citation(
                    task, search_mock, "2024-09", "OpenAlex", True
                )
            self.assertEqual(selected, [record])
            self.assertIn(task["focus"], prompts[-1])
            self.assertIn("Segment Anything Model (SAM)", prompts[-1])

    def test_unmatched_targeted_citation_reports_private_safe_diagnostics(self):
        from utils.llm_adapters import LLMResponse, ProviderError

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outline = root / "outline.json"
            outline.write_text(json.dumps({
                "section_plan": [{
                    "section_title": "Private section",
                    "subsections": [{
                        "subsection_title": "Private subsection",
                        "citation_hints": ["private citation hint"],
                        "content_bullets": [],
                    }],
                }],
            }))
            config = resolve_workflow_config(
                provider_override="copilot", default_model="fusion",
                search_provider="openalex", dotenv_path=root / ".env",
            )
            agent = HybridLiteratureAgent(
                str(root / "idea"), str(root / "log"), str(root / "template"),
                str(root / "guidelines"), str(root / "output"), workflow_config=config,
            )
            records = [
                {"paperId": "https://openalex.org/W123", "title": "Private result", "year": 2020,
                 "abstract": "Private abstract"},
                {"paperId": "https://openalex.org/W456", "title": "Future", "year": 2025},
                {"paperId": "private citation hint", "title": "Another result", "year": 2020},
            ]
            task = agent._collect_search_tasks(json.loads(outline.read_text()))[0]
            with patch("methods.agents.literature_review_agent.search_openalex_papers",
                       return_value=records) as search, patch(
                "utils.workflow_config.generate",
                side_effect=[
                    LLMResponse("response", {"paper_id": None}, "copilot", "fusion"),
                    LLMResponse("response", {"query": "private citation hint"}, "copilot", "fusion"),
                ],
            ), self.assertRaises(CitationResolutionError) as caught:
                agent._search_targeted_citation(task, search, "2024-09", "OpenAlex", True)
            message = str(caught.exception)
            self.assertIn("OpenAlex", message)
            self.assertIn("section_plan[0].subsections[0].citation_hints[0]", message)
            self.assertIn("3 returned", message)
            self.assertIn("2 before cutoff", message)
            self.assertIn("model selected no match", message)
            self.assertIn("https://openalex.org/W123", message)
            self.assertNotIn("https://openalex.org/W456", message)
            for private in ("private citation hint", "Private section", "Private result", "Private abstract"):
                self.assertNotIn(private, message)
            with patch("methods.agents.literature_review_agent.search_openalex_papers",
                       return_value=[records[1]]) as search, patch(
                "utils.workflow_config.generate",
                return_value=LLMResponse("response", {"query": "private citation hint"}, "copilot", "fusion"),
            ) as generate, \
                 self.assertRaises(CitationResolutionError) as caught:
                agent._search_targeted_citation(task, search, "2024-09", "OpenAlex", True)
            self.assertIn("1 returned, 0 before cutoff", str(caught.exception))
            self.assertIn("section_plan[0].subsections[0].citation_hints[0]", str(caught.exception))
            generate.assert_called_once()

    def test_unmatched_semantic_scholar_reports_validated_candidate_id(self):
        from utils.llm_adapters import LLMResponse, ProviderError

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outline = root / "outline.json"
            outline.write_text(json.dumps({"section_plan": [{
                "subsections": [{"citation_hints": ["private hint"]}],
            }]}))
            config = resolve_workflow_config(
                provider_override="copilot", default_model="fusion",
                search_provider="semantic_scholar", dotenv_path=root / ".env",
            )
            agent = HybridLiteratureAgent(
                str(root / "idea"), str(root / "log"), str(root / "template"),
                str(root / "guidelines"), str(root / "output"), workflow_config=config,
            )
            paper_id = "a" * 40
            task = agent._collect_search_tasks(json.loads(outline.read_text()))[0]
            with patch("methods.agents.literature_review_agent.search_scholarly_papers",
                       return_value=[{"paperId": paper_id, "year": 2020}]) as search, patch(
                "utils.workflow_config.generate",
                side_effect=[
                    LLMResponse("response", {"paper_id": None}, "copilot", "fusion"),
                    LLMResponse("response", {"query": "private hint"}, "copilot", "fusion"),
                ],
            ), self.assertRaises(CitationResolutionError) as caught:
                agent._search_targeted_citation(task, search, "2024-09", "Semantic Scholar", False)
            self.assertIn("Semantic Scholar", str(caught.exception))
            self.assertIn(paper_id, str(caught.exception))
            self.assertNotIn("private hint", str(caught.exception))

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

    def test_empty_discovery_produces_an_explicit_incomplete_draft(self):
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
            from utils.llm_adapters import LLMResponse
            with patch("methods.agents.literature_review_agent.search_scholarly_papers",
                       return_value=[]), patch("utils.workflow_config.generate",
                       return_value=LLMResponse("response", "Draft LaTeX", "copilot", "fusion")) as generate:
                agent.run(str(outline), cutoff_date="2024-09")
                generate.assert_called_once()
            report = json.loads((root / "output" / "unresolved_citations.json").read_text())
            self.assertEqual(report["status"], "incomplete_draft")
            self.assertEqual(report["unresolved_citations"][0]["reason"], "empty_discovery")

    def test_explicit_google_search_rejects_malformed_results(self):
        from utils.llm_adapters import InvalidOutputError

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
                with self.assertRaises(InvalidOutputError):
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
