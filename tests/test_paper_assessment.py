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
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import paper_assessment_cli
from methods.agents.paper_assessment_agent import PaperAssessmentAgent, validate_assessment
from methods.paper_assessor import assess_paper
from tests.test_document_ingestion import make_pdf
from utils.document_ingestion import SourceChunk, SourceDocument, SourcePage
from utils.literature_cache import LiteratureCache
from utils.llm_adapters import InvalidOutputError, ProviderError
from utils.workflow_config import WorkflowConfig


def assessment_output(page: int = 1, quote: str = "We compare two methods.") -> dict:
    observation = {
        "statement": "The paper reports a comparison of two methods.",
        "interpretation": "reported", "qualifier": "",
        "evidence": [{"page": page, "quote": quote}],
    }
    return {
        "summary": [observation],
        "contributions": [],
        "findings": [{
            **copy.deepcopy(observation), "kind": "strength",
            "statement": "A comparative evaluation is reported.",
        }],
    }


def workflow_config(search: str = "openalex") -> WorkflowConfig:
    return WorkflowConfig("copilot", "fusion", None, None, {}, search, None)


class PaperAssessmentTests(unittest.TestCase):
    def test_rejects_untraceable_quotes_wrong_pages_and_unqualified_inferences(self):
        chunk = SourceChunk("P1:0-23", 1, 0, 23, "We compare two methods.", "embedded")
        for field in ("quote", "page", "qualifier", "schema"):
            output = assessment_output()
            if field == "quote":
                output["summary"][0]["evidence"][0]["quote"] = "We achieved 99% accuracy."
            elif field == "page":
                output["findings"][0]["evidence"][0]["page"] = 2
            elif field == "qualifier":
                output["findings"][0]["interpretation"] = "inference"
            else:
                output["Overall"] = 10
            with self.subTest(field=field), self.assertRaises(InvalidOutputError):
                validate_assessment(output, chunk)

    def test_aggregates_page_grounding_and_persists_only_reviewed_chunks(self):
        document = SourceDocument("paper.pdf", "hash", [
            SourcePage(1, "We compare two methods."),
            SourcePage(2, ""),
            SourcePage(3, "We compare two methods."),
        ])
        progress = []
        with patch(
            "methods.agents.paper_assessment_agent.generate_for_agent",
            side_effect=[
                SimpleNamespace(output=assessment_output()),
                SimpleNamespace(output=assessment_output(3)),
            ],
        ) as generate:
            result = PaperAssessmentAgent(workflow_config()).run(
                document, on_progress=lambda output: progress.append(copy.deepcopy(output)),
            )
        self.assertEqual(len(result["summary"]), 2)
        self.assertEqual(result["summary"][1]["evidence"][0]["page"], 3)
        self.assertEqual(result["coverage"]["unreviewed_pages"], [2])
        self.assertEqual(document.reviewed_chunks, result["coverage"]["reviewed_chunks"])
        self.assertEqual(len(progress[0]["summary"]), 1)
        self.assertEqual(generate.call_args.args[1], "review")

    def test_retries_untraceable_quotes_without_persisting_them(self):
        quote = "We compare\ntwo methods."
        invalid_output = assessment_output(quote="We compared nine methods.")
        document = SourceDocument("paper.pdf", "hash", [SourcePage(1, quote)])
        progress = []
        log = io.StringIO()
        with patch(
            "methods.agents.paper_assessment_agent.generate_for_agent",
            side_effect=[
                SimpleNamespace(output=invalid_output),
                SimpleNamespace(output=assessment_output(quote=quote)),
            ],
        ) as generate, contextlib.redirect_stdout(log):
            result = PaperAssessmentAgent(workflow_config()).run(
                document, on_progress=lambda output: progress.append(copy.deepcopy(output)),
            )
        self.assertEqual(generate.call_count, 2)
        retry_prompt = json.loads(generate.call_args.args[2][0].text)
        self.assertIn("validation_feedback", retry_prompt)
        self.assertEqual(retry_prompt["rejected_assessment"], invalid_output)
        self.assertEqual(retry_prompt["source_lines"], ["We compare", "two methods."])
        self.assertEqual(retry_prompt["source_chunk"]["text"], quote)
        self.assertEqual(len(progress), 1)
        self.assertEqual(result["summary"][0]["evidence"][0]["quote"], quote)
        self.assertIn("P1:0-23", log.getvalue())

    def test_retries_invalid_json_after_untraceable_evidence(self):
        document = SourceDocument("paper.pdf", "hash", [SourcePage(1, "We compare two methods.")])
        config = workflow_config()
        with patch(
            "methods.agents.paper_assessment_agent.generate_for_agent",
            side_effect=[
                SimpleNamespace(output=assessment_output(quote="We compared nine methods.")),
                InvalidOutputError("The provider returned invalid JSON."),
                SimpleNamespace(output=assessment_output()),
            ],
        ) as generate, contextlib.redirect_stdout(io.StringIO()):
            result = PaperAssessmentAgent(config).run(document)

        self.assertEqual(generate.call_count, 3)
        retry_prompt = json.loads(generate.call_args_list[2].args[2][0].text)
        self.assertIn("invalid JSON", retry_prompt["validation_feedback"])
        self.assertNotIn("rejected_assessment", retry_prompt)
        self.assertEqual(result["coverage"]["reviewed_chunks"], ["P1:0-23"])

    def test_accepts_quote_normalized_from_pdf_line_wrap_and_ligature(self):
        source_text = (
            "d WS, respectively). In\n"
            "the second method, named Random GA, we ﬁrst generate the CAS\n"
            "part by randomly assigning a customer"
        )
        chunk = SourceChunk(
            f"P6:0-{len(source_text)}", 6, 0, len(source_text), source_text, "embedded",
        )
        quote = "In the second method, named Random GA, we first generate the CAS"

        validate_assessment(assessment_output(page=6, quote=quote), chunk)

    def test_exhausted_validation_retries_keep_only_prior_valid_progress(self):
        document = SourceDocument("paper.pdf", "hash", [
            SourcePage(1, "We compare two methods."),
            SourcePage(2, "A different study."),
        ])
        progress = []
        with patch(
            "methods.agents.paper_assessment_agent.generate_for_agent",
            side_effect=[
                SimpleNamespace(output=assessment_output()),
                *[SimpleNamespace(output=assessment_output(2)) for _ in range(3)],
            ],
        ) as generate, contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(InvalidOutputError, "evidence does not match"):
                PaperAssessmentAgent(workflow_config()).run(
                    document, on_progress=lambda output: progress.append(copy.deepcopy(output)),
                )
        self.assertEqual(generate.call_count, 4)
        self.assertEqual(document.reviewed_chunks, ["P1:0-23"])
        self.assertEqual(len(progress), 1)
        self.assertEqual(progress[0]["coverage"]["reviewed_chunks"], ["P1:0-23"])

    def test_later_model_failure_retains_prior_progress_without_claiming_coverage(self):
        document = SourceDocument("paper.pdf", "hash", [
            SourcePage(1, "We compare two methods."),
            SourcePage(2, "We compare two methods."),
        ])
        progress = []
        with patch(
            "methods.agents.paper_assessment_agent.generate_for_agent",
            side_effect=[SimpleNamespace(output=assessment_output()), ProviderError("unavailable")],
        ), self.assertRaises(ProviderError):
            PaperAssessmentAgent(workflow_config()).run(
                document, on_progress=lambda output: progress.append(copy.deepcopy(output)),
            )
        self.assertEqual(len(progress), 1)
        self.assertEqual(len(document.reviewed_chunks), 1)
        self.assertNotIn("P2", document.reviewed_chunks[0])


class AssessmentWorkflowTests(unittest.TestCase):
    def test_cli_writes_all_artifacts_without_invoking_writing_or_external_providers(self):
        from tests.test_extension_planning import paper_record, roadmap_output

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "paper.pdf", root / "assessment"
            make_pdf(source)
            original = source.read_bytes()
            with patch(
                "paper_assessment_cli.resolve_workflow_config", return_value=workflow_config(),
            ), patch(
                "methods.agents.paper_assessment_agent.generate_for_agent",
                return_value=SimpleNamespace(output=assessment_output(
                    quote="We compare two methods using repeated measurements.",
                )),
            ), patch(
                "methods.agents.extension_planning_agent.generate_for_agent",
                side_effect=[
                    SimpleNamespace(output={"queries": ["measurement stability"]}),
                    SimpleNamespace(output=roadmap_output()),
                ],
            ), patch(
                "methods.agents.extension_planning_agent.search_openalex_papers",
                return_value=[paper_record()],
            ), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                code = paper_assessment_cli.main([
                    "--paper_pdf", str(source), "--output_dir", str(output),
                    "--research_cutoff", "2026-12", "--literature_cache_dir", str(root / "cache"),
                ])
            self.assertEqual(code, 0)
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual({path.name for path in output.iterdir()}, {
                "source_pages.json", "assessment.json", "literature.json",
                "unresolved_citations.json", "extension_roadmap.json",
                "run_status.json", "assessment_report.md",
            })
            status = json.loads((output / "run_status.json").read_text())
            self.assertTrue(all(state == "complete" for state in status["stages"].values()))
            report = (output / "assessment_report.md").read_text()
            self.assertIn("Page 1", report)
            self.assertIn("Proposed extension roadmap", report)
            self.assertIn("abstract-only", report)
            self.assertNotIn("final_paper.pdf", report)

    def test_model_failure_keeps_prior_assessment_and_marks_correct_failed_stage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "paper.pdf", root / "assessment"
            make_pdf(source)
            with patch(
                "methods.agents.paper_assessment_agent.generate_for_agent",
                return_value=SimpleNamespace(output=assessment_output(
                    quote="We compare two methods using repeated measurements.",
                )),
            ), patch(
                "methods.agents.extension_planning_agent.generate_for_agent",
                side_effect=ProviderError("service unavailable"),
            ), self.assertRaises(ProviderError):
                assess_paper(
                    source, output, config=workflow_config(), research_cutoff="2026-12",
                    cache=LiteratureCache(root / "cache"),
                )
            status = json.loads((output / "run_status.json").read_text())
            self.assertEqual(status["status"], "failed")
            self.assertEqual(status["stages"]["literature"], "failed")
            self.assertEqual(status["stages"]["assessment"], "complete")
            self.assertTrue((output / "assessment.json").is_file())
            self.assertIn("failed", (output / "assessment_report.md").read_text())
            self.assertFalse((output / "extension_roadmap.json").exists())

    def test_partial_report_returns_distinct_cli_status_and_persists_citation_misses(self):
        from tests.test_extension_planning import roadmap_output

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "paper.pdf", root / "assessment"
            make_pdf(source)
            with patch(
                "paper_assessment_cli.resolve_workflow_config", return_value=workflow_config(),
            ), patch(
                "methods.agents.paper_assessment_agent.generate_for_agent",
                return_value=SimpleNamespace(output=assessment_output(
                    quote="We compare two methods using repeated measurements.",
                )),
            ), patch(
                "methods.agents.extension_planning_agent.generate_for_agent",
                side_effect=[
                    SimpleNamespace(output={"queries": ["measurement stability"]}),
                    SimpleNamespace(output=roadmap_output(literature=False)),
                ],
            ), patch(
                "methods.agents.extension_planning_agent.search_openalex_papers", return_value=[],
            ), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as stderr:
                code = paper_assessment_cli.main([
                    "--paper_pdf", str(source), "--output_dir", str(output),
                    "--literature_cache_dir", str(root / "cache"),
                ])
            self.assertEqual(code, 2)
            self.assertIn("WARNING", stderr.getvalue())
            citations = json.loads((output / "unresolved_citations.json").read_text())
            self.assertTrue(citations["unresolved_citations"])
            status = json.loads((output / "run_status.json").read_text())
            self.assertEqual(status["status"], "partial")

    def test_existing_directory_and_invalid_inputs_are_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "paper.pdf"
            make_pdf(source)
            existing = root / "existing"
            existing.mkdir()
            sentinel = existing / "keep.txt"
            sentinel.write_text("unchanged")
            with self.assertRaises(FileExistsError):
                assess_paper(
                    source, existing, config=workflow_config(), research_cutoff="2026-12",
                    cache=LiteratureCache(root / "cache"),
                )
            self.assertEqual(sentinel.read_text(), "unchanged")
            for arguments in (
                ["--publication_date", "2026-02-31"],
                ["--llm_agent_model", "outline=model"],
            ):
                with patch(
                    "paper_assessment_cli.resolve_workflow_config", return_value=workflow_config(),
                ), contextlib.redirect_stderr(io.StringIO()):
                    code = paper_assessment_cli.main([
                        "--paper_pdf", str(source), "--output_dir", str(root / "new"), *arguments,
                    ])
                self.assertEqual(code, 1)
                self.assertFalse((root / "new").exists())

    def test_roadmap_without_literature_support_is_partial_even_if_discovery_resolved(self):
        from tests.test_extension_planning import paper_record, roadmap_output

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "paper.pdf", root / "assessment"
            make_pdf(source)
            with patch(
                "methods.agents.paper_assessment_agent.generate_for_agent",
                return_value=SimpleNamespace(output=assessment_output(
                    quote="We compare two methods using repeated measurements.",
                )),
            ), patch(
                "methods.agents.extension_planning_agent.generate_for_agent",
                side_effect=[
                    SimpleNamespace(output={"queries": ["measurement"]}),
                    SimpleNamespace(output=roadmap_output(literature=False)),
                ],
            ), patch(
                "methods.agents.extension_planning_agent.search_openalex_papers",
                return_value=[paper_record()],
            ):
                status = assess_paper(
                    source, output, config=workflow_config(), research_cutoff="2026-12",
                    cache=LiteratureCache(root / "cache"),
                )
            self.assertEqual(status["stages"]["literature"], "complete")
            self.assertEqual(status["stages"]["roadmap"], "partial")
            self.assertEqual(status["status"], "partial")


if __name__ == "__main__":
    unittest.main()
