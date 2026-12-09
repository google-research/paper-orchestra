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

import contextlib
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pymupdf

with contextlib.redirect_stdout(io.StringIO()):
    from autoraters import citation_f1, lit_review_quality, sxs_lit_review_quality, sxs_paper_quality
from utils import content_parsing_utils, pdf_utils, workflow_media
from utils.llm_adapters import InvalidOutputError, MediaInput, ProviderError, TextInput
from utils.workflow_config import evaluation_model_name, resolve_workflow_config


class OptionalEvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = resolve_workflow_config(
            provider_override="copilot", default_model="fusion",
            dotenv_path=self.root / ".env",
        )
        self.pdf1 = self.root / "one.pdf"
        self.pdf2 = self.root / "two.pdf"
        for path in (self.pdf1, self.pdf2):
            with pymupdf.open() as doc:
                doc.new_page()
                doc.save(str(path))

    def test_text_evaluator_and_helpers_use_selected_provider(self):
        rating = self.valid_comparison("literature", "paper_1")
        response = SimpleNamespace(output=rating)
        with patch.object(sxs_lit_review_quality, "generate_for_agent", return_value=response) as call:
            result = sxs_lit_review_quality.rate_sxs_lit_review(
                "first", "second", workflow_config=self.config
            )
        self.assertEqual(result, rating)
        self.assertIs(call.call_args.args[0], self.config)
        self.assertIn("first", call.call_args.args[2][0].text)
        self.assertEqual(call.call_args.args[3], "json")

        with patch.object(content_parsing_utils, "generate_for_agent",
                          return_value=SimpleNamespace(output=" A title ")) as call:
            self.assertEqual(content_parsing_utils.extract_paper_title_from_citation(
                "Citation", self.config), "A title")
            self.assertIs(call.call_args.args[0], self.config)
        with patch("utils.workflow_config.generate_for_agent",
                   return_value=SimpleNamespace(output=" [1] ref ")) as call:
            self.assertEqual(pdf_utils.extract_reference_from_pdf_text(
                "paper", workflow_config=self.config), "[1] ref")
            self.assertIs(call.call_args.args[0], self.config)

    def test_pdf_evaluators_preserve_order_and_render_copilot_pages(self):
        rating = self.valid_literature_rating()
        response = SimpleNamespace(output=rating)
        with patch.object(lit_review_quality, "generate_for_agent", return_value=response) as call:
            self.assertEqual(lit_review_quality.rate_single_paper(
                str(self.pdf1), workflow_config=self.config), rating)
            inputs = call.call_args.args[2]
            self.assertIsInstance(inputs[0], MediaInput)
            self.assertEqual(inputs[0].mime_type, "image/png")
            self.assertIsInstance(inputs[1], TextInput)
        with patch.object(sxs_paper_quality, "generate_for_agent",
                          return_value=SimpleNamespace(output=self.valid_comparison("paper"))) as call:
            sxs_paper_quality.rate_sxs_paper_quality(
                str(self.pdf1), str(self.pdf2), workflow_config=self.config
            )
            parts = call.call_args.args[2]
            self.assertEqual(parts[0].text, "Paper 1:")
            self.assertEqual(parts[2].text, "Paper 2:")
            self.assertEqual([parts[1].mime_type, parts[3].mime_type], ["image/png", "image/png"])

    def test_explicit_gemini_pdf_is_not_rendered(self):
        config = resolve_workflow_config(provider_override="gemini", dotenv_path=self.root / ".env")
        with patch.object(lit_review_quality, "generate_for_agent",
                          return_value=SimpleNamespace(output=self.valid_literature_rating())) as call:
            lit_review_quality.rate_single_paper(str(self.pdf1), workflow_config=config)
        part = call.call_args.args[2][0]
        self.assertEqual(part.mime_type, "application/pdf")
        self.assertEqual(part.data, self.pdf1.read_bytes())

    def test_explicit_openai_pdf_evaluation_keeps_extracted_text(self):
        config = resolve_workflow_config(provider_override="openai", default_model="model",
                                         dotenv_path=self.root / ".env")
        with patch.object(lit_review_quality, "load_paper", return_value="paper text"), patch.object(
            lit_review_quality, "generate_for_agent",
            return_value=SimpleNamespace(output=self.valid_literature_rating()),
        ) as call:
            lit_review_quality.rate_single_paper(str(self.pdf1), workflow_config=config)
        parts = call.call_args.args[2]
        self.assertIn("paper text", parts[0].text)
        self.assertEqual(parts[1].mime_type, "image/png")
        with patch.object(sxs_paper_quality, "load_paper", side_effect=["first text", "second text"]), patch.object(
            sxs_paper_quality, "generate_for_agent",
            return_value=SimpleNamespace(output=self.valid_comparison("paper")),
        ) as call:
            sxs_paper_quality.rate_sxs_paper_quality(str(self.pdf1), str(self.pdf2), workflow_config=config)
        parts = call.call_args.args[2]
        self.assertIn("first text", parts[1].text)
        self.assertIn("second text", parts[4].text)

    def test_failures_propagate_and_incomplete_priorities_are_rejected(self):
        evaluator = citation_f1.ReferenceF1V1Evaluator(
            log_folder=str(self.root), workflow_config=self.config,
        )
        with patch.object(citation_f1, "generate_for_agent", return_value=SimpleNamespace(output={})):
            with self.assertRaises(InvalidOutputError):
                evaluator._get_citation_priorities("paper", ["citation"])
        with patch.object(sxs_lit_review_quality, "generate_for_agent", side_effect=ProviderError("failed")):
            with self.assertRaises(ProviderError):
                sxs_lit_review_quality.rate_sxs_lit_review("one", "two", workflow_config=self.config)
        with patch.object(sxs_paper_quality, "generate_for_agent",
                          return_value=SimpleNamespace(output={"winner": "unknown"})):
            with self.assertRaises(InvalidOutputError):
                sxs_paper_quality.rate_sxs_paper_quality(
                    str(self.pdf1), str(self.pdf2), workflow_config=self.config
                )

    def test_batch_evaluation_uses_config_and_propagates_provider_errors(self):
        output = self.root / "ratings.json"
        with patch.object(lit_review_quality, "generate_for_agent",
                          return_value=SimpleNamespace(output=self.valid_literature_rating())) as call:
            results = lit_review_quality.perform_batch_rating(
                {"paper": str(self.pdf1)}, str(output), max_workers=1, workflow_config=self.config
            )
        self.assertIn("paper", results)
        self.assertIs(call.call_args.args[0], self.config)
        with patch.object(lit_review_quality, "generate_for_agent", side_effect=ProviderError("failed")):
            with self.assertRaises(ProviderError):
                lit_review_quality.perform_batch_rating(
                    {"other": str(self.pdf1)}, str(output), max_workers=1, workflow_config=self.config
                )

    def test_configured_corrupt_rating_cache_is_not_overwritten(self):
        output = self.root / "ratings.json"
        output.write_text("{bad")
        with self.assertRaises(json.JSONDecodeError):
            lit_review_quality.perform_batch_rating(
                {"paper": str(self.pdf1)}, str(output), workflow_config=self.config
            )
        self.assertEqual(output.read_text(), "{bad")

    def test_citation_search_uses_bounded_shared_search_and_configured_key(self):
        evaluator = citation_f1.ReferenceF1V1Evaluator(
            api_key="test-key", log_folder=str(self.root), workflow_config=self.config
        )
        with patch.object(citation_f1, "search_scholarly_papers", return_value=[
            {"paperId": "123", "title": "Title"}
        ]) as search:
            self.assertEqual(evaluator._fetch_paper_id("Title")["fetched_paper_id"], "123")
            search.assert_called_once_with("Title", limit=1, api_key="test-key")
        with patch.object(citation_f1, "search_scholarly_papers", side_effect=ProviderError("failed")):
            with self.assertRaises(ProviderError):
                evaluator._fetch_paper_id("Title")

    def test_configured_citation_metrics_use_all_selected_backend_paths(self):
        with patch.object(pdf_utils, "load_paper", return_value="paper"), patch.object(
            citation_f1, "load_paper", return_value="paper",
        ), patch("utils.workflow_config.generate_for_agent",
                 return_value=SimpleNamespace(output="[1] Citation")), patch.object(
            content_parsing_utils, "generate_for_agent", return_value=SimpleNamespace(output="Title")
        ), patch.object(
            citation_f1, "generate_for_agent", return_value=SimpleNamespace(output={"1": "P0"})
        ), patch.object(
            citation_f1, "search_scholarly_papers", return_value=[{"paperId": "p1", "title": "Title"}]
        ), patch.object(citation_f1.time, "sleep"), patch.object(
            content_parsing_utils, "call_gemini_with_text_prompt",
            side_effect=AssertionError("legacy Gemini path used"),
        ), contextlib.redirect_stdout(io.StringIO()):
            result = citation_f1.get_citation_f1_metrics(
                str(self.pdf1), str(self.pdf2), log_folder=str(self.root), workflow_config=self.config
            )
        self.assertEqual(result["overall_f1"], 1.0)
        self.assertEqual(result["p0_recall"], 1.0)

    def test_cache_identity_distinguishes_selected_provider_and_model(self):
        self.assertEqual(evaluation_model_name("legacy", None), "legacy")
        self.assertTrue(evaluation_model_name("legacy", self.config).startswith("copilot_"))
        gemini = resolve_workflow_config(provider_override="gemini", default_model="fusion",
                                         dotenv_path=self.root / ".env")
        self.assertNotEqual(evaluation_model_name("legacy", self.config),
                            evaluation_model_name("legacy", gemini))

    def test_comparisons_reject_missing_or_empty_analysis(self):
        for module, call, kind in (
            (sxs_lit_review_quality, lambda: sxs_lit_review_quality.rate_sxs_lit_review(
                "first", "second", workflow_config=self.config), "literature"),
            (sxs_paper_quality, lambda: sxs_paper_quality.rate_sxs_paper_quality(
                str(self.pdf1), str(self.pdf2), workflow_config=self.config), "paper"),
        ):
            for value in ({"winner": "tie"}, {**self.valid_comparison(kind), "comparison_justification": "  "}):
                with self.subTest(kind=kind, value=value), patch.object(
                    module, "generate_for_agent", return_value=SimpleNamespace(output=value)
                ), self.assertRaises(InvalidOutputError):
                    call()

    def test_evaluator_sampling_reaches_adapter_only_for_gemini(self):
        gemini = resolve_workflow_config(provider_override="gemini", dotenv_path=self.root / ".env")
        openai = resolve_workflow_config(provider_override="openai", default_model="model",
                                         dotenv_path=self.root / ".env")
        for config, options in ((gemini, {"temperature": 0.0}), (self.config, {}), (openai, {})):
            evaluator = citation_f1.ReferenceF1V1Evaluator(log_folder=str(self.root), workflow_config=config)
            ratings = [
                self.valid_literature_rating(), self.valid_comparison("paper"),
                self.valid_comparison("literature"), {"1": "P0"},
            ]
            with self.subTest(provider=config.provider), patch(
                "utils.workflow_config.generate",
                side_effect=[SimpleNamespace(output=rating, actual_model=None, fusion_source_model=None)
                             for rating in ratings],
            ) as generate, patch.object(lit_review_quality, "load_paper", return_value="text"), \
                 patch.object(sxs_paper_quality, "load_paper", return_value="text"):
                lit_review_quality.rate_single_paper(str(self.pdf1), workflow_config=config)
                sxs_paper_quality.rate_sxs_paper_quality(str(self.pdf1), str(self.pdf2), workflow_config=config)
                sxs_lit_review_quality.rate_sxs_lit_review("first", "second", workflow_config=config)
                evaluator._get_citation_priorities("paper", ["citation"])
            self.assertEqual(len(generate.call_args_list), 4)
            self.assertTrue(all(call.args[0].generation_options == options for call in generate.call_args_list))

    def test_configured_batches_run_pdf_work_in_calling_thread_and_log_model(self):
        thread = threading.get_ident()
        def verify_thread(*args, **kwargs):
            self.assertEqual(threading.get_ident(), thread)
            return self.valid_literature_rating()
        with patch.object(lit_review_quality, "rate_single_paper", side_effect=verify_thread):
            lit_review_quality.perform_batch_rating(
                {"a": str(self.pdf1), "b": str(self.pdf2)}, str(self.root / "ratings.json"),
                max_workers=3, workflow_config=self.config,
            )
        original_open = pymupdf.open
        def guarded_open(*args, **kwargs):
            self.assertEqual(threading.get_ident(), thread)
            return original_open(*args, **kwargs)
        with patch.object(workflow_media.pymupdf, "open", side_effect=guarded_open) as opened, \
             patch.object(lit_review_quality, "generate_for_agent",
                          return_value=SimpleNamespace(output=self.valid_literature_rating())):
            lit_review_quality.perform_batch_rating(
                {"a": str(self.pdf1), "b": str(self.pdf2)}, str(self.root / "real-ratings.json"),
                max_workers=3, workflow_config=self.config,
            )
        self.assertEqual(opened.call_count, 2)

        first, second = self.root / "first", self.root / "second"
        for folder in (first, second):
            for name in ("a", "b"):
                (folder / name).mkdir(parents=True)
                (folder / name / "paper.pdf").write_bytes(self.pdf1.read_bytes())
        config = resolve_workflow_config(
            provider_override="copilot", default_model="fusion",
            agent_models={"review": "review-model"}, dotenv_path=self.root / ".env",
        )
        for module in (sxs_lit_review_quality, sxs_paper_quality):
            def process(*args):
                self.assertEqual(threading.get_ident(), thread)
                return args[0], True
            output = io.StringIO()
            with self.subTest(module=module.__name__), contextlib.redirect_stdout(output), \
                 patch.object(module, "_process_and_save_single_sxs", side_effect=process) as call:
                batch = (module.perform_sxs_lit_review_batch if module is sxs_lit_review_quality
                         else module.perform_sxs_paper_quality_batch)
                batch(str(first), str(second), "paper.pdf", "paper.pdf", "A", "B",
                      output_folder=str(self.root / module.__name__), workflow_config=config)
            self.assertEqual(call.call_count, 2)
            self.assertIn("using copilot model=review-model", output.getvalue())

            empty1, empty2 = self.root / "empty1", self.root / "empty2"
            empty1.mkdir(exist_ok=True)
            empty2.mkdir(exist_ok=True)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                batch(str(empty1), str(empty2), "paper.pdf", "paper.pdf", "A", "B",
                      output_folder=str(self.root / (module.__name__ + "-legacy")), model_name="legacy-model")
            self.assertIn("using legacy-model", output.getvalue())

    def test_configured_citation_batches_do_not_use_thread_pool(self):
        project = self.root / "project"
        for name in ("a", "b"):
            paper = project / name
            (paper / "raw_materials").mkdir(parents=True)
            (paper / f"{name}.pdf").write_bytes(self.pdf1.read_bytes())
            (paper / "raw_materials" / "original_paper.pdf").write_bytes(self.pdf1.read_bytes())
            (paper / "final.pdf").write_bytes(self.pdf2.read_bytes())

        thread = threading.get_ident()
        def verify_thread(*args, **kwargs):
            self.assertEqual(threading.get_ident(), thread)
            return "paper text"

        with patch.object(citation_f1.concurrent.futures, "ThreadPoolExecutor",
                          side_effect=AssertionError("thread pool used")), \
             patch.object(citation_f1, "get_paper_references_from_pdf", side_effect=verify_thread), \
             patch.object(citation_f1, "load_paper", side_effect=verify_thread), \
             patch.object(citation_f1.ReferenceF1V1Evaluator, "process_text_to_data", return_value={}) as process:
            citation_f1.generate_gt_citations_batch(
                str(project), "raw_materials", evaluator_log_folder=str(self.root),
                workflow_config=self.config,
            )
        self.assertEqual(process.call_count, 2)

        with patch.object(citation_f1.concurrent.futures, "ThreadPoolExecutor",
                          side_effect=AssertionError("thread pool used")), \
             patch.object(citation_f1, "get_citation_f1_metrics", side_effect=verify_thread) as evaluate, \
             patch.object(citation_f1, "analyze_citation_metrics"):
            citation_f1.review_citation_f1_batch(
                str(project), gen_paper_rel_path="final.pdf", workflow_config=self.config,
            )
        self.assertEqual(evaluate.call_count, 2)

    def test_citation_batch_falls_back_to_the_actual_dataset_paper_id(self):
        for conference in ("cvpr2025", "iclr2025"):
            with self.subTest(conference=conference):
                project = self.root / conference
                paper_id = "paper-123"
                paper = project / paper_id
                paper.mkdir(parents=True)
                (paper / "final.pdf").write_bytes(self.pdf1.read_bytes())
                original = self.root / "datasets" / conference / "papers" / paper_id / f"{paper_id}.pdf"
                original.parent.mkdir(parents=True)
                original.write_bytes(self.pdf2.read_bytes())
                with patch.object(citation_f1, "DATASET_DIR", str(self.root / "datasets")), \
                     patch.object(citation_f1, "get_citation_f1_metrics", return_value={}) as evaluate, \
                     patch.object(citation_f1, "analyze_citation_metrics"), \
                     contextlib.redirect_stdout(io.StringIO()):
                    results = citation_f1.review_citation_f1_batch(
                        str(project), gen_paper_rel_path="final.pdf", workflow_config=self.config,
                    )
                self.assertEqual(Path(evaluate.call_args.kwargs["original_pdf"]), original)
                self.assertEqual(Path(results[paper_id]["real_pdf_path"]), original)

    @staticmethod
    def valid_comparison(kind, winner="tie"):
        keys = (("paper_1_analysis", "paper_2_analysis") if kind == "literature"
                else ("paper_1_holistic_analysis", "paper_2_holistic_analysis"))
        return {keys[0]: "First analysis", keys[1]: "Second analysis",
                "comparison_justification": "Comparison", "winner": winner}

    @staticmethod
    def valid_literature_rating():
        return {
            "overall_score": 5,
            "axis_scores": {
                name: {"score": 5, "justification": "Evidence"}
                for name in (
                    "coverage_and_completeness", "relevance_and_focus",
                    "critical_analysis_and_synthesis", "positioning_and_novelty",
                    "organization_and_writing", "citation_practices_and_rigor",
                )
            },
        }


if __name__ == "__main__":
    unittest.main()
