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
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

with contextlib.redirect_stdout(io.StringIO()):
    from methods.agents import literature_review_agent, outline_agent
    from utils import gemini_utils, llm_backend_utils, openai_utils


class BackendBaselineTests(unittest.TestCase):
    def test_text_routing_and_openai_config_translation(self):
        response = {"raw_response": '{"ok": true}', "parsed_response": {"ok": True}}
        config = {"system_instruction": "System", "temperature": 0.3}
        with patch.object(
            llm_backend_utils, "call_openai_models_with_text_prompt", return_value=response
        ) as openai, patch.object(
            llm_backend_utils, "call_gemini_with_text_prompt", return_value=response
        ) as gemini:
            self.assertEqual(
                llm_backend_utils.call_llm_with_text_prompt("Request", "gpt-test", config),
                response,
            )
            self.assertEqual(openai.call_args.kwargs["system_prompt"], "System")
            self.assertEqual(openai.call_args.kwargs["generation_configs"], {})
            self.assertEqual(config["temperature"], 0.3)
            gemini.assert_not_called()

            self.assertEqual(
                llm_backend_utils.call_llm_with_text_prompt("Request", "gemini-test", config),
                response,
            )
            self.assertEqual(gemini.call_args.kwargs["generation_configs"], config)

    def test_provider_error_propagates_without_fallback(self):
        with patch.object(
            llm_backend_utils, "call_openai_models_with_text_prompt",
            side_effect=RuntimeError("provider unavailable"),
        ), patch.object(llm_backend_utils, "call_gemini_with_text_prompt") as gemini:
            with self.assertRaisesRegex(RuntimeError, "provider unavailable"):
                llm_backend_utils.call_llm_with_text_prompt("Request", "gpt-test")
            gemini.assert_not_called()

    def test_existing_json_and_latex_parsers(self):
        response = '```json\n{"items": [1, 2],}\n```'
        for parser in (gemini_utils.parse_gemini_json_results,
                       openai_utils.parse_openai_json_results):
            with self.subTest(parser=parser.__name__):
                self.assertEqual(parser(response), {"items": [1, 2]})
        combined = '```json\n{"action": "revise"}\n```\n```latex\nText\n```'
        self.assertEqual(
            json.loads(gemini_utils.parse_gemini_json_latex_response(combined)),
            {"json": {"action": "revise"}, "latex": "Text"},
        )

    def test_gemini_retries_a_transient_error(self):
        client = Mock()
        client.models.generate_content.side_effect = [
            RuntimeError("temporary error"), Mock(text='{"ok": true}'),
        ]
        with patch.object(gemini_utils, "get_genai_client", return_value=client), \
             patch.object(gemini_utils.time, "sleep"), \
             contextlib.redirect_stdout(io.StringIO()):
            response = gemini_utils.call_gemini_with_contents(
                contents=["request"], model_name="gemini-test", max_retries=2,
            )
        self.assertEqual(response["parsed_response"], {"ok": True})
        self.assertEqual(client.models.generate_content.call_count, 2)

    def test_openai_retries_and_preserves_system_and_user_messages(self):
        client = Mock()
        response = Mock(choices=[Mock(message=Mock(content='{"ok": true}'))])
        client.chat.completions.create.side_effect = [RuntimeError("temporary error"), response]
        with patch.object(openai_utils, "get_openai_client", return_value=client), \
             patch.object(openai_utils.time, "sleep"), \
             contextlib.redirect_stdout(io.StringIO()):
            result = openai_utils.call_openai_models_with_text_prompt(
                "Request", "gpt-test", system_prompt="System", max_retries=2,
            )
        self.assertEqual(result["parsed_response"], {"ok": True})
        self.assertEqual(client.chat.completions.create.call_count, 2)
        messages = client.chat.completions.create.call_args.kwargs["messages"]
        self.assertEqual(messages[0], {"role": "system", "content": "System"})
        self.assertEqual(messages[1]["content"], [{"type": "text", "text": "Request"}])

    def test_openai_image_input_preserves_image_order(self):
        response = {"raw_response": "latex", "parsed_response": "latex"}
        with patch.object(
            llm_backend_utils, "get_openai_image_part_from_path",
            side_effect=lambda path: [{"type": "image", "path": path}],
        ), patch.object(
            llm_backend_utils, "call_openai_models_with_content", return_value=response
        ) as call:
            result = llm_backend_utils.call_llm_with_images(
                "Describe", ["first.png", "second.png"], "gpt-test",
                generation_configs={"system_instruction": "System"},
            )
        self.assertEqual(result, response)
        self.assertEqual(
            call.call_args.kwargs["content"],
            [{"type": "text", "text": "Describe"},
             {"type": "image", "path": "first.png"},
             {"type": "image", "path": "second.png"}],
        )
        self.assertEqual(call.call_args.kwargs["system_prompt"], "System")

    def test_pdf_input_differs_by_provider(self):
        response = {"raw_response": "ok", "parsed_response": "ok"}
        with tempfile.TemporaryDirectory() as directory:
            pdf = Path(directory) / "paper.pdf"
            pdf.write_bytes(b"%PDF sample")
            with patch.object(
                llm_backend_utils, "load_paper", return_value="Extracted text"
            ), patch.object(
                llm_backend_utils, "call_openai_models_with_text_prompt", return_value=response
            ) as openai, patch.object(
                llm_backend_utils, "call_gemini_with_contents", return_value=response
            ) as gemini:
                llm_backend_utils.call_llm_with_pdf(str(pdf), "Review", "gpt-test")
                llm_backend_utils.call_llm_with_pdf(str(pdf), "Review", "gemini-test")
        self.assertIn("Extracted text", openai.call_args.kwargs["prompt"])
        parts = gemini.call_args.kwargs["contents"]
        self.assertEqual(parts[0].inline_data.data, b"%PDF sample")
        self.assertEqual(parts[0].inline_data.mime_type, "application/pdf")
        self.assertEqual(parts[1].text, "Review")


class AgentBaselineTests(unittest.TestCase):
    def test_outline_passes_inputs_and_writes_parsed_json(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("idea.md", "log.md", "template.tex", "guidelines.md"):
                (root / name).write_text(f"content for {name}", encoding="utf-8")
            output = root / "outline.json"
            expected = {"section_plan": []}
            with patch.object(
                outline_agent, "call_gemini_with_contents",
                return_value={"parsed_response": expected},
            ) as call:
                result = outline_agent.OutlineAgent("test-model", "2024-09").run(
                    str(root / "idea.md"), str(root / "log.md"),
                    str(root / "template.tex"), str(root / "guidelines.md"), str(output),
                )
            self.assertEqual(result, expected)
            self.assertEqual(json.loads(output.read_text()), expected)
            texts = [part.text for part in call.call_args.kwargs["contents"]]
            self.assertIn("2024-09", texts[0])
            self.assertIn("content for idea.md", texts[1])
            self.assertIn("content for log.md", texts[2])
            self.assertEqual(call.call_args.kwargs["model_name"], "test-model")

    def test_literature_search_enrichment_and_synthesis_write_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("idea.md", "log.md", "template.tex", "guidelines.md"):
                (root / name).write_text(f"content for {name}", encoding="utf-8")
            outline = {
                "intro_related_work_plan": {
                    "introduction_strategy": {
                        "search_directions": ["find foundational work"],
                        "problem_gap_hypothesis": "test gap",
                    },
                    "related_work_strategy": {"subsections": []},
                },
                "section_plan": [],
            }
            outline_path = root / "outline.json"
            outline_path.write_text(json.dumps(outline), encoding="utf-8")
            agent = literature_review_agent.HybridLiteratureAgent(
                str(root / "idea.md"), str(root / "log.md"), str(root / "template.tex"),
                str(root / "guidelines.md"), str(root / "output"), model_name="writer",
            )
            candidate = {"title": "Grounded Methods", "year": 2020, "reason": "relevant"}
            metadata = {
                "title": "Grounded Methods", "year": 2020, "authors": [{"name": "Jane Doe"}],
                "abstract": "An abstract", "venue": "Test Venue",
                "publicationDate": "2020-01-01",
            }

            def respond(**kwargs):
                if "tools" in kwargs["generation_configs"]:
                    return {"parsed_response": {"candidates": [candidate]}}
                return {"parsed_response": "Updated LaTeX"}

            with patch.object(
                literature_review_agent, "call_gemini_with_contents", side_effect=respond
            ) as llm, patch.object(
                literature_review_agent, "search_scholarly_papers", return_value=[metadata]
            ) as scholar, patch("time.sleep"):
                agent.run(str(outline_path), cutoff_date="2024-09")

            scholar.assert_called_once_with("Grounded Methods", limit=3)
            discovery, synthesis = llm.call_args_list
            self.assertEqual(discovery.kwargs["model_name"], "gemini-3-flash-preview")
            self.assertIn("find foundational work", discovery.kwargs["contents"][0])
            self.assertEqual(synthesis.kwargs["model_name"], "writer")
            payload = json.loads(synthesis.kwargs["contents"][1])
            self.assertEqual(payload["collected_papers"][0]["abstract"], "An abstract")
            key = payload["citation_checklist"][0]
            output = root / "output"
            self.assertEqual((output / "updated_template.tex").read_text(), "Updated LaTeX")
            self.assertIn(key, (output / "references.bib").read_text())
            self.assertEqual(json.loads((output / "citation_map.json").read_text())[key]["title"],
                             "Grounded Methods")
            updated = json.loads((output / "outline_v1.json").read_text())
            self.assertIn(key, updated["intro_related_work_plan"]["introduction_strategy"]
                          ["citation_candidates"])

    def test_literature_search_does_not_hide_service_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            agent = literature_review_agent.HybridLiteratureAgent(
                str(root / "idea"), str(root / "log"), str(root / "template"),
                str(root / "guidelines"), str(root / "output"),
            )
            task = {"section": "Introduction", "focus": "query", "search_type": "exploration"}
            with patch.object(agent, "_discover_candidates", side_effect=RuntimeError("offline")) \
                    as discover, contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "offline"):
                    agent._process_search_task_google(task, {}, "2024-09")
            self.assertEqual(discover.call_count, 1)


if __name__ == "__main__":
    unittest.main()
