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
from unittest.mock import patch

with contextlib.redirect_stdout(io.StringIO()):
    from autoraters import agent_review
    from methods.agents import content_refinement_agent, section_writing_agent


class WritingBaselineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name, contents in {
            "outline.json": '{"section_plan": []}',
            "template.tex": "Existing introduction",
            "idea.md": "Research idea",
            "log.md": "Experimental results",
            "guidelines.md": "Conference guidelines",
            "citations.json": json.dumps({
                "Doe2020": {"title": "Prior work", "authors": ["Jane Doe"],
                            "year": 2020, "abstract": "A relevant abstract"},
            }),
        }.items():
            (self.root / name).write_text(contents, encoding="utf-8")

    def test_section_writer_passes_context_and_raster_images(self):
        figures = self.root / "figures"
        figures.mkdir()
        (figures / "plot.png").write_bytes(b"image")
        (figures / "diagram.pdf").write_bytes(b"pdf")
        (figures / "info.json").write_text(json.dumps([
            {"name": "plot.png", "caption": "Plot"},
            {"name": "diagram.pdf", "caption": "Diagram"},
        ]), encoding="utf-8")
        agent = section_writing_agent.SectionWritingAgent(
            str(self.root / "outline.json"), str(self.root / "template.tex"),
            str(self.root / "idea.md"), str(self.root / "log.md"),
            str(self.root / "citations.json"), str(figures / "info.json"),
            str(self.root / "guidelines.md"), model_name="writer",
        )
        output = self.root / "draft.tex"
        with patch.object(
            section_writing_agent, "call_llm_with_images",
            return_value={"parsed_response": "Completed LaTeX"},
        ) as call, contextlib.redirect_stdout(io.StringIO()):
            result = agent.run(str(output))
        self.assertEqual(result, "Completed LaTeX")
        self.assertEqual(output.read_text(), "Completed LaTeX")
        self.assertEqual(call.call_args.kwargs["model_name"], "writer")
        self.assertEqual(call.call_args.kwargs["images"], [str(figures / "plot.png")])
        prompt = call.call_args.kwargs["prompt"]
        for text in ("Research idea", "Experimental results", "Doe2020", "diagram.pdf"):
            self.assertIn(text, prompt)
        self.assertIn("system_instruction", call.call_args.kwargs["generation_configs"])

    def test_reviewer_passes_paper_and_returns_parsed_review(self):
        review = {"Overall": 7, "Decision": "Accept"}
        with patch.object(
            agent_review, "call_gemini_with_text_prompt",
            return_value={"parsed_response": review},
        ) as call, contextlib.redirect_stdout(io.StringIO()):
            result = agent_review.perform_review_agentreview(
                "Draft paper", "reviewer", num_review_ensemble=1
            )
        self.assertEqual(result, review)
        self.assertEqual(call.call_args.kwargs["model_name"], "reviewer")
        self.assertIn("Draft paper", call.call_args.kwargs["prompt"])
        self.assertIn("system_instruction", call.call_args.kwargs["generation_configs"])

    def test_refinement_sends_pdf_and_saves_accepted_revision(self):
        work = self.root / "work"
        draft = self.root / "draft.tex"
        draft.write_text("Draft", encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            agent = content_refinement_agent.ContentRefinementAgent(
                str(self.root / "log.md"), str(self.root / "citations.json"),
                str(self.root / "guidelines.md"), model_name="reviewer",
                max_reflections=1, work_dir=str(work),
            )

        def compile_pdf(work_dir, output_path, tex_name):
            Path(output_path).write_bytes(b"%PDF " + tex_name.encode())

        response = {"parsed_response": json.dumps({
            "json": {"actions_taken": ["Revised"]}, "latex": "Revised LaTeX",
        })}
        with patch.object(
            content_refinement_agent, "compile_latex", side_effect=compile_pdf
        ), patch.object(
            content_refinement_agent, "pdf_to_grid_images"
        ), patch.object(
            agent, "_get_peer_review",
            side_effect=[({"Overall": 5}, 5.0), ({"Overall": 6}, 6.0)],
        ), patch.object(
            agent, "_get_formatting_review",
            return_value={"figure_and_tables": {}, "other_issues": []},
        ), patch.object(
            content_refinement_agent, "call_gemini_with_contents", return_value=response
        ) as call, contextlib.redirect_stdout(io.StringIO()):
            result = agent.run(str(draft))

        self.assertEqual(Path(result).read_bytes(), b"%PDF refined_paper_v1")
        self.assertEqual((work / "final_refined_paper.tex").read_text(), "Revised LaTeX")
        parts = call.call_args.kwargs["contents"]
        self.assertEqual(parts[0].inline_data.data, b"%PDF initial_draft")
        self.assertIn("Experimental results", parts[1].text)
        self.assertEqual(call.call_args.kwargs["model_name"], "reviewer")
        self.assertIn("system_instruction", call.call_args.kwargs["generation_configs"])


if __name__ == "__main__":
    unittest.main()
