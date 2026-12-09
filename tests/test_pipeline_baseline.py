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
    from methods import paper_writer, paper_writer_with_plotting
from utils.workflow_config import resolve_workflow_config


class PipelineBaselineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.base = self.root / "output"
        materials = self.base / "raw_materials"
        materials.mkdir(parents=True)
        (materials / "idea_dense.md").write_text("Idea", encoding="utf-8")
        (materials / "experimental_log.md").write_text("Experiments", encoding="utf-8")
        figures = materials / "figures"
        figures.mkdir()
        (figures / "info.json").write_text("[]", encoding="utf-8")
        self.template = self.root / "template"
        self.template.mkdir()
        (self.template / "template.tex").write_text("Template", encoding="utf-8")
        (self.template / "guidelines.md").write_text("Guidelines", encoding="utf-8")

    def _run_pipeline(self, module, plotting, config=None):
        def write_outline(**kwargs):
            Path(kwargs["output_filepath"]).write_text('{"initial": true}', encoding="utf-8")

        def write_literature(**kwargs):
            self.assertEqual(json.loads(Path(kwargs["outline_path"]).read_text()),
                             {"initial": True})
            self.assertEqual(kwargs["cutoff_date"], "2022-10")
            output = self.base / "literature_agent_output"
            output.mkdir()
            (output / "outline_v1.json").write_text('{"updated": true}', encoding="utf-8")
            (output / "updated_template.tex").write_text("Literature", encoding="utf-8")
            (output / "references.bib").write_text("Bibliography", encoding="utf-8")
            (output / "citation_map.json").write_text('{"key": {}}', encoding="utf-8")

        def write_plot(**kwargs):
            image = self.base / "figures" / "plot.png"
            image.parent.mkdir()
            image.write_bytes(b"image")
            return [{"image_path": "figures/plot.png", "caption": "Plot caption"}]

        def write_section(**kwargs):
            Path(kwargs["output_path"]).write_text("Draft", encoding="utf-8")

        def write_refined(**kwargs):
            self.assertEqual(Path(kwargs["texfile_path"]).read_text(), "Draft")
            pdf = self.base / "content_refinement_workdir" / "refined.pdf"
            pdf.write_bytes(b"%PDF final")
            return str(pdf)

        with patch.object(module, "OutlineAgent") as outline, patch.object(
            module, "HybridLiteratureAgent"
        ) as literature, patch.object(
            module, "SectionWritingAgent"
        ) as section, patch.object(
            module, "ContentRefinementAgent"
        ) as refinement, contextlib.ExitStack() as stack:
            outline.return_value.run.side_effect = write_outline
            literature.return_value.run.side_effect = write_literature
            section.return_value.run.side_effect = write_section
            refinement.return_value.run.side_effect = write_refined
            if plotting:
                plot = stack.enter_context(patch.object(module, "PlottingAgent"))
                plot.return_value.run.side_effect = write_plot
            if config:
                stack.enter_context(patch.object(module, "validate_workflow"))
            with contextlib.redirect_stdout(io.StringIO()):
                result = module.write_single_paper(
                    str(self.base), str(self.template), writer_model_name="writer-model",
                    reflection_model_name="review-model", research_cutoff="2022-10",
                    **({"workflow_config": config} if config else {}),
                )

        self.assertTrue(result)
        self.assertEqual((self.base / "final_paper.pdf").read_bytes(), b"%PDF final")
        writeup = self.base / "latex_writeup"
        self.assertEqual((writeup / "template.tex").read_text(), "Literature")
        self.assertEqual((writeup / "references.bib").read_text(), "Bibliography")
        self.assertEqual(json.loads((self.base / "outline.json").read_text()), {"updated": True})
        self.assertEqual(outline.call_args.kwargs["model_name"], "writer-model")
        self.assertEqual(literature.call_args.kwargs["model_name"], "writer-model")
        self.assertEqual(section.call_args.kwargs["model_name"], "writer-model")
        self.assertEqual(refinement.call_args.kwargs["model_name"], "review-model")
        if plotting:
            if config:
                self.assertIs(plot.call_args.kwargs["workflow_config"], config)
            self.assertEqual(
                json.loads((writeup / "figures" / "info.json").read_text()),
                [{"name": "plot.png", "caption": "Plot caption"}],
            )
            self.assertEqual((writeup / "figures" / "plot.png").read_bytes(), b"image")

    def test_pipeline_without_plotting(self):
        self._run_pipeline(paper_writer, plotting=False)

    def test_explicit_copilot_config_reaches_every_core_agent(self):
        config = resolve_workflow_config(
            provider_override="copilot", default_model="fusion",
            dotenv_path=self.root / ".env",
        )
        with patch.object(paper_writer, "OutlineAgent") as outline, patch.object(
            paper_writer, "HybridLiteratureAgent"
        ) as literature, patch.object(
            paper_writer, "SectionWritingAgent"
        ) as section, patch.object(
            paper_writer, "ContentRefinementAgent"
        ) as refinement, patch.object(paper_writer, "validate_workflow"):
            outline.return_value.run.side_effect = lambda **kwargs: Path(
                kwargs["output_filepath"]
            ).write_text("{}")

            def write_literature(**kwargs):
                output = self.base / "literature_agent_output"
                output.mkdir()
                for name in ("outline_v1.json", "updated_template.tex", "references.bib", "citation_map.json"):
                    (output / name).write_text("{}")

            literature.return_value.run.side_effect = write_literature
            section.return_value.run.side_effect = lambda **kwargs: Path(
                kwargs["output_path"]
            ).write_text("draft")

            def write_pdf(**kwargs):
                pdf = self.base / "content_refinement_workdir" / "refined.pdf"
                pdf.write_bytes(b"%PDF")
                return str(pdf)

            refinement.return_value.run.side_effect = write_pdf
            self.assertTrue(paper_writer.write_single_paper(
                str(self.base), str(self.template), workflow_config=config,
            ))
            for agent in (outline, literature, section, refinement):
                self.assertIs(agent.call_args.kwargs["workflow_config"], config)

    def test_pipeline_with_plotting(self):
        self._run_pipeline(paper_writer_with_plotting, plotting=True)

    def test_explicit_gemini_config_reaches_plotting_agent(self):
        config = resolve_workflow_config(
            provider_override="gemini", writer_model="writer-model", reflection_model="review-model",
            dotenv_path=self.root / ".env",
        )
        self._run_pipeline(paper_writer_with_plotting, plotting=True, config=config)

    def test_both_pipelines_retry_agent_errors_then_report_failure(self):
        for module in (paper_writer, paper_writer_with_plotting):
            with self.subTest(pipeline=module.__name__), patch.object(
                module, "OutlineAgent"
            ) as outline, contextlib.redirect_stdout(io.StringIO()):
                outline.return_value.run.side_effect = RuntimeError("offline test failure")
                self.assertFalse(module.write_single_paper(str(self.base), str(self.template)))
                self.assertEqual(outline.return_value.run.call_count, 3)


if __name__ == "__main__":
    unittest.main()
