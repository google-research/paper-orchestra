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

import tempfile
import unittest
import contextlib
import io
import shutil
from pathlib import Path
from unittest.mock import patch

import pymupdf

from utils.workflow_media import render_pdf_pages
from utils.workflow_config import resolve_workflow_config
from utils.llm_adapters import InvalidOutputError, ProviderError
from utils.pdf_utils import LatexCompilationError, compile_latex
from methods.agents.section_writing_agent import SectionWritingAgent
from methods.agents.content_refinement_agent import ContentRefinementAgent


class WorkflowMediaTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("pdflatex") and shutil.which("bibtex"), "LaTeX tools required")
    def test_refinement_rejects_latex_errors_without_logging_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("log", "citations", "guidelines"):
                (root / name).write_text(name, encoding="utf-8")
            marker = "PRIVATE_SYNTHETIC_314159"
            (root / "draft").write_text(
                "\\documentclass{article}\n\\begin{document}\n"
                f"\\undefinedcommand{{{marker}}}\n\\end{{document}}\n"
            )
            config = resolve_workflow_config(
                provider_override="copilot", default_model="fusion",
                dotenv_path=root / ".env",
            )
            agent = ContentRefinementAgent(
                str(root / "log"), str(root / "citations"), str(root / "guidelines"),
                max_reflections=0, work_dir=str(root / "work"), workflow_config=config,
            )
            output = io.StringIO()
            with contextlib.redirect_stdout(output), self.assertRaises(ProviderError) as caught:
                agent.run(str(root / "draft"))
            self.assertNotIn(marker, output.getvalue())
            self.assertNotIn(marker, str(caught.exception))
            self.assertFalse((root / "work" / "final_refined_paper.pdf").exists())

    @unittest.skipUnless(shutil.which("pdflatex") and shutil.which("bibtex"), "LaTeX tools required")
    def test_strict_compilation_preserves_success_and_hides_fatal_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "paper.tex"
            destination = root / "paper-final.pdf"
            source.write_text("\\documentclass{article}\n\\begin{document}\nHello.\n\\end{document}\n")
            compile_latex(str(root), str(destination), "paper", strict=True)
            self.assertTrue(destination.exists())
            source.write_text("\\documentclass{article}\n\\undefinedcommand{PRIVATE_MARKER}\n")
            logs = io.StringIO()
            with contextlib.redirect_stdout(logs), self.assertRaises(LatexCompilationError) as caught:
                compile_latex(str(root), str(destination), "paper", strict=True)
            self.assertNotIn("PRIVATE_MARKER", logs.getvalue())
            self.assertNotIn("PRIVATE_MARKER", str(caught.exception))

    @unittest.skipUnless(shutil.which("pdflatex") and shutil.which("bibtex"), "LaTeX tools required")
    def test_strict_compilation_checks_bibtex_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "paper.tex").write_text(
                "\\documentclass{article}\n\\begin{document}\n"
                "Reference \\cite{example}.\\bibliographystyle{plain}\\bibliography{references}\n"
                "\\end{document}\n"
            )
            (root / "references.bib").write_text(
                "@article{example, title={Example}, author={A Author}, year={2020}}\n"
            )
            compile_latex(str(root), str(root / "final.pdf"), "paper", strict=True)
            self.assertTrue((root / "final.pdf").exists())
            (root / "references.bib").unlink()
            with self.assertRaisesRegex(LatexCompilationError, "bibtex failed"):
                compile_latex(str(root), str(root / "failed.pdf"), "paper", strict=True)
            self.assertFalse((root / "failed.pdf").exists())

    @unittest.skipUnless(shutil.which("pdflatex") and shutil.which("bibtex"), "LaTeX tools required")
    def test_strict_compilation_resolves_citations_in_included_sections(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "paper.tex").write_text(
                "\\documentclass{article}\n\\begin{document}\n\\include{section}\n"
                "\\bibliographystyle{plain}\\bibliography{references}\n\\end{document}\n"
            )
            (root / "section.tex").write_text("See \\cite{example}.\n")
            (root / "references.bib").write_text(
                "@article{example, title={Example Paper}, author={A Author}, year={2020}}\n"
            )
            pdf = root / "final.pdf"
            compile_latex(str(root), str(pdf), "paper", strict=True)
            with pymupdf.open(str(pdf)) as document:
                self.assertIn("example paper", "".join(page.get_text() for page in document).lower())

    def test_pdf_pages_are_rendered_in_order_as_png_images(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paper.pdf"
            document = pymupdf.open()
            document.new_page().insert_text((50, 50), "first page")
            document.new_page().insert_text((50, 50), "second page")
            document.save(path)
            document.close()
            images = render_pdf_pages(path)
        self.assertEqual(len(images), 2)
        self.assertTrue(all(image.mime_type == "image/png" for image in images))
        self.assertTrue(all(image.data.startswith(b"\x89PNG\r\n\x1a\n") for image in images))
        self.assertNotEqual(images[0].data, images[1].data)

    def test_section_writer_passes_figures_to_selected_backend(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("outline", "template", "idea", "log", "guidelines"):
                (root / name).write_text(name, encoding="utf-8")
            (root / "citations.json").write_text("{}")
            (root / "info.json").write_text('[{"name":"figure.jpeg","caption":"Figure"}]')
            (root / "figure.jpeg").write_bytes(b"image-bytes")
            config = resolve_workflow_config(
                provider_override="copilot", default_model="fusion",
                dotenv_path=root / ".env",
            )
            agent = SectionWritingAgent(
                *(str(root / name) for name in (
                    "outline", "template", "idea", "log", "citations.json",
                    "info.json", "guidelines",
                )), workflow_config=config,
            )
            with patch("utils.workflow_config.generate") as generate, \
                 patch("methods.agents.section_writing_agent.call_llm_with_images") as legacy:
                generate.return_value.output = "Revised LaTeX"
                agent.run(str(root / "output.tex"))
            self.assertEqual((root / "output.tex").read_text(), "Revised LaTeX")
            request = generate.call_args.args[0]
            self.assertEqual(request.provider, "copilot")
            self.assertEqual(request.inputs[-1].data, b"image-bytes")
            self.assertIn("Filename: figure.jpeg\n", request.inputs[0].text)
            legacy.assert_not_called()

    def test_refinement_sends_rendered_paper_to_selected_backend(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("log", "citations", "guidelines", "draft"):
                (root / name).write_text(name, encoding="utf-8")
            config = resolve_workflow_config(
                provider_override="copilot", default_model="fusion",
                dotenv_path=root / ".env",
            )
            agent = ContentRefinementAgent(
                str(root / "log"), str(root / "citations"), str(root / "guidelines"),
                max_reflections=1, work_dir=str(root / "work"), workflow_config=config,
            )

            def compile_pdf(_work_dir, output, _name, **_kwargs):
                document = pymupdf.open()
                document.new_page().insert_text((50, 50), "Paper")
                document.save(output)
                document.close()

            with patch("methods.agents.content_refinement_agent.compile_latex", side_effect=compile_pdf), \
                 patch("methods.agents.content_refinement_agent.pdf_to_grid_images"), \
                 patch.object(agent, "_get_peer_review", side_effect=[({"Overall": 5}, 5.0), ({"Overall": 6}, 6.0)]), \
                 patch.object(agent, "_get_formatting_review", return_value={"figure_and_tables": {}, "other_issues": []}), \
                 patch("utils.workflow_config.generate") as generate, \
                 patch("methods.agents.content_refinement_agent.call_gemini_with_contents") as gemini:
                generate.return_value.output = {"json": {}, "latex": "Revised"}
                output = agent.run(str(root / "draft"))
            self.assertTrue(Path(output).exists())
            request = generate.call_args.args[0]
            self.assertEqual(request.provider, "copilot")
            self.assertEqual(request.inputs[0].mime_type, "image/png")
            self.assertTrue(request.inputs[0].data.startswith(b"\x89PNG"))
            gemini.assert_not_called()

    def test_refinement_fails_for_incomplete_formatting_review(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("log", "citations", "guidelines", "draft"):
                (root / name).write_text(name, encoding="utf-8")
            screenshot = root / "screenshot.png"
            screenshot.write_bytes(b"image")
            config = resolve_workflow_config(
                provider_override="copilot", default_model="fusion",
                dotenv_path=root / ".env",
            )
            agent = ContentRefinementAgent(
                str(root / "log"), str(root / "citations"), str(root / "guidelines"),
                max_reflections=0, work_dir=str(root / "work"), workflow_config=config,
            )

            def compile_pdf(_work_dir, output, _name, **_kwargs):
                Path(output).write_bytes(b"pdf")

            with patch("methods.agents.content_refinement_agent.compile_latex", side_effect=compile_pdf), \
                 patch("methods.agents.content_refinement_agent.pdf_to_grid_images",
                       return_value=[str(screenshot)]), \
                 patch.object(agent, "_get_peer_review", return_value=({"Overall": 5}, 5.0)), \
                 patch("utils.workflow_config.generate") as generate:
                generate.return_value.output = {}
                with self.assertRaises(InvalidOutputError):
                    agent.run(str(root / "draft"))


if __name__ == "__main__":
    unittest.main()
