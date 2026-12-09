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

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

from methods.paper_writer import write_single_paper
from utils.llm_adapters import LLMResponse, MediaInput
from utils.workflow_config import resolve_workflow_config
from utils.literature_cache import LiteratureCache


class CopilotCoreWorkflowTests(unittest.TestCase):
    def test_non_plotting_workflow_creates_artifacts_without_gemini_or_network(self):
        self._run_workflow(unresolved=False)

    def test_unresolved_citation_still_produces_a_marked_draft_without_network(self):
        self._run_workflow(unresolved=True)

    def test_formatting_cannot_remove_draft_warnings_from_exported_source(self):
        self._run_workflow(unresolved=True, formatting_fix=True)

    def _run_workflow(self, unresolved, formatting_fix=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "output"
            materials = output / "raw_materials"
            materials.mkdir(parents=True)
            (materials / "idea_dense.md").write_text("Idea", encoding="utf-8")
            (materials / "experimental_log.md").write_text("Experiment", encoding="utf-8")
            template = root / "template"
            template.mkdir()
            (template / "template.tex").write_text("Template", encoding="utf-8")
            (template / "guidelines.md").write_text("Guidelines", encoding="utf-8")
            config = resolve_workflow_config(
                provider_override="copilot", default_model="fusion",
                search_provider="semantic_scholar",
                dotenv_path=root / ".env",
            )
            outline = {
                "intro_related_work_plan": {
                    "introduction_strategy": {"search_directions": ["foundations"]},
                    "related_work_strategy": {"subsections": []},
                },
                "section_plan": [],
            }
            seen = []
            if unresolved:
                outline["section_plan"] = [{
                    "section_title": "Methods", "subsections": [{
                        "subsection_title": "Backbone", "citation_hints": ["ViT-B"],
                    }],
                }]

            def generate(request):
                seen.append(request)
                self.assertEqual(request.provider, "copilot")
                if request.output_mode == "json_latex":
                    result = {"json": {"actions": []}, "latex": r"\documentclass{article}\begin{document}Revised.\end{document}"}
                elif request.output_mode == "latex":
                    result = r"\documentclass{article}\begin{document}Draft.\end{document}"
                elif request.output_mode == "json" and "Rewrite this citation hint" in request.inputs[0].text:
                    result = {"query": "ViT-B"}
                elif request.output_mode == "json" and "paper_ids" in request.inputs[0].text:
                    result = {"paper_ids": ["id"]}
                elif any(isinstance(item, MediaInput) for item in request.inputs):
                    result = {"figure_and_tables": {}, "other_issues": (
                        [{"detected_issue": "Fix spacing"}] if formatting_fix else []
                    )}
                elif request.system_instruction:
                    result = {"Overall": 6}
                else:
                    result = outline
                return LLMResponse("response", result, "copilot", request.model)

            def compile_pdf(_work_dir, destination, _name, **_kwargs):
                if unresolved:
                    source = (Path(_work_dir) / f"{_name}.tex").read_text()
                    self.assertIn("DRAFT: unresolved citations", source)
                    self.assertIn("[citation needed:", source)
                document = pymupdf.open()
                page = document.new_page()
                page.insert_text((50, 50), "Paper content. " * 12)
                document.save(destination)
                document.close()

            record = {
                "paperId": "id", "title": "Grounded Methods", "year": 2020,
                "authors": [{"name": "A Author"}], "abstract": "Abstract",
                "venue": "Conference", "publicationDate": "2020-01-01",
            }
            with patch("utils.workflow_config.generate", side_effect=generate), \
                 patch("utils.scholar_utils.requests.get") as search, \
                 patch("methods.paper_writer.validate_workflow"), \
                 patch("methods.agents.content_refinement_agent.compile_latex", side_effect=compile_pdf), \
                 patch("utils.llm_adapters.get_genai_client") as gemini, \
                 patch("socket.socket.connect", side_effect=AssertionError("unexpected network")):
                search.return_value.status_code = 200
                search.return_value.json.return_value = {"data": [] if unresolved else [record]}
                self.assertTrue(write_single_paper(
                    str(output), str(template), research_cutoff="2024-09",
                    workflow_config=config,
                    literature_cache=LiteratureCache(root / "cache"),
                ))
            gemini.assert_not_called()
            self.assertTrue((output / "final_paper.pdf").exists())
            if unresolved:
                report = json.loads((output / "literature_agent_output" / "unresolved_citations.json").read_text())
                self.assertEqual(report["status"], "incomplete_draft")
                self.assertEqual((output / "latex_writeup" / "references.bib").read_text(), "")
                self.assertIn("citation needed", (output / "latex_writeup" / "raw_draft_paper.tex").read_text())
                exported = (output / "content_refinement_workdir" / "final_refined_paper.tex").read_text()
                self.assertIn("DRAFT: unresolved citations", exported)
                self.assertIn("[citation needed:", exported)
            else:
                self.assertIn("Grounded Methods", (output / "latex_writeup" / "references.bib").read_text())
                self.assertTrue(json.loads((output / "literature_agent_output" / "citation_map.json").read_text()))
            self.assertTrue((output / "outline.json").exists())
            self.assertTrue((output / "latex_writeup" / "raw_draft_paper.tex").exists())
            self.assertTrue(any(
                request.output_mode == "json_latex" and
                any(isinstance(item, MediaInput) for item in request.inputs)
                for request in seen
            ))


if __name__ == "__main__":
    unittest.main()
