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

"""Offline tests for the independently installable research skill."""

import copy
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import urllib.error


SKILL = Path(__file__).resolve().parents[1] / "skills" / "paper-orchestra-writing"
spec = importlib.util.spec_from_file_location("research_project", SKILL / "scripts/research_project.py")
if spec is None or spec.loader is None:
    raise ImportError("Cannot load portable research helper.")
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


class CopilotSkillTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "research"
        self.enterContext(patch.dict(helper.os.environ, {"OPENALEX_API_KEY": ""}))

    def test_scaffold_preserves_data_and_refuses_conflicts_without_partial_writes(self):
        (self.root / "datasets").mkdir(parents=True)
        data = self.root / "datasets" / "results.csv"
        data.write_text("accuracy\n0.7\n")
        helper.initialize(self.root)
        idea = self.root / "raw_materials" / "idea.md"
        idea.write_text("User-authored idea")
        (self.root / "manuscript" / "review.md").unlink()
        with self.assertRaisesRegex(ValueError, "Scaffold conflicts"):
            helper.initialize(self.root)
        self.assertEqual(idea.read_text(), "User-authored idea")
        self.assertEqual(data.read_text(), "accuracy\n0.7\n")
        self.assertFalse((self.root / "manuscript" / "review.md").exists())

    def test_scaffold_refuses_symlink_escape_before_creating_files(self):
        self.root.mkdir()
        outside = Path(self.temporary.name) / "outside"
        outside.mkdir()
        (self.root / "raw_materials").symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "Scaffold conflicts"):
            helper.initialize(self.root)
        self.assertEqual(list(outside.iterdir()), [])
        self.assertFalse((self.root / "STATUS.md").exists())

    @staticmethod
    def record():
        return {
            "id": "https://openalex.org/W123", "title": "A study",
            "publication_date": "2024-02-29", "doi": None,
            "authorships": [{"author": {"display_name": "A Researcher"}}],
            "abstract_inverted_index": {"Evidence": [0], "only.": [1]},
        }

    def test_search_records_candidates_and_enforces_exact_cutoff(self):
        late = {**self.record(), "publication_date": "2024-03-01"}
        response = io.StringIO(json.dumps({"results": [self.record(), late]}))
        with patch.object(helper.urllib.request, "build_opener") as opener:
            opener.return_value.open.return_value = response
            result = helper.search("approved topic", "2024-03", 10)
            request = opener.return_value.open.call_args.args[0]
        self.assertIn("to_publication_date%3A2024-02-29", request.full_url)
        self.assertEqual(len(result["candidates"]), 1)
        candidate = result["candidates"][0]
        self.assertEqual(candidate["abstract"], "Evidence only.")
        self.assertIn("candidate-only", candidate["verification"])

    def test_search_surfaces_auth_and_malformed_results_without_leaking_url(self):
        failure = urllib.error.HTTPError(
            "https://api.openalex.org/works?api_key=PRIVATE", 401, "Denied", {}, None,
        )
        with patch.object(helper.urllib.request, "build_opener") as opener:
            opener.return_value.open.side_effect = failure
            with self.assertRaisesRegex(ValueError, "HTTP 401") as caught:
                helper.search("topic", "2024-02", 10)
        self.assertNotIn("PRIVATE", str(caught.exception))
        with patch.object(helper.urllib.request, "build_opener") as opener:
            opener.return_value.open.return_value = io.StringIO('{"results": {}}')
            with self.assertRaisesRegex(ValueError, "results must be a list"):
                helper.search("topic", "2024-02", 10)

    def test_denied_config_prevents_network_and_invalid_dates_fail(self):
        config = json.loads((SKILL / "config.json").read_text())
        denied = copy.deepcopy(config)
        denied["security"]["network"]["allowedHosts"] = []
        with patch.object(helper.json, "loads", return_value=denied), \
             patch.object(helper.urllib.request, "build_opener") as opener:
            with self.assertRaisesRegex(ValueError, "does not authorize"):
                helper.search("topic", "2024-02", 10)
            opener.assert_not_called()
        for value in ("2024-13", "2024-2", "0000-02"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                helper.cutoff_date(value)

    def test_failed_build_marks_old_pdf_as_unusable(self):
        helper.initialize(self.root)
        (self.root / "build" / "main.pdf").write_bytes(b"old PDF")
        with patch.object(helper.shutil, "which", return_value="/tool"), \
             patch.object(helper.subprocess, "run") as run:
            run.return_value = subprocess.CompletedProcess(["pdflatex"], 1, "Failed")
            with self.assertRaisesRegex(ValueError, "pdflatex failed"):
                helper.compile_project(self.root)
        report = json.loads((self.root / "build" / "compilation.json").read_text())
        self.assertEqual(report["status"], "failed")
        self.assertFalse(report["submission_ready"])

    def test_successful_process_cannot_reuse_a_stale_pdf(self):
        helper.initialize(self.root)
        build = self.root / "build"
        (build / "main.pdf").write_bytes(b"old PDF")

        def no_pdf(command, **_kwargs):
            (build / "main.aux").write_text("")
            (build / "main.log").write_text("No PDF produced.")
            return subprocess.CompletedProcess(command, 0, "No PDF produced.")

        with patch.object(helper.shutil, "which", return_value="/tool"), \
             patch.object(helper.subprocess, "run", side_effect=no_pdf):
            with self.assertRaisesRegex(ValueError, "produced no PDF"):
                helper.compile_project(self.root)
        self.assertFalse((build / "main.pdf").exists())
        self.assertEqual(json.loads((build / "compilation.json").read_text())["status"], "failed")

    @unittest.skipUnless(shutil.which("pdflatex") and shutil.which("bibtex"), "LaTeX unavailable")
    def test_portable_scaffold_compiles_and_bibtex_build_resolves_citation(self):
        helper.initialize(self.root)
        source = self.root / "manuscript" / "main.tex"
        source.write_text(source.read_text().replace(
            "Add only verified references and supported comparisons.",
            r"One supported reference \cite{example2024}.",
        ))
        (source.parent / "references.bib").write_text(
            "@article{example2024, title={Example}, author={A Researcher}, "
            "journal={Journal}, year={2024}}\n"
        )
        pdf = helper.compile_project(self.root)
        self.assertTrue(pdf.read_bytes().startswith(b"%PDF"))
        self.assertTrue((self.root / "build" / "main.bbl").is_file())
        report = json.loads((self.root / "build" / "compilation.json").read_text())
        self.assertEqual(report["status"], "compiled")
        self.assertFalse(report["submission_ready"])

    @unittest.skipUnless(shutil.which("pdflatex") and shutil.which("bibtex"), "LaTeX unavailable")
    def test_unresolved_citation_is_a_failed_build(self):
        helper.initialize(self.root)
        source = self.root / "manuscript" / "main.tex"
        source.write_text(source.read_text().replace(
            "Add only verified references and supported comparisons.", r"\cite{missing}",
        ))
        with self.assertRaises(ValueError):
            helper.compile_project(self.root)
        report = json.loads((self.root / "build" / "compilation.json").read_text())
        self.assertEqual(report["status"], "failed")


if __name__ == "__main__":
    unittest.main()
