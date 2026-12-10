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

"""Offline process-boundary tests for the CLI-backed research skill."""

import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tests.test_copilot_skill import SKILL, helper


spec = importlib.util.spec_from_file_location("run_pipeline", SKILL / "scripts/run_pipeline.py")
if spec is None or spec.loader is None:
    raise ImportError("Cannot load the CLI bridge.")
bridge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bridge)

FAKE_CLI = '''
import json
import os
from pathlib import Path
import sys

if "--help" in sys.argv:
    print("--raw_materials_dir --output_dir --latex_template_dir --idea_filename "
          "--llm_provider --llm_model --literature_search")
else:
    args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    root = Path(args["--output_dir"])
    inputs = Path(args["--raw_materials_dir"])
    (root / "received.json").write_text(json.dumps({
        "args": args, "cwd": os.getcwd(),
        "idea": (inputs / args["--idea_filename"]).read_text(),
        "log": (inputs / args["--experimental_log_filename"]).read_text(),
    }))
    mode = os.environ.get("PAPER_ORCHESTRA_TEST_MODE", "success")
    if mode == "fail":
        print("Simulated provider failure")
        sys.exit(7)
    if mode != "missing_pdf":
        (root / "final_paper.pdf").write_bytes(b"%PDF-1.4\\nOffline boundary fixture, not a real paper.")
    reports = root / "literature_agent_output"
    reports.mkdir()
    payload = {"unresolved_citations": [{"id": "C1"}] if mode == "unresolved" else []}
    if mode == "malformed":
        payload = {"unresolved_citations": "invalid"}
    (reports / "unresolved_citations.json").write_text(json.dumps(payload))
'''


class CopilotPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.engine = root / "engine"
        self.engine.mkdir()
        for folder in ("methods", "utils"):
            (self.engine / folder).mkdir()
        (self.engine / "methods/paper_writer.py").write_text("")
        (self.engine / "utils/workflow_config.py").write_text("")
        (self.engine / "requirements.txt").write_text("")
        (self.engine / "paper_writing_cli.py").write_text(FAKE_CLI)
        self.git("init", "--quiet")
        self.git("add", "methods", "utils", "requirements.txt", "paper_writing_cli.py")
        self.git(
            "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
            "commit", "--quiet", "-m",
            "Offline engine fixture\n\nCo-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>",
        )
        self.revision = self.git("rev-parse", "HEAD").strip()
        self.project = root / "research project"
        helper.initialize(self.project)
        for filename, text in {
            "idea.md": "Compare calibrated sensors.",
            "experimental_log.md": "Trial A error: 0.8 C.",
            "methods.md": "Use repeated paired measurements.",
            "results.md": "Trial B error: 0.7 C.",
            "constraints.md": "Do not infer statistical significance.",
        }.items():
            (self.project / "raw_materials" / filename).write_text(text)
        self.template = root / "trusted template"
        self.template.mkdir()
        (self.template / "template.tex").write_text("Trusted fixture")
        (self.template / "guidelines.md").write_text("Anonymous draft")
        self.settings = {
            "engine_dir": str(self.engine), "python": sys.executable,
            "revision": self.revision, "template_dir": self.template,
            "provider": "copilot", "model": "fusion", "search": "openalex",
            "cutoff": "2026-12", "approve_network": True, "run_name": "run-001",
        }
        self.enterContext(patch.object(bridge.shutil, "which", return_value="/trusted/tool"))
        self.enterContext(patch.dict(os.environ, {"PAPER_ORCHESTRA_TEST_MODE": "success"}))

    def git(self, *args):
        return subprocess.check_output(["git", "-C", str(self.engine), *args], text=True)

    def test_external_project_invokes_cli_and_maps_all_research_inputs_without_modifying_sources(self):
        originals = {path.name: path.read_bytes() for path in (self.project / "raw_materials").glob("*.md")}
        output, report = bridge.write_paper(self.project, **self.settings)
        received = json.loads((output / "received.json").read_text())
        self.assertIn("repeated paired measurements", received["idea"])
        self.assertIn("Do not infer statistical significance", received["idea"])
        self.assertIn("Trial B error: 0.7 C.", received["log"])
        self.assertEqual(received["cwd"], str(self.project))
        self.assertEqual(received["args"]["--idea_filename"], "idea.md")
        self.assertEqual(received["args"]["--use_plotting"], "false")
        self.assertEqual(received["args"]["--llm_provider"], "copilot")
        self.assertEqual(report["engine"]["revision"], self.revision)
        self.assertEqual(report["status"], "generated")
        self.assertFalse(report["submission_ready"])
        for filename, content in originals.items():
            self.assertEqual((self.project / "raw_materials" / filename).read_bytes(), content)
            self.assertEqual(report["input_sha256"][filename], hashlib.sha256(content).hexdigest())

    def test_existing_run_is_rejected_without_overwriting_its_pdf(self):
        output, _ = bridge.write_paper(self.project, **self.settings)
        pdf = output / "final_paper.pdf"
        original = pdf.read_bytes()
        with self.assertRaisesRegex(ValueError, "already exists"):
            bridge.write_paper(self.project, **self.settings)
        self.assertEqual(pdf.read_bytes(), original)

    def test_figure_free_older_project_gets_staged_manifest_accepted_by_real_section_writer(self):
        from methods.agents.section_writing_agent import SectionWritingAgent
        from tests.test_paper_assessment import workflow_config

        original = self.project / "raw_materials/figures/info.json"
        original.unlink()
        output, _ = bridge.write_paper(self.project, **self.settings)
        staged = output / "raw_materials/figures/info.json"
        reader = SectionWritingAgent(
            "", "", "", "", "", str(staged), "", workflow_config=workflow_config(),
        )
        self.assertEqual(reader._read_json(str(staged)), [])
        self.assertFalse(original.exists())

    def test_supplied_figures_need_matching_metadata_before_launch(self):
        figures = self.project / "raw_materials/figures"
        (figures / "plot.png").write_bytes(b"Offline fixture image")
        with patch.object(bridge, "doctor") as doctor:
            with self.assertRaisesRegex(ValueError, "Describe every"):
                bridge.write_paper(self.project, **self.settings)
            doctor.assert_not_called()
        metadata = [{"name": "plot.png", "caption": "An explicitly supplied fixture image."}]
        (figures / "info.json").write_text(json.dumps(metadata))
        output, _ = bridge.write_paper(self.project, **self.settings)
        self.assertEqual(json.loads((output / "raw_materials/figures/info.json").read_text()), metadata)

    def test_network_approval_and_policy_are_checked_before_engine_execution(self):
        with patch.object(bridge, "doctor") as doctor:
            with self.assertRaisesRegex(ValueError, "approve-network"):
                bridge.write_paper(self.project, **{**self.settings, "approve_network": False})
            policy = bridge.security_policy()
            policy["network"]["allowedHosts"] = []
            with patch.object(bridge, "security_policy", return_value=policy):
                with self.assertRaisesRegex(ValueError, "not authorized"):
                    bridge.write_paper(self.project, **self.settings)
            doctor.assert_not_called()
        self.assertFalse((self.project / "runs").exists())

    def test_revision_and_dirty_runtime_block_preflight(self):
        with self.assertRaisesRegex(ValueError, "pinned revision"):
            bridge.doctor(str(self.engine), sys.executable, "0" * 40)
        (self.engine / "methods/paper_writer.py").write_text("uncommitted = True")
        with self.assertRaisesRegex(ValueError, "uncommitted changes"):
            bridge.doctor(str(self.engine), sys.executable, self.revision)

    def test_missing_engine_or_interpreter_does_not_trigger_installation(self):
        with self.assertRaisesRegex(ValueError, "Configure"):
            bridge.doctor(None, None, None)
        with self.assertRaisesRegex(ValueError, "interpreter"):
            bridge.doctor(str(self.engine), str(self.engine / "missing-python"), self.revision)

    def test_failed_or_invalid_child_results_remain_failed_with_partial_artifacts(self):
        for mode, error in (("fail", "exited 7"), ("missing_pdf", None), ("malformed", "malformed")):
            with self.subTest(mode=mode), patch.dict(os.environ, {"PAPER_ORCHESTRA_TEST_MODE": mode}):
                settings = {**self.settings, "run_name": mode}
                with self.assertRaises((ValueError, OSError)) as caught:
                    bridge.write_paper(self.project, **settings)
                if error:
                    self.assertIn(error, str(caught.exception))
                output = self.project / "runs" / mode
                report = json.loads((output / "pipeline_run.json").read_text())
                self.assertEqual(report["status"], "failed")
                self.assertTrue((output / "raw_materials/idea.md").is_file())
                self.assertTrue((output / "pipeline.log").is_file())

    def test_cli_returns_distinct_incomplete_draft_status(self):
        with patch.dict(os.environ, {"PAPER_ORCHESTRA_TEST_MODE": "unresolved"}), \
             contextlib.redirect_stdout(io.StringIO()):
            code = bridge.main([
                "write", str(self.project), "--engine-dir", str(self.engine),
                "--python", sys.executable, "--revision", self.revision,
                "--template-dir", str(self.template), "--provider", "copilot",
                "--model", "fusion", "--search", "openalex", "--cutoff", "2026-12",
                "--approve-network", "--run-name", "unresolved",
            ])
        self.assertEqual(code, 2)
        report = json.loads((self.project / "runs/unresolved/pipeline_run.json").read_text())
        self.assertEqual(report["status"], "incomplete_draft")
        self.assertEqual(report["unresolved_citation_count"], 1)

    def test_symlinked_outputs_and_inputs_cannot_escape_the_project(self):
        outside = Path(self.temporary.name) / "outside"
        outside.mkdir()
        (self.project / "runs").symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "inside"):
            bridge.write_paper(self.project, **self.settings)
        (self.project / "runs").unlink()
        (self.project / "raw_materials/extra.md").symlink_to(outside / "private.md")
        with self.assertRaisesRegex(ValueError, "symbolic links"):
            bridge.write_paper(self.project, **self.settings)
        self.assertEqual(list(outside.iterdir()), [])

    @unittest.skipUnless(shutil.which("pdflatex") and shutil.which("bibtex"), "LaTeX unavailable")
    def test_installed_copy_runs_from_outside_the_application_checkout(self):
        installed = Path(self.temporary.name) / "installed" / "paper-orchestra-writing"
        shutil.copytree(SKILL, installed, ignore=shutil.ignore_patterns("__pycache__"))
        env = {
            **os.environ, "PAPER_ORCHESTRA_HOME": str(self.engine),
            "PAPER_ORCHESTRA_PYTHON": sys.executable, "PAPER_ORCHESTRA_REVISION": self.revision,
        }
        result = subprocess.run([
            sys.executable, str(installed / "scripts/run_pipeline.py"), "write", str(self.project),
            "--template-dir", str(self.template), "--provider", "copilot", "--model", "fusion",
            "--search", "openalex", "--cutoff", "2026-12", "--approve-network",
        ], cwd=self.project, env=env, capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("generated", result.stdout)
        self.assertEqual(len(list((self.project / "runs").glob("*/final_paper.pdf"))), 1)


if __name__ == "__main__":
    unittest.main()
