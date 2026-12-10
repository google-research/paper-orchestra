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

"""Offline process-boundary tests for the independently installed assessment skill."""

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
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests.test_document_ingestion import make_pdf


SKILL = Path(__file__).resolve().parents[1] / "skills/paper-orchestra-assessment"
spec = importlib.util.spec_from_file_location("run_assessment", SKILL / "scripts/run_assessment.py")
if spec is None or spec.loader is None:
    raise ImportError("Cannot load the assessment skill bridge.")
bridge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bridge)

FAKE_CLI = '''
import hashlib
import json
import os
from pathlib import Path
import sys

if "--help" in sys.argv:
    print("--paper_pdf --output_dir --ocr --publication_date --research_context "
          "--journal_guidelines --llm_provider --llm_model --literature_search "
          "--research_cutoff --literature_cache_dir")
    sys.exit(0)
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
root = Path(args["--output_dir"])
root.mkdir(parents=True, exist_ok=False)
source = Path(args["--paper_pdf"])
mode = os.environ.get("PAPER_ORCHESTRA_ASSESSMENT_TEST_MODE", "complete")
partial = mode in ("partial", "partial_coverage")
stages = dict.fromkeys(("ingestion", "assessment", "literature", "roadmap", "report"), "complete")
if partial:
    stages["ingestion" if mode == "partial_coverage" else "literature"] = "partial"
payloads = {
    "source_pages.json": {"sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "pages": []},
    "assessment.json": {"findings": []},
    "literature.json": {"papers": []},
    "unresolved_citations.json": {"unresolved_citations": [{"id": "C1"}] if mode in ("partial", "silent_citations") else []},
    "extension_roadmap.json": {"items": []},
    "run_status.json": {"status": "partial" if partial else "complete", "stages": stages},
}
if mode == "wrong_hash":
    payloads["source_pages.json"]["sha256"] = "wrong"
if mode == "malformed":
    payloads["literature.json"] = []
if mode == "fail":
    payloads = {"source_pages.json": payloads["source_pages.json"],
                "run_status.json": {"status": "failed", "stages": {"ingestion": "failed"}}}
for filename, payload in payloads.items():
    if mode != "missing" or filename != "literature.json":
        (root / filename).write_text(json.dumps(payload))
(root / "assessment_report.md").write_text("# Offline fixture only\\nNot a scientific review.\\n")
(root / "received.json").write_text(json.dumps({
    "args": args, "cwd": os.getcwd(),
    "research_context": Path(args["--research_context"]).read_text() if "--research_context" in args else None,
    "journal_guidelines": Path(args["--journal_guidelines"]).read_text() if "--journal_guidelines" in args else None,
}))
if mode == "fail":
    print("Simulated provider failure")
    sys.exit(7)
sys.exit(2 if partial or mode == "mismatch" else 0)
'''


class CopilotAssessmentSkillTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.engine = root / "engine"
        self.engine.mkdir()
        for folder in ("methods", "utils"):
            (self.engine / folder).mkdir()
        for filename in ("methods/paper_assessor.py", "utils/document_ingestion.py", "utils/workflow_config.py", "requirements.txt"):
            (self.engine / filename).write_text("")
        (self.engine / "paper_assessment_cli.py").write_text(FAKE_CLI)
        self.git("init", "--quiet")
        self.git("add", "methods", "utils", "requirements.txt", "paper_assessment_cli.py")
        self.git(
            "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
            "commit", "--quiet", "-m",
            "Offline assessment fixture\n\nCo-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>",
        )
        self.revision = self.git("rev-parse", "HEAD").strip()
        self.project = root / "research project"
        self.source = root / "original paper.pdf"
        make_pdf(self.source)
        self.context = root / "goals.md"
        self.context.write_text("Investigate measurement uncertainty.")
        self.guidelines = root / "guidance.md"
        self.guidelines.write_text("User-supplied policy; confirm with the journal.")
        self.settings = {
            "paper_pdf": self.source, "engine_dir": str(self.engine),
            "python": sys.executable, "revision": self.revision, "provider": "copilot",
            "model": "fusion", "search": "openalex", "cutoff": "2026-12",
            "approve_network": True, "run_name": "run-001",
        }
        self.enterContext(patch.dict(os.environ, {"PAPER_ORCHESTRA_ASSESSMENT_TEST_MODE": "complete"}))

    def git(self, *args):
        return subprocess.check_output(["git", "-C", str(self.engine), *args], text=True)

    def test_assessment_preflight_needs_no_writing_engine_template_or_tex(self):
        with patch.object(shutil, "which", side_effect=AssertionError("No tool discovery expected")):
            first = bridge.doctor(str(self.engine), sys.executable, self.revision)
            self.assertEqual(bridge.doctor(str(self.engine), sys.executable, self.revision), first)
        self.assertFalse((self.engine / "paper_writing_cli.py").exists())
        self.assertFalse(self.git("status", "--porcelain").strip())

    def test_installed_copy_stages_only_named_inputs_and_preserves_originals(self):
        installed = Path(self.temporary.name) / "installed/paper-orchestra-assessment"
        shutil.copytree(SKILL, installed, ignore=shutil.ignore_patterns("__pycache__"))
        originals = {path: path.read_bytes() for path in (self.source, self.context, self.guidelines)}
        result = subprocess.run([
            sys.executable, str(installed / "scripts/run_assessment.py"), "assess", str(self.project),
            "--paper-pdf", str(self.source), "--engine-dir", str(self.engine),
            "--python", sys.executable, "--revision", self.revision, "--provider", "copilot",
            "--model", "fusion", "--search", "openalex", "--cutoff", "2026-12",
            "--publication-date", "2024-06-15", "--research-context", str(self.context),
            "--journal-guidelines", str(self.guidelines), "--approve-network", "--run-name", "installed",
        ], cwd=self.engine.parent, capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stderr)
        output = self.project / "runs/installed"
        report = json.loads((output / "assessment_run.json").read_text())
        receipt = json.loads((output / "assessment/received.json").read_text())
        self.assertEqual(report["status"], "complete")
        self.assertFalse(report["submission_ready"])
        self.assertEqual(receipt["research_context"], self.context.read_text())
        self.assertEqual(receipt["journal_guidelines"], self.guidelines.read_text())
        self.assertEqual(receipt["args"]["--publication_date"], "2024-06-15")
        self.assertEqual(receipt["args"]["--ocr"], "off")
        self.assertEqual(receipt["args"]["--literature_cache_dir"], str(output / "literature_cache"))
        self.assertEqual(receipt["cwd"], str(self.project))
        for path, content in originals.items():
            self.assertEqual(path.read_bytes(), content)
        for item in report["inputs"].values():
            self.assertEqual(hashlib.sha256(Path(item["source"]).read_bytes()).hexdigest(), item["sha256"])
        self.assertTrue(all((output / "assessment" / name).is_file() for name in bridge.ARTIFACTS))

    def test_partial_evidence_or_ocr_coverage_returns_two_without_claiming_completeness(self):
        for mode in ("partial", "partial_coverage"):
            with self.subTest(mode=mode), patch.dict(os.environ, {"PAPER_ORCHESTRA_ASSESSMENT_TEST_MODE": mode}), \
                 contextlib.redirect_stdout(io.StringIO()):
                code = bridge.main([
                    "assess", str(self.project), "--paper-pdf", str(self.source),
                    "--engine-dir", str(self.engine), "--python", sys.executable,
                    "--revision", self.revision, "--provider", "copilot", "--model", "fusion",
                    "--search", "openalex", "--cutoff", "2026-12", "--approve-network",
                    "--ocr", "auto", "--run-name", mode,
                ])
                self.assertEqual(code, 2)
                report = json.loads((self.project / "runs" / mode / "assessment_run.json").read_text())
                self.assertEqual(report["status"], "partial")
                self.assertFalse(report["submission_ready"])
                self.assertEqual(report["ocr"], "auto")

    def test_real_assessment_cli_artifacts_satisfy_bridge_contract_offline(self):
        import paper_assessment_cli
        from tests.test_extension_planning import paper_record, roadmap_output
        from tests.test_paper_assessment import assessment_output, workflow_config

        def invoke(command, **kwargs):
            with contextlib.redirect_stdout(kwargs["stdout"]), contextlib.redirect_stderr(kwargs["stdout"]):
                code = paper_assessment_cli.main(command[2:])
            return subprocess.CompletedProcess(command, code)

        engine = {
            "engine_dir": str(SKILL.parents[1]), "python": sys.executable,
            "revision": self.revision,
        }
        with patch.object(bridge, "doctor", return_value=engine), \
             patch.object(bridge.subprocess, "run", side_effect=invoke), \
             patch("paper_assessment_cli.resolve_workflow_config", return_value=workflow_config()), \
             patch("methods.agents.paper_assessment_agent.generate_for_agent", return_value=SimpleNamespace(
                 output=assessment_output(quote="We compare two methods using repeated measurements."),
             )), \
             patch("methods.agents.extension_planning_agent.generate_for_agent", side_effect=[
                 SimpleNamespace(output={"queries": ["measurement stability"]}),
                 SimpleNamespace(output=roadmap_output()),
             ]), \
             patch("methods.agents.extension_planning_agent.search_openalex_papers", return_value=[paper_record()]):
            output, report = bridge.assess(self.project, **self.settings)
        self.assertEqual(report["status"], "complete")
        rendered = (output / "assessment/assessment_report.md").read_text()
        self.assertIn("Page 1", rendered)
        self.assertIn("Proposed extension roadmap", rendered)

    def test_failed_or_invalid_results_remain_failed_with_partial_artifacts(self):
        for mode in ("fail", "missing", "malformed", "wrong_hash", "mismatch", "silent_citations"):
            with self.subTest(mode=mode), patch.dict(os.environ, {"PAPER_ORCHESTRA_ASSESSMENT_TEST_MODE": mode}):
                with self.assertRaises((ValueError, OSError)):
                    bridge.assess(self.project, **{**self.settings, "run_name": mode})
                output = self.project / "runs" / mode
                report = json.loads((output / "assessment_run.json").read_text())
                self.assertEqual(report["status"], "failed")
                self.assertTrue((output / "assessment/source_pages.json").is_file())
                self.assertTrue((output / "assessment.log").is_file())

    def test_existing_run_is_refused_without_overwriting_report_or_source(self):
        output, _ = bridge.assess(self.project, **self.settings)
        originals = {path: path.read_bytes() for path in (
            self.source, output / "assessment_run.json", output / "assessment/assessment_report.md",
        )}
        with self.assertRaisesRegex(ValueError, "already exists"):
            bridge.assess(self.project, **self.settings)
        for path, content in originals.items():
            self.assertEqual(path.read_bytes(), content)

    def test_service_approval_is_checked_before_trusted_engine_execution(self):
        with patch.object(bridge, "doctor") as doctor:
            with self.assertRaisesRegex(ValueError, "approve-network"):
                bridge.assess(self.project, **{**self.settings, "approve_network": False})
            policy = bridge.security_policy()
            policy["network"]["allowedHosts"] = []
            with patch.object(bridge, "security_policy", return_value=policy):
                with self.assertRaisesRegex(ValueError, "not authorized"):
                    bridge.assess(self.project, **self.settings)
            doctor.assert_not_called()
        self.assertFalse(self.project.exists())

    def test_invalid_inputs_are_rejected_before_engine_execution(self):
        oversized = Path(self.temporary.name) / "oversized.md"
        oversized.write_text("x" * 32001)
        invalid_pdf = Path(self.temporary.name) / "not.pdf"
        invalid_pdf.write_bytes(b"Not a PDF")
        for override in (
            {"research_context": oversized}, {"paper_pdf": invalid_pdf},
            {"publication_date": "2024-02-30"}, {"cutoff": "2026-13"},
            {"ocr": "remote"}, {"run_name": "../escape"},
        ):
            with self.subTest(override=override), patch.object(bridge, "doctor") as doctor:
                with self.assertRaises(ValueError):
                    bridge.assess(self.project, **{**self.settings, **override})
                doctor.assert_not_called()

    def test_symlinked_source_project_and_run_paths_are_refused(self):
        linked = Path(self.temporary.name) / "linked.pdf"
        linked.symlink_to(self.source)
        with self.assertRaisesRegex(ValueError, "non-symlink"):
            bridge.assess(self.project, **{**self.settings, "paper_pdf": linked})
        self.project.mkdir()
        linked_project = Path(self.temporary.name) / "linked-project"
        linked_project.symlink_to(self.project, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            bridge.assess(linked_project, **self.settings)
        (self.project / "runs").symlink_to(self.engine, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "inside"):
            bridge.assess(self.project, **self.settings)
        self.assertFalse((self.engine / "run-001").exists())

    def test_missing_setup_wrong_revision_and_dirty_runtime_block_preflight(self):
        with self.assertRaisesRegex(ValueError, "Configure"):
            bridge.doctor(None, None, None)
        with self.assertRaisesRegex(ValueError, "interpreter"):
            bridge.doctor(str(self.engine), str(self.engine / "missing-python"), self.revision)
        with self.assertRaisesRegex(ValueError, "pinned revision"):
            bridge.doctor(str(self.engine), sys.executable, "0" * 40)
        (self.engine / "methods/paper_assessor.py").write_text("dirty = True")
        with self.assertRaisesRegex(ValueError, "uncommitted"):
            bridge.doctor(str(self.engine), sys.executable, self.revision)


if __name__ == "__main__":
    unittest.main()
