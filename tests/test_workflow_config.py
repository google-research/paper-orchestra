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

import unittest
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, patch
import sys
from types import SimpleNamespace

from utils.workflow_config import resolve_workflow_config, validate_workflow
from utils.llm_adapters import ConfigurationError, InvalidOutputError, UnsupportedCapabilityError
import paper_writing_cli
from methods.agents.outline_agent import OutlineAgent
from autoraters.agent_review import perform_review_agentreview


class WorkflowConfigurationTests(unittest.TestCase):
    def test_explicit_copilot_model_does_not_inherit_legacy_gemini_defaults(self):
        with patch.dict("os.environ", {}, clear=True):
            config = resolve_workflow_config(
                provider_override="copilot", default_model="example-model",
                dotenv_path="/nonexistent/paper-orchestra-test.env",
            )
        self.assertEqual(config.provider, "copilot")
        self.assertEqual(config.model_for("outline"), "example-model")
        self.assertEqual(config.model_for("refinement"), "example-model")

    def test_provider_precedence_and_invalid_explicit_values(self):
        with tempfile.TemporaryDirectory() as directory:
            env_file = Path(directory) / ".env"
            env_file.write_text("LLM_PROVIDER=gemini\n", encoding="utf-8")
            with patch.dict("os.environ", {}, clear=True):
                self.assertEqual(resolve_workflow_config(dotenv_path=env_file).provider, "gemini")
                with patch.dict("os.environ", {"LLM_PROVIDER": "openai"}):
                    self.assertEqual(resolve_workflow_config(dotenv_path=env_file).provider, "openai")
                    self.assertEqual(
                        resolve_workflow_config(provider_override="copilot", dotenv_path=env_file).provider,
                        "copilot",
                    )
                with self.assertRaises(ConfigurationError):
                    resolve_workflow_config(provider_override="", dotenv_path=env_file)
            env_file.write_text("LLM_PROVIDER\n", encoding="utf-8")
            with patch.dict("os.environ", {}, clear=True):
                with self.assertRaises(ConfigurationError):
                    resolve_workflow_config(dotenv_path=env_file)

    def test_model_precedence_and_missing_non_gemini_model(self):
        with patch.dict("os.environ", {}, clear=True):
            config = resolve_workflow_config(
                provider_override="copilot", default_model="run",
                writer_model="writer", reflection_model="reflection",
                agent_models={"outline": "outline"},
                dotenv_path="/nonexistent/paper-orchestra-test.env",
            )
            self.assertEqual(config.model_for("outline"), "outline")
            self.assertEqual(config.model_for("section"), "writer")
            self.assertEqual(config.model_for("review"), "reflection")
            with self.assertRaises(ConfigurationError):
                resolve_workflow_config(
                    provider_override="copilot",
                    dotenv_path="/nonexistent/paper-orchestra-test.env",
                ).model_for("outline")

    def test_invalid_search_and_fusion_settings_fail_before_execution(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(ConfigurationError):
                resolve_workflow_config(
                    provider_override="copilot", default_model="model",
                    search_provider="unknown",
                    dotenv_path="/nonexistent/paper-orchestra-test.env",
                )
            with self.assertRaises(ConfigurationError):
                resolve_workflow_config(
                    provider_override="copilot", default_model="model",
                    fusion_tier="high",
                    dotenv_path="/nonexistent/paper-orchestra-test.env",
                )

    def test_cli_passes_explicit_provider_and_model_to_pipeline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            materials = root / "materials"
            materials.mkdir()
            args = [
                "paper_writing_cli.py", "--raw_materials_dir", str(materials),
                "--latex_template_dir", str(root / "template"),
                "--output_dir", str(root / "output"),
                "--llm_provider", "copilot", "--llm_model", "fusion",
            ]
            with patch.object(sys, "argv", args), \
                 patch.dict("os.environ", {}, clear=True), \
                 patch("utils.workflow_config.dotenv_values", return_value={}), \
                 patch("paper_writing_cli.validate_workflow"), \
                 patch("methods.paper_writer.write_single_paper", return_value=True) as pipeline:
                paper_writing_cli.main()
            config = pipeline.call_args.kwargs["workflow_config"]
            self.assertEqual(config.provider, "copilot")
            self.assertEqual(config.model_for("outline"), "fusion")
            self.assertEqual(config.model_for("refinement"), "fusion")

    def test_outline_uses_selected_provider_without_gemini_call(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("idea", "log", "template", "guidelines"):
                (root / name).write_text(name, encoding="utf-8")
            config = resolve_workflow_config(
                provider_override="copilot", default_model="fusion",
                dotenv_path=root / ".env",
            )
            agent = OutlineAgent(workflow_config=config)
            with patch("utils.workflow_config.generate") as generate, \
                 patch("methods.agents.outline_agent.call_gemini_with_contents") as gemini:
                generate.return_value.output = {"section_plan": []}
                result = agent.run(
                    str(root / "idea"), str(root / "log"),
                    str(root / "template"), str(root / "guidelines"),
                )
            self.assertEqual(result, {"section_plan": []})
            self.assertEqual(generate.call_args.args[0].provider, "copilot")
            gemini.assert_not_called()

    def test_paper_review_uses_selected_provider(self):
        config = resolve_workflow_config(
            provider_override="copilot", default_model="fusion",
            dotenv_path="/nonexistent/paper-orchestra-test.env",
        )
        with patch("utils.workflow_config.generate") as generate, \
             patch("autoraters.agent_review.call_gemini_with_text_prompt") as gemini:
            generate.return_value.output = {"Overall": 7}
            result = perform_review_agentreview(
                "Paper", "fusion", num_review_ensemble=1, workflow_config=config,
            )
        self.assertEqual(result["Overall"], 7)
        self.assertEqual(generate.call_args.args[0].provider, "copilot")
        gemini.assert_not_called()

    def test_paper_review_rejects_missing_overall_score(self):
        config = resolve_workflow_config(
            provider_override="copilot", default_model="fusion",
            dotenv_path="/nonexistent/paper-orchestra-test.env",
        )
        with patch("utils.workflow_config.generate") as generate:
            generate.return_value.output = {}
            with self.assertRaises(InvalidOutputError):
                perform_review_agentreview(
                    "Paper", "fusion", num_review_ensemble=1, workflow_config=config,
                )

    def test_preflight_rejects_a_model_known_not_to_support_required_images(self):
        config = resolve_workflow_config(
            provider_override="copilot", default_model="text-only",
            dotenv_path="/nonexistent/paper-orchestra-test.env",
        )
        client = AsyncMock()
        client.get_auth_status.return_value = SimpleNamespace(is_authenticated=True)
        client.list_models.return_value = [SimpleNamespace(
            id="text-only",
            capabilities=SimpleNamespace(supports=SimpleNamespace(vision=False)),
        )]
        with patch("copilot.CopilotClient", return_value=client):
            with self.assertRaises(UnsupportedCapabilityError):
                validate_workflow(config)
        client.stop.assert_awaited_once()

    def test_cli_preflights_section_vision_before_touching_outputs(self):
        config_models = [
            SimpleNamespace(id="vision", capabilities=SimpleNamespace(
                supports=SimpleNamespace(vision=True))),
            SimpleNamespace(id="text-only", capabilities=SimpleNamespace(
                supports=SimpleNamespace(vision=False))),
        ]
        client = AsyncMock()
        client.get_auth_status.return_value = SimpleNamespace(is_authenticated=True)
        client.list_models.return_value = config_models
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "materials" / "figures").mkdir(parents=True)
            (root / "materials" / "figures" / "figure.png").write_bytes(b"image")
            output = root / "output" / "raw_materials"
            output.mkdir(parents=True)
            (output / "sentinel").write_text("preserve")
            args = [
                "paper_writing_cli.py", "--raw_materials_dir", str(root / "materials"),
                "--latex_template_dir", str(root / "template"), "--output_dir", str(output.parent),
                "--llm_provider", "copilot", "--llm_model", "vision",
                "--llm_agent_model", "section=text-only",
            ]
            with patch.object(sys, "argv", args), patch.dict("os.environ", {}, clear=True), \
                 patch("utils.workflow_config.dotenv_values", return_value={}), \
                 patch("copilot.CopilotClient", return_value=client):
                with self.assertRaises(UnsupportedCapabilityError):
                    paper_writing_cli.main()
            self.assertTrue((output / "sentinel").exists())

    def test_preflight_allows_text_only_section_when_no_figures_are_required(self):
        config = resolve_workflow_config(
            provider_override="copilot", default_model="vision",
            agent_models={"section": "text-only"}, dotenv_path="/nonexistent/test.env",
        )
        client = AsyncMock()
        client.get_auth_status.return_value = SimpleNamespace(is_authenticated=True)
        client.list_models.return_value = [SimpleNamespace(
            id="vision", capabilities=SimpleNamespace(supports=SimpleNamespace(vision=True)),
        )]
        with patch("copilot.CopilotClient", return_value=client):
            validate_workflow(config)


if __name__ == "__main__":
    unittest.main()
