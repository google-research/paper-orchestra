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

import base64
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

with contextlib.redirect_stdout(io.StringIO()):
    from methods.agents import plotting_agent
    from utils import paper_banana_utils
from utils.llm_adapters import (
    ConfigurationError, LLMRequest, MediaInput, ProviderError, TextInput,
    ProviderTimeoutError, UnsupportedCapabilityError, generate_image,
)
from utils.workflow_config import resolve_workflow_config


class OptionalPlottingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.gemini = resolve_workflow_config(
            provider_override="gemini", dotenv_path=self.root / ".env"
        )
        self.copilot = resolve_workflow_config(
            provider_override="copilot", default_model="fusion",
            dotenv_path=self.root / ".env",
        )

    def test_caption_sends_ordered_text_and_image_via_adapter(self):
        buffer = io.BytesIO()
        Image.new("RGB", (2, 2), "red").save(buffer, format="PNG")
        image_bytes = buffer.getvalue()
        image = base64.b64encode(image_bytes).decode()
        with patch.object(paper_banana_utils, "generate",
                          return_value=SimpleNamespace(output="Caption: A plot")) as call:
            result = paper_banana_utils.generate_figure_caption(
                "plot", "data", "intent", "details", image,
                "gemini-plot", self.gemini,
            )
        self.assertEqual(result, "A plot")
        request = call.call_args.args[0]
        self.assertEqual((request.provider, request.model), ("gemini", "gemini-plot"))
        self.assertIsInstance(request.inputs[0], TextInput)
        self.assertEqual(request.inputs[1], MediaInput(image_bytes, "image/png"))
        self.assertEqual(request.generation_options, {"temperature": 0.5})

    def test_legacy_plotting_uses_existing_gemini_call(self):
        with patch.object(paper_banana_utils, "call_gemini_with_contents",
                          return_value={"parsed_response": "style"}) as call:
            self.assertEqual(paper_banana_utils.style_figure_content(
                "plot", "data", "intent", "details", model_name="old-model"
            ), "style")
        self.assertEqual(call.call_args.kwargs["model_name"], "old-model")

    def test_plotting_rejects_unsupported_provider_before_processing(self):
        with self.assertRaises(ConfigurationError):
            plotting_agent.PlottingAgent(workflow_config=self.copilot)
        with self.assertRaises(ConfigurationError), patch.object(
            paper_banana_utils, "generate_image_with_gemini"
        ) as image:
            paper_banana_utils.generate_figure_visuals(
                "diagram", "details", workflow_config=self.copilot
            )
        image.assert_not_called()
        with self.assertRaises(ConfigurationError):
            paper_banana_utils.retrieve_few_shot_examples(
                "plot", "data", "intent", workflow_config=self.copilot
            )

    def test_configured_plotting_surfaces_worker_errors(self):
        with patch.object(paper_banana_utils, "generate",
                          return_value=SimpleNamespace(output="code")), patch.object(
            paper_banana_utils, "execute_plot_code_worker", return_value=None
        ):
            self.assertIsNone(paper_banana_utils.generate_figure_visuals(
                "plot", "details", workflow_config=self.gemini
            ))
        outline = self.root / "outline.json"
        outline.write_text(json.dumps({"plotting_plan": [{"figure_id": "one"}]}))
        agent = plotting_agent.PlottingAgent(workflow_config=self.gemini)
        with patch.object(plotting_agent, "process_single_figure", side_effect=ProviderError("failed")):
            with self.assertRaises(ProviderError):
                agent.run(str(outline), str(self.root))

    def test_failed_plot_code_is_repaired_by_critic_or_fails_after_rounds(self):
        plan = {"figure_id": "one", "plot_type": "plot"}
        common = (
            patch.object(plotting_agent, "retrieve_few_shot_examples", return_value=[]),
            patch.object(plotting_agent, "predict_figure_content", return_value="description"),
            patch.object(plotting_agent, "style_figure_content", return_value="styled"),
            patch.object(plotting_agent, "generate_figure_caption", return_value="caption"),
        )
        with common[0], common[1], common[2], common[3] as caption, \
             patch.object(plotting_agent, "generate_figure_visuals", side_effect=[None, "image"]), \
             patch.object(plotting_agent, "critique_and_revise_figure", return_value=("fixed", "repair")) as critic:
            result = plotting_agent.process_single_figure(
                plan, str(self.root), max_critic_rounds=1, workflow_config=self.gemini
            )
        self.assertIsNone(critic.call_args.kwargs["base64_image"])
        self.assertEqual(result["base64_img"], "image")
        caption.assert_called_once()

        with common[0], common[1], common[2], common[3] as caption, \
             patch.object(plotting_agent, "generate_figure_visuals", return_value=None), \
             patch.object(plotting_agent, "critique_and_revise_figure", return_value=("fixed", "repair")) as critic:
            with self.assertRaisesRegex(ProviderError, "did not produce an image"):
                plotting_agent.process_single_figure(
                    plan, str(self.root), max_critic_rounds=2, workflow_config=self.gemini
                )
        self.assertEqual(critic.call_count, 2)
        caption.assert_not_called()

    def test_missing_image_reaches_critic_with_repair_notice(self):
        with patch.object(paper_banana_utils, "_plot_request", return_value=json.dumps({
            "revised_description": "fixed", "critic_suggestions": "repair"
        })) as call:
            self.assertEqual(paper_banana_utils.critique_and_revise_figure(
                "plot", "data", "intent", "broken", None, 0,
                workflow_config=self.gemini,
            ), ("fixed", "repair"))
        self.assertTrue(any("could not be generated" in (part.text or "") for part in call.call_args.args[0]))

    def test_critic_only_replaces_description_with_a_successful_image(self):
        plan = {"figure_id": "one", "plot_type": "plot"}
        for config in (None, self.gemini):
            for replacement in (None, "image-B"):
                with self.subTest(configured=bool(config), replacement=replacement), \
                     patch.object(plotting_agent, "retrieve_few_shot_examples", return_value=[]), \
                     patch.object(plotting_agent, "predict_figure_content", return_value="original"), \
                     patch.object(plotting_agent, "style_figure_content", return_value="styled"), \
                     patch.object(plotting_agent, "generate_figure_caption", return_value="caption") as caption, \
                     patch.object(plotting_agent, "generate_figure_visuals", side_effect=["image-A", replacement]), \
                     patch.object(plotting_agent, "critique_and_revise_figure", return_value=("revised", "change")), \
                     contextlib.redirect_stdout(io.StringIO()):
                    result = plotting_agent.process_single_figure(
                        plan, str(self.root), max_critic_rounds=1, workflow_config=config,
                    )
                expected_image = replacement or "image-A"
                expected_description = "revised" if replacement else "styled"
                self.assertEqual(result["base64_img"], expected_image)
                self.assertEqual(result["description"], expected_description)
                self.assertEqual(caption.call_args.kwargs["base64_image"], expected_image)
                self.assertEqual(caption.call_args.kwargs["figure_desc"], expected_description)

    def test_image_generation_adapter_gates_and_uses_gemini(self):
        request = LLMRequest(provider="copilot", model="fusion", inputs=(TextInput("draw"),))
        with self.assertRaises(UnsupportedCapabilityError):
            generate_image(request)
        request = LLMRequest(
            provider="gemini", model="image-model", inputs=(TextInput("draw"),),
            system_instruction="style", timeout=12, max_attempts=2,
        )
        with patch("utils.gemini_utils.generate_image_with_gemini",
                   return_value=base64.b64encode(b"image").decode()) as call:
            self.assertEqual(generate_image(request, aspect_ratio="1:1"), b"image")
        self.assertTrue(call.call_args.kwargs["safe_errors"])
        options = call.call_args.kwargs["generation_configs"]["http_options"]
        self.assertEqual(options.timeout, 12000)
        self.assertEqual(options.retry_options.attempts, 1)
        self.assertEqual(call.call_args.kwargs["aspect_ratio"], "1:1")
        with patch("utils.gemini_utils.generate_image_with_gemini",
                   side_effect=TimeoutError("secret input")) as call, patch("utils.llm_adapters.time.sleep"):
            with self.assertRaises(ProviderTimeoutError) as error:
                generate_image(request)
        self.assertEqual(call.call_count, 2)
        self.assertNotIn("secret input", str(error.exception))

    def test_image_adapter_builds_gemini_sdk_request(self):
        response = SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[
            SimpleNamespace(inline_data=SimpleNamespace(data=b"generated-image"))
        ]))])
        client = SimpleNamespace(models=SimpleNamespace(
            generate_content=unittest.mock.Mock(return_value=response)
        ))
        request = LLMRequest(
            provider="gemini", model="image-model", inputs=(TextInput("draw"),),
            system_instruction="style", max_attempts=1,
        )
        with patch("utils.gemini_utils.get_genai_client", return_value=client):
            self.assertEqual(generate_image(request, aspect_ratio="1:1"), b"generated-image")
        kwargs = client.models.generate_content.call_args.kwargs
        self.assertEqual(kwargs["model"], "image-model")
        self.assertEqual(kwargs["contents"][0].text, "draw")
        self.assertEqual(kwargs["config"].image_config.aspect_ratio, "1:1")
        self.assertEqual(kwargs["config"].response_modalities, ["IMAGE"])

    def test_configured_plotting_saves_image_with_its_actual_extension(self):
        buffer = io.BytesIO()
        Image.new("RGB", (2, 2), "red").save(buffer, format="PNG")
        outline = self.root / "outline.json"
        outline.write_text(json.dumps({"plotting_plan": [{"figure_id": "one"}]}))
        agent = plotting_agent.PlottingAgent(workflow_config=self.gemini)
        with patch.object(plotting_agent, "process_single_figure", return_value={
            "figure_id": "one", "base64_img": base64.b64encode(buffer.getvalue()).decode()
        }):
            results = agent.run(str(outline), str(self.root), str(self.root / "results.json"))
        self.assertEqual(results[0]["image_path"], "figures/one.png")
        self.assertEqual((self.root / results[0]["image_path"]).read_bytes(), buffer.getvalue())

    def test_plot_retrieval_rejects_unknown_example_ids(self):
        examples = self.root / "data/PaperBananaBench/plot"
        examples.mkdir(parents=True)
        (examples / "ref.json").write_text(json.dumps([{"id": "ref_1"}]))
        with patch.object(paper_banana_utils, "PB_DIR", str(self.root)), patch.object(
            paper_banana_utils, "generate",
            return_value=SimpleNamespace(output='{"top10_plots": ["unknown"]}'),
        ):
            with self.assertRaises(ProviderError):
                paper_banana_utils.retrieve_few_shot_examples(
                    "plot", "data", "intent", workflow_config=self.gemini
                )

    def test_configured_plot_code_produces_a_real_image(self):
        with patch.object(paper_banana_utils, "generate", return_value=SimpleNamespace(
            output="import matplotlib.pyplot as plt\nplt.plot([1, 2])"
        )):
            image = paper_banana_utils.generate_figure_visuals(
                "plot", "details", workflow_config=self.gemini
            )
        self.assertEqual(paper_banana_utils.image_media_type(base64.b64decode(image)), "image/jpeg")


if __name__ == "__main__":
    unittest.main()
