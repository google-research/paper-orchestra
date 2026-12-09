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

import asyncio
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx
import openai
from google.genai import errors, types

from utils import llm_adapters as llm


def request(provider="gemini", **kwargs):
    return llm.LLMRequest(
        provider=provider, model=kwargs.pop("model", "test-model"),
        inputs=kwargs.pop("inputs", (llm.TextInput("request"),)), **kwargs,
    )


class ProviderAdapterTests(unittest.TestCase):
    def test_explicit_gemini_request_preserves_order_media_and_options(self):
        response = SimpleNamespace(
            text='```json\n{"ok": true,}\n```', model_version="actual",
            usage_metadata=SimpleNamespace(candidates_token_count=12),
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )
        client = Mock()
        client.models.generate_content.return_value = response
        req = request(
            "gemini", model="gpt-looking-name",
            inputs=(llm.TextInput("before"), llm.MediaInput(b"pdf", "application/pdf"),
                    llm.TextInput("after")),
            system_instruction="system", output_mode="json", timeout=10,
        )
        with patch.object(llm, "get_genai_client", return_value=client), \
             patch.object(llm, "get_openai_client") as openai:
            result = llm.generate(req)
        openai.assert_not_called()
        call = client.models.generate_content.call_args.kwargs
        self.assertEqual(call["model"], "gpt-looking-name")
        self.assertEqual(call["contents"][0].text, "before")
        self.assertEqual(call["contents"][1].inline_data.data, b"pdf")
        self.assertEqual(call["contents"][2].text, "after")
        self.assertEqual(call["config"].system_instruction, "system")
        self.assertEqual(call["config"].http_options.timeout, 10000)
        self.assertEqual(call["config"].http_options.retry_options.attempts, 1)
        self.assertEqual((result.output, result.actual_model, result.output_tokens),
                         ({"ok": True}, "actual", 12))

    def test_openai_request_preserves_images_and_system_instruction(self):
        client = Mock()
        client.with_options.return_value = client
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="answer"),
                                     finish_reason="stop")],
            model="served-model", usage=SimpleNamespace(completion_tokens=4),
        )
        req = request(
            "openai", model="other-model",
            inputs=(llm.TextInput("before"), llm.MediaInput(b"image", "image/png"),
                    llm.TextInput("after")),
            system_instruction="system",
        )
        with patch.object(llm, "get_openai_client", return_value=client):
            result = llm.generate(req)
        args = client.chat.completions.create.call_args.kwargs
        self.assertEqual(args["model"], "other-model")
        self.assertEqual(args["messages"][0], {"role": "system", "content": "system"})
        self.assertEqual(args["messages"][1]["content"], [
            {"type": "text", "text": "before"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,aW1hZ2U="}},
            {"type": "text", "text": "after"},
        ])
        client.with_options.assert_called_once_with(max_retries=0)
        self.assertEqual((result.output, result.actual_model, result.output_tokens),
                         ("answer", "served-model", 4))

    def test_unsupported_media_and_tool_options_do_not_call_provider(self):
        with patch.object(llm, "get_openai_client") as client:
            with self.assertRaises(llm.UnsupportedCapabilityError):
                llm.generate(request("openai", inputs=(llm.MediaInput(b"pdf", "application/pdf"),)))
            client.assert_not_called()
        with patch.object(llm, "get_genai_client") as client:
            with self.assertRaises(llm.ConfigurationError):
                llm.generate(request(generation_options={"tools": []}))
            client.assert_not_called()

    def test_gemini_retries_bounded_transient_errors_and_propagates_exhaustion(self):
        client = Mock()
        client.models.generate_content.side_effect = errors.ServerError(503, {})
        with patch.object(llm, "get_genai_client", return_value=client), \
             patch.object(llm.time, "sleep") as sleep:
            with self.assertRaisesRegex(llm.ProviderError, "503"):
                llm.generate(request(max_attempts=2))
        self.assertEqual(client.models.generate_content.call_count, 2)
        sleep.assert_called_once()

    def test_invalid_output_and_configuration_are_explicit(self):
        with self.assertRaises(llm.InvalidOutputError):
            llm._parse('{"incomplete":', "json")
        with self.assertRaises(llm.InvalidOutputError):
            llm._parse('```json\n{}\n```', "json_latex")
        self.assertEqual(llm._parse('```json\n{"x":1}\n```\n```latex\nX\n```',
                                    "json_latex"), {"json": {"x": 1}, "latex": "X"})
        with self.assertRaises(llm.ConfigurationError):
            llm.generate(request("copilot", model="fixed", fusion_tier="high"))
        with self.assertRaises(llm.ConfigurationError):
            llm.generate(request(timeout=float("nan")))

    def test_incomplete_provider_responses_are_rejected(self):
        gemini = Mock()
        with patch.object(llm, "get_genai_client", return_value=gemini):
            for reason in (types.FinishReason.MAX_TOKENS, types.FinishReason.SAFETY, None):
                with self.subTest(provider="gemini", reason=reason):
                    gemini.models.generate_content.return_value = types.GenerateContentResponse(
                        candidates=[types.Candidate(
                            content=types.Content(parts=[types.Part(text="partial")], role="model"),
                            finish_reason=reason,
                        )],
                    )
                    with self.assertRaises(llm.InvalidOutputError):
                        llm.generate(request())

        client = Mock()
        client.with_options.return_value = client
        with patch.object(llm, "get_openai_client", return_value=client):
            for reason in ("length", "content_filter", "tool_calls"):
                with self.subTest(provider="openai", reason=reason):
                    client.chat.completions.create.return_value = SimpleNamespace(
                        choices=[SimpleNamespace(
                            message=SimpleNamespace(content="partial"), finish_reason=reason
                        )], model="test", usage=None,
                    )
                    with self.assertRaises(llm.InvalidOutputError):
                        llm.generate(request("openai"))

    def test_empty_latex_and_nonfinite_json_are_rejected(self):
        with self.assertRaises(llm.InvalidOutputError):
            llm._parse("```latex\n   \n```", "latex")
        for value in ("NaN", "Infinity", "-Infinity", "1e999"):
            for mode, response in (
                ("json", value),
                ("json", f'```json\n{{"value": {value},}}\n```'),
                ("json_latex", f'```json\n{{"value": {value}}}\n```\n```latex\nX\n```'),
            ):
                with self.subTest(value=value, mode=mode, response=response):
                    with self.assertRaises(llm.InvalidOutputError):
                        llm._parse(response, mode)
        self.assertEqual(llm._parse('{"value": "NaN"}', "json"), {"value": "NaN"})

    def test_openai_connection_retry_exhaustion_and_no_provider_switch(self):
        client = Mock()
        client.with_options.return_value = client
        client.chat.completions.create.side_effect = openai.APIConnectionError(
            request=httpx.Request("POST", "https://example.invalid")
        )
        with patch.object(llm, "get_openai_client", return_value=client), \
             patch.object(llm, "get_genai_client") as gemini, \
             patch.object(llm.time, "sleep"):
            with self.assertRaises(llm.ProviderError):
                llm.generate(request("openai", max_attempts=2))
        self.assertEqual(client.chat.completions.create.call_count, 2)
        gemini.assert_not_called()

    def test_gemini_missing_authentication_is_not_retried(self):
        with patch.object(llm, "get_genai_client", side_effect=ValueError("private")) as client:
            with self.assertRaises(llm.AuthenticationError) as caught:
                llm.generate(request(max_attempts=3))
        client.assert_called_once()
        self.assertNotIn("private", str(caught.exception))


class CopilotAdapterTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = AsyncMock()
        self.client.__aenter__.return_value = self.client
        self.client.get_auth_status.return_value = SimpleNamespace(is_authenticated=True)
        self.client.list_models.return_value = []
        self.session = AsyncMock()
        self.session.on = Mock(return_value=Mock())
        self.session.__aenter__.return_value = self.session
        self.client.create_session.return_value = self.session
        self.session.send_and_wait.return_value = SimpleNamespace(
            data=SimpleNamespace(content='{"ok":true}', model="actual",
                                 output_tokens=5, fusion=SimpleNamespace(source_model="source"))
        )
        self.client_patch = patch("copilot.CopilotClient", return_value=self.client)
        self.client_factory = self.client_patch.start()
        self.addCleanup(self.client_patch.stop)

    async def test_fusion_request_configures_locked_down_session_and_cleans_up(self):
        req = request("copilot", model="fusion", fusion_tier="high",
                      inputs=(llm.TextInput("one"), llm.TextInput(" two")),
                      system_instruction="system", output_mode="json")
        result = await llm.generate_async(req)
        self.client_factory.assert_called_once_with(
            mode="coding-agent", observability={"log_level": "none"}
        )
        options = self.client.create_session.call_args.kwargs
        self.assertEqual(options["github"]["capi"]["fusion_tier"], "high")
        self.assertEqual(options["tools"]["available_tools"], [])
        self.assertFalse(options["enable_config_discovery"])
        self.assertFalse(options["skills"]["enabled"])
        self.assertFalse(options["state"]["memory"]["enabled"])
        self.assertFalse(options["hooks"]["enable_repository_hooks"])
        self.assertEqual(options["system_message"], {"mode": "replace", "content": "system"})
        decision = await options["permissions"]["on_request"](None, None)
        self.assertEqual(decision.kind, "denied-no-approval-rule-and-could-not-request-from-user")
        self.session.send_and_wait.assert_awaited_once_with("one two", timeout=60.0)
        self.assertEqual((result.output, result.actual_model, result.fusion_source_model),
                         ({"ok": True}, "actual", "source"))
        self.session.__aexit__.assert_awaited_once()
        self.client.stop.assert_awaited_once()

    async def test_fixed_model_and_auth_failure(self):
        await llm.generate_async(request("copilot", model="fixed"))
        self.assertNotIn("capi", self.client.create_session.call_args.kwargs["github"])
        self.client.get_auth_status.return_value = SimpleNamespace(is_authenticated=False)
        with self.assertRaises(llm.AuthenticationError):
            await llm.generate_async(request("copilot"))
        self.assertEqual(self.client.stop.await_count, 2)
        self.assertEqual(self.client.create_session.await_count, 1)

    async def test_session_options_are_accepted_by_installed_sdk(self):
        from copilot.client import CopilotClient, _capi_session_options_to_wire

        await llm.generate_async(request("copilot", model="fusion", fusion_tier="max"))
        options = self.client.create_session.call_args.kwargs
        real_client = CopilotClient(mode="coding-agent")
        with patch.object(real_client, "_started_client", new=AsyncMock(
            side_effect=RuntimeError("offline validation complete")
        )):
            with self.assertRaisesRegex(RuntimeError, "offline validation complete"):
                await real_client.create_session(**options)
        self.assertEqual(_capi_session_options_to_wire(options["github"]["capi"]),
                         {"fusionTier": "max"})

    async def test_error_and_timeout_cleanup(self):
        self.session.send_and_wait.side_effect = RuntimeError("private prompt")
        with self.assertRaises(llm.ProviderError) as caught:
            await llm.generate_async(request("copilot"))
        self.assertNotIn("private prompt", str(caught.exception))
        self.session.__aexit__.assert_awaited_once()
        self.client.stop.assert_awaited_once()

        async def wait(*args, **kwargs):
            await asyncio.sleep(10)

        self.session.send_and_wait.side_effect = wait
        with self.assertRaises(llm.ProviderTimeoutError):
            await llm.generate_async(request("copilot", timeout=0.01))
        self.assertEqual(self.session.__aexit__.await_count, 2)
        self.assertEqual(self.client.stop.await_count, 2)

    async def test_structured_copilot_errors_are_distinguishable_and_private(self):
        from copilot import JsonRpcError

        for data, error_type, message in (
            ({"statusCode": 404}, llm.ConfigurationError, "not found"),
            ({"errorCode": "model_not_found"}, llm.ConfigurationError, "not found"),
            ({"statusCode": 402}, llm.ProviderError, "quota"),
            ({"errorCode": "error", "providerErrorCode": "insufficient_quota"},
             llm.ProviderError, "quota"),
            ({"errorCode": "rate_limited"}, llm.ProviderError, "rate limit"),
            ({"statusCode": 403}, llm.AuthenticationError, "access"),
        ):
            with self.subTest(data=data):
                self.session.send_and_wait.side_effect = JsonRpcError(
                    -32000, "private research prompt", data=data
                )
                with self.assertRaises(error_type) as caught:
                    await llm.generate_async(request("copilot"))
                self.assertIn(message, str(caught.exception).lower())
                self.assertNotIn("private research prompt", str(caught.exception))

    async def test_legacy_copilot_session_error_is_classified_from_event(self):
        from copilot.session_events import SessionErrorData

        async def fail(*args, **kwargs):
            handler = self.session.on.call_args.args[0]
            handler(SimpleNamespace(
                agent_id=None,
                data=SessionErrorData(error_type="error", message="private prompt",
                                      status_code=429),
            ))
            raise Exception("Session error: private prompt")

        self.session.send_and_wait.side_effect = fail
        with self.assertRaises(llm.ProviderError) as caught:
            await llm.generate_async(request("copilot"))
        self.assertIn("rate limit", str(caught.exception).lower())
        self.assertNotIn("private prompt", str(caught.exception))
        self.session.on.return_value.assert_called_once()

    async def test_copilot_session_creation_error_is_classified(self):
        from copilot import JsonRpcError

        self.client.create_session.side_effect = JsonRpcError(
            -32000, "private prompt", data={"errorCode": "model_not_found"}
        )
        with self.assertRaisesRegex(llm.ConfigurationError, "not found") as caught:
            await llm.generate_async(request("copilot"))
        self.assertNotIn("private prompt", str(caught.exception))
        self.client.stop.assert_awaited_once()

    async def test_client_is_stopped_when_startup_fails(self):
        self.client.start.side_effect = RuntimeError("startup failure")
        with self.assertRaises(llm.ProviderError):
            await llm.generate_async(request("copilot"))
        self.client.stop.assert_awaited_once()

    async def test_copilot_sends_images_as_blob_attachments(self):
        await llm.generate_async(request(
            "copilot", inputs=(llm.TextInput("Describe image:"),
                               llm.MediaInput(b"image", "image/png"))
        ))
        args = self.session.send_and_wait.await_args
        self.assertIn("Describe image:", args.args[0])
        self.assertEqual(args.kwargs["attachments"], [
            {"type": "blob", "data": "aW1hZ2U=", "mimeType": "image/png",
             "displayName": "input-1.png"},
        ])

    async def test_copilot_rejects_images_when_model_reports_no_vision(self):
        self.client.list_models.return_value = [SimpleNamespace(
            id="fixed", capabilities=SimpleNamespace(
                supports=SimpleNamespace(vision=False)
            ),
        )]
        with self.assertRaises(llm.UnsupportedCapabilityError):
            await llm.generate_async(request(
                "copilot", model="fixed",
                inputs=(llm.TextInput("Describe"), llm.MediaInput(b"image", "image/png")),
            ))
        self.client.create_session.assert_not_awaited()

    async def test_sync_bridge_fails_inside_loop(self):
        with self.assertRaises(llm.ConfigurationError):
            llm.generate(request("copilot"))

    async def test_concurrent_calls_use_separate_sessions(self):
        second_client = AsyncMock()
        second_client.get_auth_status.return_value = SimpleNamespace(is_authenticated=True)
        second_session = AsyncMock()
        second_session.on = Mock(return_value=Mock())
        second_session.__aenter__.return_value = second_session
        second_client.create_session.return_value = second_session
        second_session.send_and_wait.return_value = SimpleNamespace(
            data=SimpleNamespace(content="second", model=None, output_tokens=None, fusion=None)
        )
        self.client_factory.side_effect = [self.client, second_client]
        first, second = await asyncio.gather(
            llm.generate_async(request("copilot", inputs=(llm.TextInput("first prompt"),))),
            llm.generate_async(request("copilot", inputs=(llm.TextInput("second prompt"),))),
        )
        self.assertEqual((first.output, second.output), ('{"ok":true}', "second"))
        self.session.send_and_wait.assert_awaited_once_with("first prompt", timeout=60.0)
        second_session.send_and_wait.assert_awaited_once_with("second prompt", timeout=60.0)
        self.client.stop.assert_awaited_once()
        second_client.stop.assert_awaited_once()


@unittest.skipUnless(os.environ.get("COPILOT_LIVE_TEST") == "1", "opt-in Copilot smoke test")
class CopilotLiveSmokeTest(unittest.TestCase):
    def test_configured_model(self):
        model = os.environ.get("COPILOT_TEST_MODEL")
        if not model:
            self.fail("Set COPILOT_TEST_MODEL to an available fixed model or fusion.")
        tier = os.environ.get("COPILOT_TEST_FUSION_TIER")
        result = llm.generate(request(
            "copilot", model=model, fusion_tier=tier, timeout=120,
            inputs=(llm.TextInput("Reply with the single word: ready"),),
        ))
        self.assertTrue(result.raw_text.strip())


if __name__ == "__main__":
    unittest.main()
