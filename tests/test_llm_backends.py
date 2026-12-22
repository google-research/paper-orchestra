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

"""Offline tests for the LLM router and the Claude backend. No network calls."""

import io
import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import anthropic
import httpx2
import matplotlib
import pymupdf
from google.genai import types

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import utils.claude_utils as cu  # noqa: E402
from utils import llm_backend_utils as lb  # noqa: E402

CLAUDE = "claude-opus-5-5"


def _png_bytes():
    plt.plot([1, 2])
    buf = io.BytesIO()
    plt.savefig(buf, format="png")
    plt.close("all")
    return buf.getvalue()


def _pdf_bytes(text="hello " * 50):
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), text)
    return doc.tobytes()


class _FakeClaudeServer:
    """Answers Messages API streaming requests with a fixed text reply."""

    def __init__(self):
        self.requests = []
        self.reply = '```json\n{"ok": 1}\n```'

    def __call__(self, request):
        body = json.loads(request.content)
        self.requests.append((request, body))
        events = [
            ("message_start", {"type": "message_start", "message": {
                "id": "msg_1", "type": "message", "role": "assistant",
                "model": body["model"], "content": [], "stop_reason": None,
                "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 0}}}),
            ("content_block_start", {"type": "content_block_start", "index": 0,
                                     "content_block": {"type": "text", "text": ""}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                     "delta": {"type": "text_delta", "text": self.reply}}),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            ("message_delta", {"type": "message_delta",
                               "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                               "usage": {"output_tokens": 5}}),
            ("message_stop", {"type": "message_stop"}),
        ]
        sse = "".join(f"event: {e}\ndata: {json.dumps(d)}\n\n" for e, d in events)
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, content=sse.encode()
        )


class ClaudeRequestTests(unittest.TestCase):
    """Requests go through the real SDK into a fake server, so the wire format is checked."""

    def setUp(self):
        self.server = _FakeClaudeServer()
        client = anthropic.Anthropic(
            api_key="sk-ant-test",
            http_client=anthropic.DefaultHttpxClient(
                transport=httpx2.MockTransport(self.server)
            ),
        )
        patcher = mock.patch.object(cu, "_claude_client", client)
        patcher.start()
        self.addCleanup(patcher.stop)

    def last_body(self):
        return self.server.requests[-1][1]

    def test_text_prompt(self):
        result = lb.call_llm_with_text_prompt(
            "hi", CLAUDE, generation_configs={"system_instruction": "sys", "temperature": 0.7}
        )
        self.assertEqual(result["parsed_response"], {"ok": 1})
        request, body = self.server.requests[-1]
        self.assertEqual(body["system"], "sys")
        self.assertNotIn("temperature", body)
        self.assertEqual(body["output_config"], {"effort": "high"})
        self.assertTrue(body["stream"])
        self.assertEqual(body["fallbacks"], "default")
        self.assertIn("server-side-fallback-2026-07-01", request.headers["anthropic-beta"])

    def test_no_fallbacks_for_other_models(self):
        lb.call_llm_with_text_prompt("hi", "claude-sonnet-4-6")
        self.assertNotIn("fallbacks", self.last_body())

    def test_contents_with_mislabelled_image_and_pdf(self):
        lb.call_llm_with_contents(
            [
                "plain string",
                types.Part.from_text(text="part"),
                types.Part.from_bytes(data=_png_bytes(), mime_type="image/jpeg"),
                types.Part.from_bytes(data=_pdf_bytes(), mime_type="application/pdf"),
            ],
            CLAUDE,
        )
        content = self.last_body()["messages"][0]["content"]
        self.assertEqual([c["type"] for c in content], ["text", "text", "image", "document"])
        self.assertEqual(content[0]["text"], "plain string")
        self.assertEqual(content[2]["source"]["media_type"], "image/png")

    def test_images_and_pdf_from_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            png_path = os.path.join(tmp, "a.png")
            pdf_path = os.path.join(tmp, "a.pdf")
            with open(png_path, "wb") as f:
                f.write(_png_bytes())
            with open(pdf_path, "wb") as f:
                f.write(_pdf_bytes())
            lb.call_llm_with_images("look", [png_path], CLAUDE, return_json=False)
            self.assertEqual(
                [c["type"] for c in self.last_body()["messages"][0]["content"]],
                ["image", "text"],
            )
            lb.call_llm_with_pdf(pdf_path, "rate", CLAUDE, system_instruction="s2")
            body = self.last_body()
            self.assertEqual(body["messages"][0]["content"][0]["type"], "document")
            self.assertEqual(body["system"], "s2")

    def test_claude_token_is_the_api_key(self):
        with mock.patch.object(cu, "_claude_client", None), mock.patch.dict(
            os.environ, {"CLAUDE_TOKEN": "sk-ant-from-env"}
        ):
            self.assertEqual(cu.get_claude_client().api_key, "sk-ant-from-env")


def _message(*blocks, stop_reason="end_turn"):
    return SimpleNamespace(content=list(blocks), stop_reason=stop_reason, stop_details=None)


def _text(text):
    return SimpleNamespace(type="text", text=text)


class _Stream:
    def __init__(self, outcome):
        self.outcome = outcome

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def _status_error(error_class, status):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return error_class(
        "error", response=httpx2.Response(status, request=request), body=None
    )


class ClaudeRetryTests(unittest.TestCase):
    """Control flow of call_claude_with_content, with a scripted client."""

    def call(self, *outcomes, parser=lambda s: s):
        queue = list(outcomes)
        stream = mock.Mock(side_effect=lambda **kw: _Stream(queue.pop(0)))
        client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(stream=stream)))
        with mock.patch.object(cu, "get_claude_client", return_value=client), mock.patch.object(
            cu.time, "sleep"
        ):
            try:
                return cu.call_claude_with_content(
                    [{"type": "text", "text": "hi"}], CLAUDE, result_parsing_func=parser
                )
            finally:
                self.calls = stream.call_count

    def test_keeps_only_text_after_fallback(self):
        result = self.call(
            _message(_text("partial {"), SimpleNamespace(type="fallback"), _text('{"a": 1}'))
        )
        self.assertEqual(result["raw_response"], '{"a": 1}')

    def test_refusal_is_not_retried(self):
        with self.assertRaises(cu.ClaudeRequestError):
            self.call(_message(stop_reason="refusal"))
        self.assertEqual(self.calls, 1)

    def test_cut_off_reply_is_not_retried(self):
        with self.assertRaises(cu.ClaudeRequestError):
            self.call(_message(_text("{"), stop_reason="max_tokens"))
        self.assertEqual(self.calls, 1)

    def test_client_errors_are_not_retried(self):
        for error_class, status in [
            (anthropic.BadRequestError, 400),
            (anthropic.APIStatusError, 413),
            (anthropic.UnprocessableEntityError, 422),
        ]:
            with self.subTest(status=status):
                with self.assertRaises(error_class):
                    self.call(_status_error(error_class, status))
                self.assertEqual(self.calls, 1)

    def test_rate_limit_and_server_errors_are_retried(self):
        result = self.call(
            _status_error(anthropic.RateLimitError, 429),
            _status_error(anthropic.InternalServerError, 500),
            _message(_text("ok")),
        )
        self.assertEqual(result["raw_response"], "ok")
        self.assertEqual(self.calls, 3)

    def test_unparseable_reply_is_retried(self):
        result = self.call(
            _message(_text("no json")),
            _message(_text('{"a": 2}')),
            parser=lb.parse_gemini_json_results,
        )
        self.assertEqual(result["parsed_response"], {"a": 2})
        self.assertEqual(self.calls, 2)


class RouterTests(unittest.TestCase):
    def test_gemini_gets_contents_unchanged(self):
        contents = ["x", types.Part.from_text(text="y")]
        with mock.patch.object(lb, "call_gemini_with_contents", return_value={}) as gemini:
            lb.call_llm_with_contents(
                contents, "gemini-3.1-pro-preview", generation_configs={"temperature": 0.5}
            )
        kwargs = gemini.call_args.kwargs
        self.assertIs(kwargs["contents"], contents)
        self.assertEqual(kwargs["generation_configs"], {"temperature": 0.5})
        self.assertIs(kwargs["result_parsing_func"], lb.parse_gemini_json_results)

    def test_openai_gets_images_and_pdf_text(self):
        with mock.patch.object(lb, "call_openai_models_with_content", return_value={}) as openai:
            lb.call_llm_with_contents(
                [
                    types.Part.from_bytes(data=_pdf_bytes("findings " * 30), mime_type="application/pdf"),
                    types.Part.from_bytes(data=_png_bytes(), mime_type="image/png"),
                    "task",
                ],
                "gpt-5",
                generation_configs={
                    "system_instruction": "S",
                    "temperature": 0.2,
                    "max_completion_tokens": 100,
                },
            )
        kwargs = openai.call_args.kwargs
        self.assertEqual(kwargs["generation_configs"], {"max_completion_tokens": 100})
        content = kwargs["content"]
        self.assertIn("findings", content[0]["text"])
        self.assertTrue(content[1]["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertEqual(content[2], {"type": "text", "text": "task"})
        self.assertEqual(kwargs["system_prompt"], "S")

    def test_claude_detection(self):
        self.assertTrue(cu.is_claude_model("claude-opus-5-5"))
        self.assertFalse(cu.is_claude_model("gpt-5"))
        self.assertFalse(cu.is_claude_model("gemini-3.1-pro-preview"))


class CliTests(unittest.TestCase):
    def run_cli(self, *extra):
        import methods.paper_writer as paper_writer
        import paper_writing_cli

        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "raw", "figures"))
            open(os.path.join(tmp, "raw", "figures", "a.png"), "wb").close()
            argv = ["cli", "--raw_materials_dir", os.path.join(tmp, "raw"),
                    "--latex_template_dir", "templates/cvpr2025",
                    "--output_dir", os.path.join(tmp, "out"),
                    "--writer_model_name", CLAUDE, *extra]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(
                paper_writer, "write_single_paper"
            ) as write:
                paper_writing_cli.main()
        return write.call_args.kwargs

    def test_literature_model_defaults_to_writer(self):
        self.assertEqual(self.run_cli()["literature_model_name"], CLAUDE)

    def test_literature_model_flag(self):
        kwargs = self.run_cli("--literature_model_name", "gemini-3.1-pro-preview")
        self.assertEqual(kwargs["literature_model_name"], "gemini-3.1-pro-preview")


if __name__ == "__main__":
    unittest.main()
