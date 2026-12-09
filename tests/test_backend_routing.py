# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Unit tests for backend routing, content conversion, and parsers.

These tests run entirely offline — no API keys or binaries required.
Stubs for all heavy third-party deps are set up in conftest.py before
this module is collected.
"""

import base64
import sys

import pytest

sys.path.insert(0, ".")

from utils.llm_backend_utils import (  # noqa: E402
    _backend_for,
    _get_fast_model,
    _to_gemini_parts,
    _to_openai_content,
    parse_json_latex_results,
    parse_latex_results,
)


# ---------------------------------------------------------------------------
# _backend_for
# ---------------------------------------------------------------------------

class TestBackendFor:
    def test_gemini_default(self):
        assert _backend_for("gemini-3.1-pro-preview") == "gemini"

    def test_gemini_flash(self):
        assert _backend_for("gemini-3-flash-preview") == "gemini"

    def test_claude_api(self):
        assert _backend_for("claude-sonnet-5-5") == "anthropic"

    def test_claude_opus(self):
        assert _backend_for("claude-opus-5-5") == "anthropic"

    def test_claude_code_sonnet(self):
        assert _backend_for("claude-code:sonnet") == "claude_code"

    def test_claude_code_opus(self):
        assert _backend_for("claude-code:opus") == "claude_code"

    def test_claude_code_haiku(self):
        assert _backend_for("claude-code:haiku") == "claude_code"

    def test_gpt4(self):
        assert _backend_for("gpt-4o") == "openai"

    def test_o1(self):
        assert _backend_for("o1-mini") == "openai"

    def test_o3(self):
        assert _backend_for("o3-mini") == "openai"

    def test_case_insensitive(self):
        assert _backend_for("GPT-4O") == "openai"
        assert _backend_for("Claude-Sonnet-5-5") == "anthropic"


# ---------------------------------------------------------------------------
# _get_fast_model
# ---------------------------------------------------------------------------

class TestGetFastModel:
    def test_gemini_returns_fast_variant(self):
        result = _get_fast_model("gemini-3.1-pro-preview")
        assert _backend_for(result) == "gemini"

    def test_claude_api_stays_claude(self):
        result = _get_fast_model("claude-sonnet-5-5")
        assert _backend_for(result) == "anthropic"

    def test_claude_code_stays_claude_code(self):
        result = _get_fast_model("claude-code:sonnet")
        assert _backend_for(result) == "claude_code"

    def test_openai_stays_openai(self):
        result = _get_fast_model("gpt-4o")
        assert _backend_for(result) == "openai"


# ---------------------------------------------------------------------------
# _to_gemini_parts
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_b64():
    return base64.b64encode(b"fake_image_bytes").decode()


class TestToGeminiParts:
    def test_text_block(self):
        parts = _to_gemini_parts([{"type": "text", "text": "hello"}])
        assert parts == [{"k": "text", "text": "hello"}]

    def test_bare_string(self):
        parts = _to_gemini_parts(["bare string"])
        assert parts == [{"k": "text", "text": "bare string"}]

    def test_image_block(self, sample_b64):
        parts = _to_gemini_parts([
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": sample_b64}}
        ])
        assert len(parts) == 1
        assert parts[0]["k"] == "bytes"
        assert parts[0]["mime"] == "image/jpeg"
        assert parts[0]["len"] == len(base64.b64decode(sample_b64))

    def test_document_block(self, sample_b64):
        parts = _to_gemini_parts([
            {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": sample_b64}}
        ])
        assert parts[0]["k"] == "bytes"
        assert parts[0]["mime"] == "application/pdf"

    def test_mixed_content(self, sample_b64):
        contents = [
            {"type": "text", "text": "intro"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": sample_b64}},
            "bare",
        ]
        parts = _to_gemini_parts(contents)
        assert len(parts) == 3
        assert parts[0] == {"k": "text", "text": "intro"}
        assert parts[1]["mime"] == "image/png"
        assert parts[2] == {"k": "text", "text": "bare"}


# ---------------------------------------------------------------------------
# _to_openai_content
# ---------------------------------------------------------------------------

class TestToOpenAIContent:
    def test_text_block(self):
        result = _to_openai_content([{"type": "text", "text": "hello"}])
        assert result == [{"type": "text", "text": "hello"}]

    def test_bare_string(self):
        result = _to_openai_content(["bare"])
        assert result == [{"type": "text", "text": "bare"}]

    def test_image_block(self, sample_b64):
        result = _to_openai_content([
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": sample_b64}}
        ])
        assert result[0]["type"] == "image_url"
        assert f"data:image/jpeg;base64,{sample_b64}" in result[0]["image_url"]["url"]

    def test_document_becomes_text_fallback(self, sample_b64):
        result = _to_openai_content([
            {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": sample_b64}}
        ])
        assert result[0]["type"] == "text"


# ---------------------------------------------------------------------------
# parse_latex_results
# ---------------------------------------------------------------------------

class TestParseLatexResults:
    def test_strips_fence(self):
        raw = "```latex\n\\documentclass{article}\n```"
        assert parse_latex_results(raw) == "\\documentclass{article}"

    def test_passthrough_no_fence(self):
        raw = "\\documentclass{article}"
        assert parse_latex_results(raw) == raw

    def test_ignores_surrounding_text(self):
        raw = "Preamble\n```latex\n\\section{X}\n```\nEpilogue"
        assert "\\section{X}" in parse_latex_results(raw)


# ---------------------------------------------------------------------------
# parse_json_latex_results
# ---------------------------------------------------------------------------

class TestParseJsonLatexResults:
    def _sample(self):
        return (
            "Some preamble\n"
            '```json\n{"plan": "fix intro", "score": 7}\n```\n'
            "Middle text\n"
            "```latex\n\\documentclass{article}\n\\begin{document}\n```"
        )

    def test_json_block(self):
        result = parse_json_latex_results(self._sample())
        assert result["json"] == {"plan": "fix intro", "score": 7}

    def test_latex_block(self):
        result = parse_json_latex_results(self._sample())
        assert "\\documentclass{article}" in result["latex"]

    def test_missing_json_returns_none(self):
        result = parse_json_latex_results("```latex\n\\x\n```")
        assert result["json"] is None

    def test_missing_latex_returns_none(self):
        result = parse_json_latex_results('```json\n{"a": 1}\n```')
        assert result["latex"] is None

    def test_invalid_json_does_not_raise(self):
        result = parse_json_latex_results("```json\nnot json\n```")
        assert result["json"] is not None
