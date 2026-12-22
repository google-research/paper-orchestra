# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Unit tests for paper_writing_cli helpers (_resolve_model, _check_credentials)."""

import sys
import pytest


# _resolve_model and _check_credentials live at module level in paper_writing_cli.
# Import the helpers directly (they have no heavy side-effects at import time).
sys.path.insert(0, ".")
from paper_writing_cli import _resolve_model, _BACKEND_DEFAULTS  # noqa: E402


class TestResolveModel:
    def test_explicit_arg_wins(self):
        assert _resolve_model("claude-opus-5-5", "anthropic") == "claude-opus-5-5"

    def test_backend_default_when_no_arg(self):
        for backend, default in _BACKEND_DEFAULTS.items():
            assert _resolve_model(None, backend) == default

    def test_gemini_fallback_when_no_backend(self):
        assert _resolve_model(None, None) == _BACKEND_DEFAULTS["gemini"]

    def test_explicit_arg_overrides_backend(self):
        assert _resolve_model("gpt-4o", "anthropic") == "gpt-4o"


class TestCheckCredentials:
    """_check_credentials calls sys.exit(1) on missing creds; we patch sys.exit."""

    def _run(self, backend, env, monkeypatch):
        import os
        # Clear all relevant env vars, then set the supplied ones
        for var in ("GEMINI_API_KEY", "VERTEX_AI_PROJECT", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
            monkeypatch.delenv(var, raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        from paper_writing_cli import _check_credentials
        return _check_credentials(backend)

    def test_gemini_with_key(self, monkeypatch):
        self._run("gemini", {"GEMINI_API_KEY": "fake"}, monkeypatch)  # must not raise

    def test_gemini_with_vertex(self, monkeypatch):
        self._run("gemini", {"VERTEX_AI_PROJECT": "my-project"}, monkeypatch)

    def test_gemini_missing_exits(self, monkeypatch):
        with pytest.raises(SystemExit):
            self._run("gemini", {}, monkeypatch)

    def test_openai_with_key(self, monkeypatch):
        self._run("openai", {"OPENAI_API_KEY": "sk-fake"}, monkeypatch)

    def test_openai_missing_exits(self, monkeypatch):
        with pytest.raises(SystemExit):
            self._run("openai", {}, monkeypatch)

    def test_anthropic_with_key(self, monkeypatch):
        self._run("anthropic", {"ANTHROPIC_API_KEY": "sk-ant-fake"}, monkeypatch)

    def test_anthropic_missing_exits(self, monkeypatch):
        with pytest.raises(SystemExit):
            self._run("anthropic", {}, monkeypatch)

    def test_claude_code_with_binary(self, monkeypatch):
        monkeypatch.setattr("shutil.which", lambda name: "/usr/local/bin/claude" if name == "claude" else None)
        from paper_writing_cli import _check_credentials
        _check_credentials("claude-code")  # must not raise

    def test_claude_code_missing_binary_exits(self, monkeypatch):
        monkeypatch.setattr("shutil.which", lambda name: None)
        from paper_writing_cli import _check_credentials
        with pytest.raises(SystemExit):
            _check_credentials("claude-code")
