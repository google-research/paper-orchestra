#!/usr/bin/env python3
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Smoke test for the Claude Code backend.

Requires the `claude` binary on PATH and an active login.
Sends a minimal prompt through call_claude_with_text_prompt using the
subprocess backend and verifies the response is a non-empty string.

Usage:
    python tests/smoke_claude_code.py
"""

import sys
import pathlib

# Make sure the project root is on the path
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))


def main() -> int:
    # Check binary availability before importing anything heavy
    import shutil
    if shutil.which("claude") is None:
        print("SKIP: 'claude' binary not found on PATH — log in with: claude login")
        return 0

    from utils.claude_utils import call_claude_with_text_prompt

    print("Smoke test: sending a minimal prompt via the Claude Code backend …")
    response = call_claude_with_text_prompt(
        prompt="Reply with exactly the word PONG and nothing else.",
        model_name="claude-code:sonnet",
        return_json=False,
    )

    if not isinstance(response, dict):
        print(f"FAIL: expected dict response, got {type(response)}")
        return 1

    raw = response.get("raw_response") or response.get("parsed_response") or ""
    if not raw:
        print(f"FAIL: empty response — full dict: {response}")
        return 1

    print(f"Response: {raw!r}")

    if "PONG" not in raw.upper():
        print(f"WARN: expected 'PONG' in response (model may have elaborated)")
    else:
        print("OK: response contains PONG")

    print("Smoke test passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
