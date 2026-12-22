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

from typing import Any
import base64
import os
import threading
import time

import anthropic
from dotenv import load_dotenv  # type: ignore

from utils.common_utils import get_image_mime_type

dot_file = os.path.join(os.path.dirname(__file__), "../.env")
load_dotenv(dot_file)

# Models that accept server-side refusal fallbacks (beta).
_FALLBACK_MODELS = {
    "claude-fable-5-2",
    "claude-fable-5-1",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
}


class ClaudeRequestError(Exception):
    """A Claude reply that retrying won't fix: a refusal or a cut-off reply."""


# HTTP 4xx statuses that can succeed on a later try. The SDK also retries these.
_RETRYABLE_CLIENT_STATUSES = {408, 409, 429}


def _is_retryable(error: Exception) -> bool:
    """A refusal, a cut-off reply or a 4xx error fails the same way every time."""
    if isinstance(error, ClaudeRequestError):
        return False
    if isinstance(error, anthropic.APIStatusError):
        return (
            error.status_code >= 500
            or error.status_code in _RETRYABLE_CLIENT_STATUSES
        )
    return True

_claude_client = None
_claude_client_lock = threading.Lock()


def is_claude_model(model_name: str) -> bool:
    return "claude" in model_name.lower()


def get_claude_client() -> anthropic.Anthropic:
    """Returns a shared Anthropic client, creating it on first use.

    Uses CLAUDE_TOKEN as the API key when it is set. Otherwise the SDK finds
    credentials itself (ANTHROPIC_API_KEY, or an `ant auth login` profile).
    """
    global _claude_client
    if _claude_client is None:
        with _claude_client_lock:
            if _claude_client is None:
                claude_token = os.environ.get("CLAUDE_TOKEN")
                if claude_token:
                    _claude_client = anthropic.Anthropic(api_key=claude_token)
                else:
                    _claude_client = anthropic.Anthropic()
    return _claude_client


def call_claude_with_content(
    content: list[dict[str, Any]],
    model_name: str,
    result_parsing_func: callable,
    check_parsed_response_not_none: bool = True,
    system_prompt: str = None,
    max_retries: int = 5,
    base_interval_sec: int = 5,
):
    """Sends one user message to Claude and parses the text of the reply.

    The request is streamed because paper drafts are long outputs.
    """
    raw_response = None
    parsed_response = None
    client = get_claude_client()

    request = {
        "model": model_name,
        "max_tokens": 64000,
        "output_config": {"effort": "high"},
        "messages": [{"role": "user", "content": content}],
    }
    if system_prompt:
        request["system"] = system_prompt
    if model_name in _FALLBACK_MODELS:
        request["betas"] = ["server-side-fallback-2026-07-01"]
        request["fallbacks"] = "default"

    for attempt in range(max_retries):
        try:
            with client.beta.messages.stream(**request) as stream:
                message = stream.get_final_message()

            if message.stop_reason == "refusal":
                raise ClaudeRequestError(
                    f"Claude refused the request: {message.stop_details}"
                )
            if message.stop_reason == "max_tokens":
                raise ClaudeRequestError("Claude response was cut off at max_tokens.")

            # After a server-side fallback the content holds the declining model's
            # partial text, a "fallback" block, then the full answer. Keep the answer.
            last_fallback = max(
                (i for i, block in enumerate(message.content) if block.type == "fallback"),
                default=-1,
            )
            raw_response = "".join(
                block.text
                for block in message.content[last_fallback + 1 :]
                if block.type == "text"
            )
            parsed_response = result_parsing_func(raw_response)

            if check_parsed_response_not_none:
                assert (
                    parsed_response is not None
                ), f"Parsed response is None, Here is the raw response:\n{raw_response}"

            return {
                "raw_response": raw_response,
                "parsed_response": parsed_response,
            }

        except Exception as e:
            if not _is_retryable(e):
                print(f"Error: Claude API call (model={model_name}) failed: {e}")
                raise

            print(
                f"Warning: Claude API call (model={model_name}) failed on attempt {attempt + 1} of {max_retries}. Error: {e}",
            )

            if attempt + 1 == max_retries:
                print(f"Error: All {max_retries} retry attempts failed.")
                raise e

            delay = base_interval_sec * (2 ** (attempt - 1)) if attempt > 0 else 0
            print(f"Retrying in {delay} seconds...")
            if delay > 0:
                time.sleep(delay)

    print("Error: Exited retry loop unexpectedly.")
    return {
        "raw_response": raw_response,
        "parsed_response": parsed_response,
    }


def _detect_image_mime_type(data: bytes, default: str) -> str:
    """Claude rejects images whose bytes don't match the declared media type."""
    if data.startswith(b"\x89PNG"):
        return "image/png"
    if data.startswith(b"\xff\xd8"):
        return "image/jpeg"
    if data.startswith(b"GIF8"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return default


def get_claude_part_from_bytes(data: bytes, mime_type: str) -> dict[str, Any]:
    encoded = base64.standard_b64encode(data).decode("utf-8")
    if mime_type == "application/pdf":
        return {
            "type": "document",
            "source": {"type": "base64", "media_type": mime_type, "data": encoded},
        }
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": _detect_image_mime_type(data, default=mime_type),
            "data": encoded,
        },
    }


def get_claude_image_part_from_path(image_path: str) -> dict[str, Any]:
    with open(image_path, "rb") as image_file:
        data = image_file.read()
    return get_claude_part_from_bytes(
        data, get_image_mime_type(image_path, default="image/jpeg")
    )


def get_claude_pdf_part_from_path(pdf_path: str) -> dict[str, Any]:
    with open(pdf_path, "rb") as pdf_file:
        return get_claude_part_from_bytes(pdf_file.read(), "application/pdf")
