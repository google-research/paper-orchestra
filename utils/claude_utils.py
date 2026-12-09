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

import os
import re
import json
import time
import base64
import shutil
import tempfile
import threading
import subprocess
from typing import Optional, Callable, Dict, Any, List

import dotenv
import json_repair

dot_file = os.path.join(os.path.dirname(__file__), "../.env")
dotenv.load_dotenv(dot_file)

_anthropic_client = None
_anthropic_client_lock = threading.Lock()

_claude_code_semaphore: Optional[threading.BoundedSemaphore] = None
_semaphore_init_lock = threading.Lock()


# ==========================================
# CLIENT / BINARY INIT (lazy, thread-safe)
# ==========================================


def _get_semaphore() -> threading.BoundedSemaphore:
    global _claude_code_semaphore
    if _claude_code_semaphore is None:
        with _semaphore_init_lock:
            if _claude_code_semaphore is None:
                n = int(os.getenv("CLAUDE_CODE_MAX_CONCURRENCY", "3"))
                _claude_code_semaphore = threading.BoundedSemaphore(n)
    return _claude_code_semaphore


def get_anthropic_client():
    """Returns a shared Anthropic client, creating it on first use.

    Only requires ANTHROPIC_API_KEY when a non-claude-code model is called.
    """
    global _anthropic_client
    if _anthropic_client is None:
        with _anthropic_client_lock:
            if _anthropic_client is None:
                try:
                    import anthropic  # type: ignore
                except ImportError as exc:
                    raise ImportError(
                        "anthropic package not found. Install with: pip install anthropic"
                    ) from exc
                api_key = os.getenv("ANTHROPIC_API_KEY")
                if not api_key:
                    raise ValueError(
                        "ANTHROPIC_API_KEY must be set to use Anthropic (claude-*) models. "
                        "For keyless use, switch to a claude-code:* model."
                    )
                _anthropic_client = anthropic.Anthropic(api_key=api_key)
    return _anthropic_client


def _get_claude_binary() -> str:
    binary = shutil.which("claude")
    if not binary:
        raise RuntimeError(
            "'claude' binary not found on PATH. "
            "Install Claude Code (https://claude.ai/code) and ensure it is logged in "
            "before using claude-code:* models."
        )
    return binary


# ==========================================
# MODEL ROUTING HELPERS
# ==========================================

# Maps short aliases used in claude-code:* model names to real model IDs.
_CLAUDE_CODE_MODEL_ALIASES: Dict[str, str] = {
    "opus": "claude-opus-5-5",
    "sonnet": "claude-sonnet-5-5",
    "haiku": "claude-haiku-5-5",
    "fable": "claude-fable-5-2",
}


def is_claude_code_model(model_name: str) -> bool:
    return model_name.lower().startswith("claude-code:")


def _resolve_model(model_name: str) -> str:
    """Resolves 'claude-code:sonnet' -> 'claude-sonnet-5-5', passes others through."""
    if is_claude_code_model(model_name):
        suffix = model_name.split(":", 1)[1].lower()
        return _CLAUDE_CODE_MODEL_ALIASES.get(suffix, f"claude-{suffix}")
    return model_name


# ==========================================
# PARSERS  (same contract as gemini_utils)
# ==========================================


def parse_claude_json_results(response: str):
    if not response or not isinstance(response, str):
        return None

    # 1. Fenced ```json block
    fence = re.search(r"```json\s*(.*?)\s*```", response, re.DOTALL)
    if fence:
        try:
            return json_repair.loads(fence.group(1).strip())
        except Exception:
            pass

    # 2. Any ```...``` block that contains JSON
    for block in re.findall(r"```[a-z]*\s*(.*?)\s*```", response, re.DOTALL):
        try:
            parsed = json_repair.loads(block.strip())
            if isinstance(parsed, (dict, list)):
                return parsed
        except Exception:
            continue

    # 3. Outermost {} or []
    for start_char, end_char in [("{", "}"), ("[", "]")]:
        start = response.find(start_char)
        end = response.rfind(end_char)
        if start != -1 and end != -1 and end > start:
            try:
                return json_repair.loads(response[start : end + 1])
            except Exception:
                pass

    return None


def parse_claude_latex_results(response: str) -> str:
    match = re.search(r"```latex\s*(.*?)\s*```", response.strip(), re.DOTALL)
    if match:
        return match.group(1)
    return response


def parse_claude_json_latex_response(response_text: str) -> str:
    """Same contract as parse_gemini_json_latex_response — returns a JSON string."""
    result: Dict[str, Any] = {"json": None, "latex": None}

    json_match = re.search(r"```json\s*(.*?)\s*```", response_text, re.DOTALL)
    if json_match:
        try:
            result["json"] = json_repair.loads(json_match.group(1))
        except Exception:
            result["json"] = {"error": "Invalid JSON format returned"}

    latex_match = re.search(r"```latex\s*(.*?)\s*```", response_text, re.DOTALL)
    if latex_match:
        result["latex"] = latex_match.group(1)
    else:
        print(" >> Warning: No ```latex``` block found.")

    return json.dumps(result)


# ==========================================
# GENERATION CONFIG MAPPING
# ==========================================


def _map_generation_configs(generation_configs: Optional[Dict]) -> Dict:
    """Convert Gemini-style generation_configs to Anthropic API kwargs."""
    if not generation_configs:
        return {}

    cfg = dict(generation_configs)
    result: Dict[str, Any] = {}

    if "system_instruction" in cfg:
        result["system"] = cfg.pop("system_instruction")
    if "temperature" in cfg:
        result["temperature"] = cfg.pop("temperature")
    if "max_output_tokens" in cfg:
        result["max_tokens"] = cfg.pop("max_output_tokens")

    # Drop Gemini-only keys silently
    for key in ("response_mime_type", "tools", "candidate_count",
                 "response_modalities", "image_config"):
        cfg.pop(key, None)

    return result


# ==========================================
# ANTHROPIC API BACKEND (Backend A)
# ==========================================


def _call_via_anthropic_api(
    contents: List[Dict],
    model_name: str,
    generation_configs: Optional[Dict] = None,
    result_parsing_func: Callable = parse_claude_json_results,
    check_parsed_response_not_none: bool = True,
    max_retries: int = 5,
    base_interval_sec: int = 5,
) -> Dict[str, Any]:
    client = get_anthropic_client()
    mapped = _map_generation_configs(generation_configs)

    system = mapped.pop("system", None)
    temperature = mapped.pop("temperature", None)
    max_tokens = int(mapped.pop("max_tokens", 16000))

    raw_response = None
    parsed_response = None

    for attempt in range(max_retries):
        try:
            kwargs: Dict[str, Any] = {
                "model": model_name,
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": contents}],
            }
            if system:
                kwargs["system"] = system
            if temperature is not None:
                kwargs["temperature"] = float(temperature)

            response = client.messages.create(**kwargs)
            raw_response = response.content[0].text
            parsed_response = result_parsing_func(raw_response)

            if check_parsed_response_not_none:
                assert parsed_response is not None, (
                    f"Parsed response is None. Raw response:\n{raw_response}"
                )

            return {"raw_response": raw_response, "parsed_response": parsed_response}

        except Exception as e:
            error_msg = str(e)
            print(
                f"Warning: Anthropic API call failed on attempt {attempt + 1} of "
                f"{max_retries}. Error: {error_msg}"
            )
            if any(tok in error_msg.lower() for tok in
                   ("400", "invalid_request_error", "context_length_exceeded")):
                print("Detected non-retryable error. Not retrying.")
                raise

            if attempt + 1 == max_retries:
                print(f"Error: All {max_retries} retry attempts failed.")
                raise

            delay = base_interval_sec * (2 ** (attempt - 1)) if attempt > 0 else 0
            if delay:
                time.sleep(delay)

    return {"raw_response": raw_response, "parsed_response": parsed_response}


# ==========================================
# CLAUDE CODE SUBPROCESS BACKEND (Backend B)
# ==========================================


def _contents_to_text_prompt(contents: List[Dict], tmp_dir: str) -> str:
    """
    Flatten Anthropic-format content blocks into a plain-text prompt for the
    Claude Code subprocess.  Binary payloads are written to tmp_dir and
    referenced by absolute path so the subprocess can Read them.
    """
    parts: List[str] = []
    counter = [0]

    def _next_id() -> int:
        counter[0] += 1
        return counter[0]

    for block in contents:
        btype = block.get("type", "text")

        if btype == "text":
            parts.append(block.get("text", ""))

        elif btype == "image":
            source = block.get("source", {})
            if source.get("type") == "base64":
                mime = source.get("media_type", "image/png")
                ext = "png" if "png" in mime else "jpg"
                path = os.path.join(tmp_dir, f"img_{_next_id()}.{ext}")
                with open(path, "wb") as fh:
                    fh.write(base64.b64decode(source["data"]))
                parts.append(f"\n[Image file at: {path}]\n")
            elif source.get("type") == "path":
                parts.append(f"\n[Image file at: {source['path']}]\n")

        elif btype == "document":
            source = block.get("source", {})
            if source.get("type") == "base64":
                path = os.path.join(tmp_dir, f"doc_{_next_id()}.pdf")
                with open(path, "wb") as fh:
                    fh.write(base64.b64decode(source["data"]))
                parts.append(f"\n[PDF file at: {path}]\n")
            elif source.get("type") == "path":
                parts.append(f"\n[PDF file at: {source['path']}]\n")

    return "\n".join(parts)


def _call_via_claude_code(
    contents: List[Dict],
    model_name: str,
    generation_configs: Optional[Dict] = None,
    result_parsing_func: Callable = parse_claude_json_results,
    check_parsed_response_not_none: bool = True,
    max_retries: int = 5,
    base_interval_sec: int = 5,
    allowed_tools: Optional[List[str]] = None,
) -> Dict[str, Any]:
    binary = _get_claude_binary()
    resolved_model = _resolve_model(model_name)
    mapped = _map_generation_configs(generation_configs)
    system = mapped.get("system")

    # Safety: never allow write-side tools from within pipeline calls
    safe_tools = [t for t in (allowed_tools or [])
                  if t not in ("Bash", "Write", "Edit", "MultiEdit")]

    raw_response = None
    parsed_response = None
    semaphore = _get_semaphore()

    for attempt in range(max_retries):
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                prompt_text = _contents_to_text_prompt(contents, tmp_dir)

                cmd = [
                    binary,
                    "-p", prompt_text,
                    "--output-format", "json",
                    "--max-turns", "1",
                    "--model", resolved_model,
                ]
                if system:
                    cmd.extend(["--system-prompt", system])
                if safe_tools:
                    cmd.extend(["--allowedTools", ",".join(safe_tools)])

                with semaphore:
                    proc = subprocess.run(
                        cmd,
                        capture_output=True,
                        text=True,
                        cwd=tmp_dir,
                        timeout=300,
                    )

                if proc.returncode != 0:
                    raise RuntimeError(
                        f"Claude Code subprocess exited with code {proc.returncode}. "
                        f"stderr: {proc.stderr[:800]}"
                    )

                try:
                    output = json.loads(proc.stdout)
                    raw_response = output.get("result") or output.get("content") or proc.stdout
                except json.JSONDecodeError:
                    raw_response = proc.stdout

            parsed_response = result_parsing_func(raw_response)

            if check_parsed_response_not_none:
                assert parsed_response is not None, (
                    f"Parsed response is None. Raw response:\n{raw_response}"
                )

            return {"raw_response": raw_response, "parsed_response": parsed_response}

        except Exception as e:
            error_msg = str(e)
            print(
                f"Warning: Claude Code call failed on attempt {attempt + 1} of "
                f"{max_retries}. Error: {error_msg}"
            )
            if attempt + 1 == max_retries:
                print(f"Error: All {max_retries} retry attempts failed.")
                raise

            delay = base_interval_sec * (2 ** (attempt - 1)) if attempt > 0 else 0
            if delay:
                time.sleep(delay)

    return {"raw_response": raw_response, "parsed_response": parsed_response}


# ==========================================
# PUBLIC API  (same shapes as gemini_utils)
# ==========================================


def call_claude_with_contents(
    contents: List[Dict],
    model_name: str,
    result_parsing_func: Callable = parse_claude_json_results,
    generation_configs: Optional[Dict] = None,
    check_parsed_response_not_none: bool = True,
    max_retries: int = 5,
    base_interval_sec: int = 5,
    allowed_tools: Optional[List[str]] = None,
) -> Dict[str, Any]:
    if is_claude_code_model(model_name):
        return _call_via_claude_code(
            contents=contents,
            model_name=model_name,
            generation_configs=generation_configs,
            result_parsing_func=result_parsing_func,
            check_parsed_response_not_none=check_parsed_response_not_none,
            max_retries=max_retries,
            base_interval_sec=base_interval_sec,
            allowed_tools=allowed_tools,
        )
    return _call_via_anthropic_api(
        contents=contents,
        model_name=model_name,
        generation_configs=generation_configs,
        result_parsing_func=result_parsing_func,
        check_parsed_response_not_none=check_parsed_response_not_none,
        max_retries=max_retries,
        base_interval_sec=base_interval_sec,
    )


def call_claude_with_text_prompt(
    prompt: str,
    model_name: str,
    result_parsing_func: Callable = parse_claude_json_results,
    generation_configs: Optional[Dict] = None,
    check_parsed_response_not_none: bool = True,
    max_retries: int = 5,
    base_interval_sec: int = 5,
) -> Dict[str, Any]:
    contents = [{"type": "text", "text": prompt}]
    return call_claude_with_contents(
        contents=contents,
        model_name=model_name,
        result_parsing_func=result_parsing_func,
        generation_configs=generation_configs,
        check_parsed_response_not_none=check_parsed_response_not_none,
        max_retries=max_retries,
        base_interval_sec=base_interval_sec,
    )


def call_claude_with_images(
    prompt: str,
    images: List[str],
    model_name: str,
    result_parsing_func: Callable = parse_claude_json_results,
    generation_configs: Optional[Dict] = None,
    check_parsed_response_not_none: bool = True,
    max_retries: int = 5,
    base_interval_sec: int = 5,
) -> Dict[str, Any]:
    contents: List[Dict] = [{"type": "text", "text": prompt}]
    for image_path in images:
        with open(image_path, "rb") as fh:
            img_data = base64.b64encode(fh.read()).decode("utf-8")
        ext = os.path.splitext(image_path)[1].lower()
        mime_type = "image/png" if ext == ".png" else "image/jpeg"
        contents.append({
            "type": "image",
            "source": {"type": "base64", "media_type": mime_type, "data": img_data},
        })
    # Claude Code subprocess can Read the files directly
    tools = ["Read"] if is_claude_code_model(model_name) else None
    return call_claude_with_contents(
        contents=contents,
        model_name=model_name,
        result_parsing_func=result_parsing_func,
        generation_configs=generation_configs,
        check_parsed_response_not_none=check_parsed_response_not_none,
        max_retries=max_retries,
        base_interval_sec=base_interval_sec,
        allowed_tools=tools,
    )


def call_claude_with_pdf(
    pdf_path: str,
    prompt: str,
    model_name: str,
    result_parsing_func: Callable = parse_claude_json_results,
    generation_configs: Optional[Dict] = None,
    check_parsed_response_not_none: bool = True,
    max_retries: int = 5,
    base_interval_sec: int = 5,
) -> Dict[str, Any]:
    if is_claude_code_model(model_name):
        # Claude Code subprocess reads the file via the Read tool
        contents: List[Dict] = [
            {"type": "document", "source": {"type": "path", "path": os.path.abspath(pdf_path)}},
            {"type": "text", "text": prompt},
        ]
        tools = ["Read"]
    else:
        with open(pdf_path, "rb") as fh:
            pdf_data = base64.b64encode(fh.read()).decode("utf-8")
        contents = [
            {
                "type": "document",
                "source": {
                    "type": "base64",
                    "media_type": "application/pdf",
                    "data": pdf_data,
                },
            },
            {"type": "text", "text": prompt},
        ]
        tools = None
    return call_claude_with_contents(
        contents=contents,
        model_name=model_name,
        result_parsing_func=result_parsing_func,
        generation_configs=generation_configs,
        check_parsed_response_not_none=check_parsed_response_not_none,
        max_retries=max_retries,
        base_interval_sec=base_interval_sec,
        allowed_tools=tools,
    )
