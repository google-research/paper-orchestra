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

import re
import json
import base64
from typing import Optional, Callable, Dict, Any, List

from utils.gemini_utils import (
    call_gemini_with_text_prompt,
    parse_gemini_json_results,
    call_gemini_with_contents,
    call_gemini_with_images,
)
from utils.openai_utils import (
    call_openai_models_with_text_prompt,
    call_openai_models_with_content,
    parse_openai_json_results,
    get_openai_image_part_from_path,
)
from utils.claude_utils import (
    call_claude_with_text_prompt,
    call_claude_with_images,
    call_claude_with_pdf,
    call_claude_with_contents,
    parse_claude_json_results,
    is_claude_code_model,
    _get_semaphore,
    _resolve_model,
    _map_generation_configs,
    _get_claude_binary,
    _contents_to_text_prompt,
)
from utils.pdf_utils import load_paper


def identity_parse(response: str):
    return response


def parse_latex_results(response: str) -> str:
    """Backend-neutral LaTeX parser — strips ```latex fences."""
    match = re.search(r"```latex\s*(.*?)\s*```", response.strip(), re.DOTALL)
    if match:
        return match.group(1)
    return response


def parse_json_latex_results(response_text: str) -> Dict[str, Any]:
    """Backend-neutral parser for responses containing a JSON worklog + LaTeX block."""
    result: Dict[str, Any] = {"json": None, "latex": None}
    json_match = re.search(r"```json\s*(.*?)\s*```", response_text, re.DOTALL)
    if json_match:
        try:
            result["json"] = json.loads(json_match.group(1))
        except json.JSONDecodeError:
            result["json"] = {"error": "Invalid JSON format returned"}
    latex_match = re.search(r"```latex\s*(.*?)\s*```", response_text, re.DOTALL)
    if latex_match:
        result["latex"] = latex_match.group(1)
    return result


# ==========================================
# BACKEND SELECTION
# ==========================================


def _backend_for(model_name: str) -> str:
    """Returns 'gemini' | 'openai' | 'anthropic' | 'claude_code'."""
    name = model_name.lower()
    if name.startswith("claude-code:"):
        return "claude_code"
    if name.startswith("claude-"):
        return "anthropic"
    if any(tok in name for tok in ("gpt", "o1", "o3")):
        return "openai"
    return "gemini"


def get_llm_parser(model_name: str, return_json: bool = True) -> Callable:
    if not return_json:
        return identity_parse
    backend = _backend_for(model_name)
    if backend == "openai":
        return parse_openai_json_results
    if backend in ("anthropic", "claude_code"):
        return parse_claude_json_results
    return parse_gemini_json_results


# ==========================================
# UNIFIED ROUTER FUNCTIONS
# ==========================================


def call_llm_with_text_prompt(
    prompt: str,
    model_name: str,
    generation_configs: Optional[Dict[str, Any]] = None,
    check_parsed_response_not_none: bool = True,
    return_json: bool = True,
    result_parsing_func: Optional[Callable] = None,
) -> Dict[str, Any]:
    """Route a plain-text prompt to the backend selected by model_name."""
    parser = (
        result_parsing_func
        if result_parsing_func is not None
        else get_llm_parser(model_name, return_json)
    )

    if generation_configs is None:
        generation_configs = {}

    backend = _backend_for(model_name)

    if backend == "openai":
        configs = dict(generation_configs)
        system_prompt = configs.pop("system_instruction", None)
        configs.pop("temperature", None)
        return call_openai_models_with_text_prompt(
            prompt=prompt,
            model_name=model_name,
            generation_configs=configs,
            result_parsing_func=parser,
            check_parsed_response_not_none=check_parsed_response_not_none,
            system_prompt=system_prompt,
        )

    if backend in ("anthropic", "claude_code"):
        return call_claude_with_text_prompt(
            prompt=prompt,
            model_name=model_name,
            generation_configs=generation_configs,
            result_parsing_func=parser,
            check_parsed_response_not_none=check_parsed_response_not_none,
        )

    # gemini (default)
    return call_gemini_with_text_prompt(
        prompt=prompt,
        model_name=model_name,
        generation_configs=generation_configs,
        result_parsing_func=parser,
        check_parsed_response_not_none=check_parsed_response_not_none,
    )


def call_llm_with_images(
    prompt: str,
    images: list[str],
    model_name: str,
    generation_configs: Optional[Dict[str, Any]] = None,
    check_parsed_response_not_none: bool = True,
    return_json: bool = True,
    result_parsing_func: Optional[Callable] = None,
) -> Dict[str, Any]:
    """Route a prompt + image paths to the backend selected by model_name."""
    parser = (
        result_parsing_func
        if result_parsing_func is not None
        else get_llm_parser(model_name, return_json)
    )

    if generation_configs is None:
        generation_configs = {}

    backend = _backend_for(model_name)

    if backend == "openai":
        configs = dict(generation_configs)
        system_prompt = configs.pop("system_instruction", None)
        configs.pop("temperature", None)
        content = [{"type": "text", "text": prompt}]
        for image_path in images:
            content.extend(get_openai_image_part_from_path(image_path))
        return call_openai_models_with_content(
            content=content,
            model_name=model_name,
            generation_configs=configs,
            result_parsing_func=parser,
            check_parsed_response_not_none=check_parsed_response_not_none,
            system_prompt=system_prompt,
        )

    if backend in ("anthropic", "claude_code"):
        return call_claude_with_images(
            prompt=prompt,
            images=images,
            model_name=model_name,
            generation_configs=generation_configs,
            result_parsing_func=parser,
            check_parsed_response_not_none=check_parsed_response_not_none,
        )

    return call_gemini_with_images(
        prompt=prompt,
        images=images,
        model_name=model_name,
        generation_configs=generation_configs,
        result_parsing_func=parser,
        check_parsed_response_not_none=check_parsed_response_not_none,
    )


def call_llm_with_pdf(
    pdf_path: str,
    prompt: str,
    model_name: str,
    system_instruction: Optional[str] = None,
    temperature: float = 0.7,
    check_parsed_response_not_none: bool = True,
    return_json: bool = True,
    result_parsing_func: Optional[Callable] = None,
) -> Dict[str, Any]:
    """Route a PDF + prompt to the backend selected by model_name."""
    parser = (
        result_parsing_func
        if result_parsing_func is not None
        else get_llm_parser(model_name, return_json)
    )

    backend = _backend_for(model_name)

    if backend == "openai":
        paper_text = load_paper(pdf_path, min_size=100)
        full_prompt = f"Paper Content:\n{paper_text}\n\nTask:\n{prompt}"
        return call_openai_models_with_text_prompt(
            prompt=full_prompt,
            model_name=model_name,
            generation_configs={},
            result_parsing_func=parser,
            check_parsed_response_not_none=check_parsed_response_not_none,
            system_prompt=system_instruction,
        )

    if backend in ("anthropic", "claude_code"):
        generation_configs: Dict[str, Any] = {"temperature": temperature}
        if system_instruction:
            generation_configs["system_instruction"] = system_instruction
        return call_claude_with_pdf(
            pdf_path=pdf_path,
            prompt=prompt,
            model_name=model_name,
            generation_configs=generation_configs,
            result_parsing_func=parser,
            check_parsed_response_not_none=check_parsed_response_not_none,
        )

    # gemini: pass raw PDF bytes
    try:
        from google.genai import types  # type: ignore
    except ImportError as exc:
        raise ImportError("google-genai is required for Gemini PDF calls.") from exc

    with open(pdf_path, "rb") as f:
        pdf_bytes = f.read()

    contents = [
        types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"),
        types.Part.from_text(text=prompt),
    ]
    generation_configs = {"temperature": temperature}
    if system_instruction is not None:
        generation_configs["system_instruction"] = system_instruction

    return call_gemini_with_contents(
        contents=contents,
        model_name=model_name,
        generation_configs=generation_configs,
        result_parsing_func=parser,
        check_parsed_response_not_none=check_parsed_response_not_none,
    )


# ==========================================
# NEUTRAL MULTI-PART ROUTER
# ==========================================
#
# Neutral content block format (Anthropic API shape, converted per backend):
#   str                           → text part
#   {"type": "text", "text": str}
#   {"type": "image",    "source": {"type": "base64", "media_type": str, "data": str}}
#   {"type": "image",    "source": {"type": "path",   "path": str}}
#   {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": str}}
#   {"type": "document", "source": {"type": "path",   "path": str}}


def _to_gemini_parts(contents: List[Any]) -> list:
    """Convert neutral content blocks to google.genai types.Part objects."""
    from google.genai import types as gtypes  # type: ignore

    parts = []
    for c in contents:
        if isinstance(c, str):
            parts.append(gtypes.Part.from_text(text=c))
            continue
        btype = c.get("type", "text")
        if btype == "text":
            parts.append(gtypes.Part.from_text(text=c["text"]))
        elif btype == "image":
            src = c["source"]
            if src["type"] == "base64":
                data = base64.b64decode(src["data"])
                parts.append(gtypes.Part.from_bytes(data=data, mime_type=src["media_type"]))
            elif src["type"] == "path":
                with open(src["path"], "rb") as fh:
                    data = fh.read()
                ext = src["path"].rsplit(".", 1)[-1].lower()
                mime = "image/png" if ext == "png" else "image/jpeg"
                parts.append(gtypes.Part.from_bytes(data=data, mime_type=mime))
        elif btype == "document":
            src = c["source"]
            if src["type"] == "base64":
                data = base64.b64decode(src["data"])
            elif src["type"] == "path":
                with open(src["path"], "rb") as fh:
                    data = fh.read()
            else:
                continue
            parts.append(gtypes.Part.from_bytes(data=data, mime_type="application/pdf"))
    return parts


def _to_openai_content(contents: List[Any]) -> list:
    """Convert neutral content blocks to OpenAI message content list."""
    result = []
    for c in contents:
        if isinstance(c, str):
            result.append({"type": "text", "text": c})
            continue
        btype = c.get("type", "text")
        if btype == "text":
            result.append({"type": "text", "text": c["text"]})
        elif btype == "image":
            src = c["source"]
            if src["type"] == "base64":
                result.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:{src['media_type']};base64,{src['data']}"},
                })
            elif src["type"] == "path":
                with open(src["path"], "rb") as fh:
                    b64 = base64.b64encode(fh.read()).decode("utf-8")
                result.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                })
        elif btype == "document":
            # OpenAI doesn't support PDF natively; extract text as fallback
            src = c["source"]
            if src["type"] == "path":
                text = load_paper(src["path"], min_size=100)
            else:
                import tempfile, os
                with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                    tmp.write(base64.b64decode(src["data"]))
                    tmp_path = tmp.name
                text = load_paper(tmp_path, min_size=100)
                os.unlink(tmp_path)
            result.append({"type": "text", "text": f"[Document text]\n{text}"})
    return result


def call_llm_with_contents(
    contents: List[Any],
    model_name: str,
    generation_configs: Optional[Dict[str, Any]] = None,
    check_parsed_response_not_none: bool = True,
    return_json: bool = True,
    result_parsing_func: Optional[Callable] = None,
) -> Dict[str, Any]:
    """
    Backend-neutral multi-part call. ``contents`` uses the neutral format
    described above.  Gemini paths receive converted types.Part lists;
    Claude paths receive the neutral dicts directly.
    """
    parser = (
        result_parsing_func
        if result_parsing_func is not None
        else get_llm_parser(model_name, return_json)
    )
    if generation_configs is None:
        generation_configs = {}

    backend = _backend_for(model_name)

    if backend in ("anthropic", "claude_code"):
        # Normalize plain strings to text dicts
        normalized = [
            {"type": "text", "text": c} if isinstance(c, str) else c
            for c in contents
        ]
        return call_claude_with_contents(
            contents=normalized,
            model_name=model_name,
            generation_configs=generation_configs,
            result_parsing_func=parser,
            check_parsed_response_not_none=check_parsed_response_not_none,
        )

    if backend == "openai":
        oa_content = _to_openai_content(contents)
        configs = dict(generation_configs)
        system_prompt = configs.pop("system_instruction", None)
        configs.pop("temperature", None)
        return call_openai_models_with_content(
            content=oa_content,
            model_name=model_name,
            generation_configs=configs,
            result_parsing_func=parser,
            check_parsed_response_not_none=check_parsed_response_not_none,
            system_prompt=system_prompt,
        )

    # gemini (default)
    gemini_parts = _to_gemini_parts(contents)
    return call_gemini_with_contents(
        contents=gemini_parts,
        model_name=model_name,
        generation_configs=generation_configs,
        result_parsing_func=parser,
        check_parsed_response_not_none=check_parsed_response_not_none,
    )


def _get_fast_model(model_name: str) -> str:
    """Returns a faster/cheaper model in the same backend family."""
    backend = _backend_for(model_name)
    if backend == "claude_code":
        return "claude-code:haiku"
    if backend == "anthropic":
        return "claude-haiku-5-5"
    if backend == "openai":
        return "gpt-4o-mini"
    return "gemini-3-flash-preview"


def call_llm_with_tools(
    prompt: str,
    model_name: str,
    generation_configs: Optional[Dict[str, Any]] = None,
    check_parsed_response_not_none: bool = True,
    result_parsing_func: Optional[Callable] = None,
    web_search: bool = False,
) -> Dict[str, Any]:
    """
    Call a model with tool access. Currently supports web_search=True for
    literature discovery. Backend-specific tool wiring is handled internally.
    """
    if generation_configs is None:
        generation_configs = {}

    parser = (
        result_parsing_func
        if result_parsing_func is not None
        else get_llm_parser(model_name, return_json=True)
    )

    backend = _backend_for(model_name)

    if backend in ("anthropic", "claude_code") and web_search:
        return _call_claude_with_web_search(
            prompt=prompt,
            model_name=model_name,
            generation_configs=generation_configs,
            result_parsing_func=parser,
            check_parsed_response_not_none=check_parsed_response_not_none,
        )

    if backend == "openai":
        # OpenAI doesn't support web search in this pipeline; fall back to plain call
        return call_llm_with_text_prompt(
            prompt=prompt,
            model_name=model_name,
            generation_configs=generation_configs,
            check_parsed_response_not_none=check_parsed_response_not_none,
            result_parsing_func=parser,
        )

    # gemini: add google_search_tool to generation_configs
    cfg = dict(generation_configs)
    if web_search:
        try:
            from google.genai import types as gtypes  # type: ignore
            google_search_tool = gtypes.Tool(google_search=gtypes.GoogleSearch())
            cfg["tools"] = [google_search_tool]
        except ImportError:
            pass  # google-genai not installed; proceed without tool
    return call_gemini_with_contents(
        contents=[prompt],
        model_name=model_name,
        generation_configs=cfg,
        result_parsing_func=parser,
        check_parsed_response_not_none=check_parsed_response_not_none,
    )


def _call_claude_with_web_search(
    prompt: str,
    model_name: str,
    generation_configs: Optional[Dict[str, Any]] = None,
    result_parsing_func: Callable = None,
    check_parsed_response_not_none: bool = True,
    max_retries: int = 3,
) -> Dict[str, Any]:
    """
    Anthropic API: run a web-search-enabled call with multi-turn tool loop.
    Claude Code: delegate to subprocess with WebSearch+WebFetch tools.
    """
    import time

    if result_parsing_func is None:
        result_parsing_func = parse_claude_json_results

    if is_claude_code_model(model_name):
        # Claude Code subprocess — allow WebSearch and WebFetch
        contents = [{"type": "text", "text": prompt}]
        return call_claude_with_contents(
            contents=contents,
            model_name=model_name,
            generation_configs=generation_configs,
            result_parsing_func=result_parsing_func,
            check_parsed_response_not_none=check_parsed_response_not_none,
            allowed_tools=["WebSearch", "WebFetch"],
        )

    # Anthropic API — server-side web_search_20250305 tool
    from utils.claude_utils import get_anthropic_client, _map_generation_configs

    client = get_anthropic_client()
    mapped = _map_generation_configs(generation_configs)
    system = mapped.pop("system", None)
    temperature = mapped.pop("temperature", 0.4)
    max_tokens = int(mapped.pop("max_tokens", 8000))

    tools = [{"type": "web_search_20250305", "name": "web_search", "max_uses": 10}]
    messages = [{"role": "user", "content": prompt}]

    for attempt in range(max_retries):
        try:
            # Tool-use loop (web_search is server-executed; loop until end_turn)
            current_messages = list(messages)
            final_text = None
            last_response = None

            for _ in range(15):
                kwargs: Dict[str, Any] = {
                    "model": model_name,
                    "max_tokens": max_tokens,
                    "tools": tools,
                    "messages": current_messages,
                }
                if system:
                    kwargs["system"] = system
                if temperature is not None:
                    kwargs["temperature"] = float(temperature)

                last_response = client.messages.create(**kwargs)

                text_parts = [
                    b.text for b in last_response.content if hasattr(b, "text")
                ]
                tool_uses = [b for b in last_response.content if b.type == "tool_use"]

                if last_response.stop_reason == "end_turn" or not tool_uses:
                    final_text = "\n".join(text_parts)
                    break

                # Feed tool results back (server executes them; we just acknowledge)
                current_messages.append(
                    {"role": "assistant", "content": last_response.content}
                )
                tool_results = [
                    {"type": "tool_result", "tool_use_id": tu.id, "content": ""}
                    for tu in tool_uses
                ]
                current_messages.append({"role": "user", "content": tool_results})

            if final_text is None and last_response:
                final_text = "\n".join(
                    b.text for b in last_response.content if hasattr(b, "text")
                )

            raw_response = final_text or ""
            parsed_response = result_parsing_func(raw_response)

            if check_parsed_response_not_none:
                assert parsed_response is not None, (
                    f"Parsed response is None. Raw:\n{raw_response}"
                )

            return {"raw_response": raw_response, "parsed_response": parsed_response}

        except Exception as e:
            print(
                f"Warning: Claude web-search call failed on attempt {attempt+1}: {e}"
            )
            if attempt + 1 == max_retries:
                raise
            time.sleep(5 * (2**attempt))
