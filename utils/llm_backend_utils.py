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

import json
from typing import Optional, Callable, Dict, Any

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
    parse_claude_json_results,
)
from utils.pdf_utils import load_paper


def identity_parse(response: str):
    return response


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
