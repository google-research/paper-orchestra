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

"""Explicit provider adapters for the next-generation writing pipeline.

The existing model-name-based wrapper remains unchanged until callers migrate.
"""

import asyncio
import base64
import json
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx
import openai
from google.genai import errors as gemini_errors
from google.genai import types

from utils.gemini_utils import get_genai_client, parse_gemini_json_results
from utils.openai_utils import get_openai_client

Provider = Literal["gemini", "openai", "copilot"]
OutputMode = Literal["text", "json", "latex", "json_latex"]
FusionTier = Literal["standard", "high", "max"]


class BackendError(Exception):
    """A provider request could not be completed."""


class ConfigurationError(BackendError):
    pass


class UnsupportedCapabilityError(BackendError):
    pass


class AuthenticationError(BackendError):
    pass


class ProviderError(BackendError):
    pass


class ProviderTimeoutError(ProviderError):
    pass


class InvalidOutputError(BackendError):
    pass


@dataclass(frozen=True)
class TextInput:
    text: str


@dataclass(frozen=True)
class MediaInput:
    data: bytes
    mime_type: str


@dataclass(frozen=True)
class LLMRequest:
    provider: Provider
    model: str
    inputs: tuple[TextInput | MediaInput, ...]
    system_instruction: str | None = None
    output_mode: OutputMode = "text"
    generation_options: dict[str, Any] = field(default_factory=dict)
    fusion_tier: FusionTier | None = None
    timeout: float = 60.0
    max_attempts: int = 1


@dataclass(frozen=True)
class LLMResponse:
    raw_text: str
    output: Any
    provider: Provider
    requested_model: str
    actual_model: str | None = None
    fusion_source_model: str | None = None
    output_tokens: int | None = None


def _validate(request: LLMRequest) -> None:
    if request.provider not in ("gemini", "openai", "copilot"):
        raise ConfigurationError("Unknown LLM provider.")
    if not isinstance(request.model, str) or not request.model.strip():
        raise ConfigurationError("An explicit model is required.")
    if not request.inputs or any(
        not isinstance(item, (TextInput, MediaInput)) for item in request.inputs
    ):
        raise ConfigurationError("At least one valid input is required.")
    for item in request.inputs:
        if isinstance(item, TextInput) and not isinstance(item.text, str):
            raise ConfigurationError("Text input must be a string.")
        if isinstance(item, MediaInput) and (
            not isinstance(item.data, bytes) or not item.data
            or not isinstance(item.mime_type, str) or not item.mime_type
        ):
            raise ConfigurationError("Media input must contain bytes and a MIME type.")
    if request.system_instruction is not None and not isinstance(request.system_instruction, str):
        raise ConfigurationError("The system instruction must be a string.")
    if request.output_mode not in ("text", "json", "latex", "json_latex"):
        raise ConfigurationError("Unknown output mode.")
    if (
        not isinstance(request.timeout, (float, int))
        or not math.isfinite(request.timeout)
        or request.timeout <= 0
        or not isinstance(request.max_attempts, int)
        or isinstance(request.max_attempts, bool)
        or request.max_attempts < 1
    ):
        raise ConfigurationError("Timeout and maximum attempts must be positive.")
    if not isinstance(request.generation_options, dict):
        raise ConfigurationError("Generation options must be a dictionary.")
    if request.fusion_tier is not None and (
        request.provider != "copilot" or request.model != "fusion"
        or request.fusion_tier not in ("standard", "high", "max")
    ):
        raise ConfigurationError("Fusion tiers apply only to the Copilot fusion model.")


def _parse(text: str, mode: OutputMode) -> Any:
    if not isinstance(text, str) or not text.strip():
        raise InvalidOutputError("The provider returned an empty response.")
    if mode == "text":
        return text
    if mode == "json":
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = parse_gemini_json_results(text)
            if parsed is None:
                raise InvalidOutputError("The provider returned invalid JSON.") from None
        try:
            json.dumps(parsed, allow_nan=False)
        except ValueError:
            raise InvalidOutputError("The response contains non-finite JSON numbers.") from None
        return parsed
    latex = re.search(r"```latex\s*(.*?)\s*```", text, re.DOTALL)
    if mode == "latex":
        if latex and not latex.group(1).strip():
            raise InvalidOutputError("The provider returned an empty LaTeX block.")
        return latex.group(1) if latex else text
    worklog = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
    if not worklog or not latex or not latex.group(1).strip():
        raise InvalidOutputError("The response must include JSON and LaTeX blocks.")
    try:
        parsed = json.loads(worklog.group(1))
        json.dumps(parsed, allow_nan=False)
    except ValueError:
        raise InvalidOutputError("The response contains an invalid JSON worklog.") from None
    return {"json": parsed, "latex": latex.group(1)}


def _response(request: LLMRequest, text: str, **metadata: Any) -> LLMResponse:
    return LLMResponse(
        raw_text=text,
        output=_parse(text, request.output_mode),
        provider=request.provider,
        requested_model=request.model,
        **metadata,
    )


def _gemini(request: LLMRequest) -> LLMResponse:
    contents = []
    for item in request.inputs:
        if isinstance(item, TextInput):
            contents.append(types.Part.from_text(text=item.text))
        else:
            if not (item.mime_type.startswith("image/") or item.mime_type == "application/pdf"):
                raise UnsupportedCapabilityError("Gemini adapter supports images and PDF media.")
            contents.append(types.Part.from_bytes(data=item.data, mime_type=item.mime_type))
    options = dict(request.generation_options)
    if any(key in options for key in ("system_instruction", "systemInstruction",
                                       "http_options", "httpOptions", "tools", "tool_config",
                                       "toolConfig")):
        raise ConfigurationError("System instructions, transport and tools use request fields.")
    if request.system_instruction is not None:
        options["system_instruction"] = request.system_instruction
    options["http_options"] = types.HttpOptions(
        timeout=max(1, int(request.timeout * 1000)),
        retry_options=types.HttpRetryOptions(attempts=1),
    )
    try:
        config = types.GenerateContentConfig(**options)
    except (TypeError, ValueError):
        raise ConfigurationError("Invalid Gemini generation options.") from None
    try:
        client = get_genai_client()
    except ValueError:
        raise AuthenticationError("Gemini credentials are not configured.") from None
    for attempt in range(request.max_attempts):
        try:
            result = client.models.generate_content(
                model=request.model, contents=contents, config=config
            )
            if not result.candidates or result.candidates[0].finish_reason != types.FinishReason.STOP:
                raise InvalidOutputError("Gemini did not complete the response normally.")
            usage = result.usage_metadata
            return _response(
                request, result.text, actual_model=result.model_version,
                output_tokens=usage.candidates_token_count if usage else None,
            )
        except gemini_errors.APIError as exc:
            if exc.code in (401, 403):
                raise AuthenticationError("Gemini authentication or access failed.") from None
            if exc.code in (408, 429, 500, 502, 503, 504) and attempt + 1 < request.max_attempts:
                time.sleep(min(2 ** attempt, 8))
                continue
            if exc.code == 408:
                raise ProviderTimeoutError("Gemini request timed out (HTTP 408).") from None
            raise ProviderError(f"Gemini request failed (HTTP {exc.code}).") from None
        except (TimeoutError, ConnectionError, httpx.TransportError) as exc:
            if attempt + 1 == request.max_attempts:
                if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
                    raise ProviderTimeoutError("Gemini request timed out.") from None
                raise ProviderError("Gemini connection failed.") from None
            time.sleep(min(2 ** attempt, 8))
        except BackendError:
            raise
        except Exception as exc:
            raise ProviderError(f"Gemini request failed ({type(exc).__name__}).") from None
    raise ProviderError("Gemini request attempts exhausted.")


def _openai(request: LLMRequest) -> LLMResponse:
    content = []
    for item in request.inputs:
        if isinstance(item, TextInput):
            content.append({"type": "text", "text": item.text})
        elif item.mime_type.startswith("image/"):
            encoded = base64.b64encode(item.data).decode("ascii")
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:{item.mime_type};base64,{encoded}"},
            })
        else:
            raise UnsupportedCapabilityError(
                "OpenAI adapter supports images, not native PDF or other media."
            )
    options = dict(request.generation_options)
    if any(key in options for key in ("model", "messages", "timeout", "tools", "tool_choice",
                                       "functions", "function_call")):
        raise ConfigurationError("Model, messages, and timeout use request fields.")
    messages = []
    if request.system_instruction is not None:
        role = "developer" if request.model.startswith(("o1", "o3")) else "system"
        messages.append({"role": role, "content": request.system_instruction})
    messages.append({"role": "user", "content": content})
    try:
        client = get_openai_client().with_options(max_retries=0)
    except ValueError:
        raise AuthenticationError("OpenAI credentials are not configured.") from None
    for attempt in range(request.max_attempts):
        try:
            result = client.chat.completions.create(
                model=request.model, messages=messages, timeout=request.timeout, **options
            )
            if not result.choices:
                raise InvalidOutputError("OpenAI returned no choices.")
            if result.choices[0].finish_reason != "stop":
                raise InvalidOutputError("OpenAI did not complete the response normally.")
            return _response(
                request, result.choices[0].message.content, actual_model=result.model,
                output_tokens=result.usage.completion_tokens if result.usage else None,
            )
        except (openai.AuthenticationError, openai.PermissionDeniedError):
            raise AuthenticationError("OpenAI authentication or access failed.") from None
        except (openai.APITimeoutError, openai.APIConnectionError,
                openai.RateLimitError, openai.InternalServerError) as exc:
            if attempt + 1 == request.max_attempts:
                if isinstance(exc, openai.APITimeoutError):
                    raise ProviderTimeoutError("OpenAI request timed out.") from None
                raise ProviderError("OpenAI request attempts exhausted.") from None
            time.sleep(min(2 ** attempt, 8))
        except openai.APIError as exc:
            raise ProviderError(f"OpenAI request failed ({type(exc).__name__}).") from None
        except BackendError:
            raise
        except Exception as exc:
            raise ProviderError(f"OpenAI request failed ({type(exc).__name__}).") from None
    raise ProviderError("OpenAI request attempts exhausted.")


def _copilot_error(status: int | None, *codes: str | None) -> BackendError | None:
    if status in (401, 403) or any(code in ("unauthorized", "access_denied") for code in codes):
        return AuthenticationError("Copilot authentication or access failed.")
    if status == 404 or any(
        code in ("model_not_found", "unknown_model", "model_unavailable") for code in codes
    ):
        return ConfigurationError("The Copilot model or requested resource was not found.")
    if status == 402 or any(code in ("insufficient_quota", "quota_exceeded") for code in codes):
        return ProviderError("Copilot billing or quota limits prevented the request.")
    if status == 429 or any(code in ("rate_limited", "rate_limit_exceeded") for code in codes):
        return ProviderError("Copilot rate limit exceeded; retry later.")
    if status is not None and 400 <= status <= 599:
        return ProviderError(f"Copilot request failed (HTTP {status}).")
    return None


def _copilot_rpc_error(data: Any) -> BackendError | None:
    if not isinstance(data, dict):
        return None
    status = data.get("statusCode")
    code = data.get("errorCode")
    provider_code = data.get("providerErrorCode")
    return _copilot_error(
        status if type(status) is int else None,
        code if isinstance(code, str) else None,
        provider_code if isinstance(provider_code, str) else None,
    )


async def _copilot(request: LLMRequest) -> LLMResponse:
    extensions = {
        "image/png": "png", "image/jpeg": "jpg",
        "image/gif": "gif", "image/webp": "webp",
    }
    if any(
        isinstance(item, MediaInput) and item.mime_type not in extensions
        for item in request.inputs
    ):
        raise UnsupportedCapabilityError("Copilot supports only raster image attachments.")
    if request.generation_options:
        raise UnsupportedCapabilityError("Copilot generation options are not supported.")

    from copilot import CopilotClient, JsonRpcError
    from copilot.session import Attachment
    from copilot._generated.rpc import PermissionDecisionDeniedNoApprovalRuleAndCouldNotRequestFromUser
    from copilot.session_events import SessionErrorData

    async def deny_permission(_request: Any, _invocation: Any) -> Any:
        return PermissionDecisionDeniedNoApprovalRuleAndCouldNotRequestFromUser()

    async def call() -> LLMResponse:
        client = CopilotClient(mode="coding-agent", observability={"log_level": "none"})
        try:
            await client.start()
            auth = await client.get_auth_status()
            if not auth.is_authenticated:
                raise AuthenticationError("Copilot is not authenticated.")
            if any(isinstance(item, MediaInput) for item in request.inputs):
                models = await client.list_models()
                selected = next((model for model in models if model.id == request.model), None)
                if selected and selected.capabilities.supports and selected.capabilities.supports.vision is False:
                    raise UnsupportedCapabilityError("The selected Copilot model does not support image input.")
            options: dict[str, Any] = {
                "model": request.model,
                "tools": {"available_tools": []},
                "permissions": {"on_request": deny_permission},
                "enable_config_discovery": False,
                "instructions": {"skip_custom_instructions": True, "on_demand_discovery": False},
                "skills": {"enabled": False},
                "mcp": {"servers": {}, "enable_apps": False},
                "hooks": {"enable_repository_hooks": False, "enable_host_hooks": False},
                "git": {"enable_host_git_operations": False},
                "extensions": {"enabled": False},
                "system_message": {
                    "mode": "replace", "content": request.system_instruction or ""
                },
                "state": {
                    "memory": {"enabled": False}, "enable_cross_session_store": False,
                    "skip_embedding_retrieval": True,
                },
                "github": {"telemetry_enabled": False},
            }
            if request.fusion_tier is not None:
                options["github"]["capi"] = {"fusion_tier": request.fusion_tier}
            async with await client.create_session(**options) as session:
                parts = []
                attachments: list[Attachment] = []
                for item in request.inputs:
                    if isinstance(item, TextInput):
                        parts.append(item.text)
                    else:
                        name = f"input-{len(attachments) + 1}.{extensions[item.mime_type]}"
                        attachments.append({
                            "type": "blob",
                            "data": base64.b64encode(item.data).decode("ascii"),
                            "mimeType": item.mime_type,
                            "displayName": name,
                        })
                        parts.append(f"\n[Attached image: {name}]\n")
                text = "".join(parts)
                session_error = None

                def observe(event: Any) -> None:
                    nonlocal session_error
                    if not event.agent_id and isinstance(event.data, SessionErrorData):
                        session_error = _copilot_error(
                            event.data.status_code,
                            event.data.error_code,
                            event.data.provider_error_code,
                        )

                unsubscribe = session.on(observe)
                try:
                    if attachments:
                        event = await session.send_and_wait(
                            text, attachments=attachments, timeout=request.timeout
                        )
                    else:
                        event = await session.send_and_wait(text, timeout=request.timeout)
                except JsonRpcError as exc:
                    classified = _copilot_rpc_error(exc.data)
                    if classified:
                        raise classified from None
                    if session_error:
                        raise session_error from None
                    raise
                except Exception:
                    if session_error:
                        raise session_error from None
                    raise
                finally:
                    unsubscribe()
                if event is None or not hasattr(event.data, "content"):
                    raise InvalidOutputError("Copilot returned no assistant message.")
                data = event.data
                fusion = getattr(data, "fusion", None)
                return _response(
                    request, data.content, actual_model=getattr(data, "model", None),
                    fusion_source_model=getattr(fusion, "source_model", None),
                    output_tokens=getattr(data, "output_tokens", None),
                )
        finally:
            await client.stop()

    for attempt in range(request.max_attempts):
        try:
            return await asyncio.wait_for(call(), timeout=request.timeout)
        except TimeoutError:
            if attempt + 1 == request.max_attempts:
                raise ProviderTimeoutError("Copilot request timed out.") from None
            await asyncio.sleep(min(2 ** attempt, 8))
        except BackendError:
            raise
        except JsonRpcError as exc:
            classified = _copilot_rpc_error(exc.data)
            if classified:
                raise classified from None
            raise ProviderError(
                "Copilot request failed (JsonRpcError). "
                "Check runtime, model availability and permissions."
            ) from None
        except Exception as exc:
            raise ProviderError(
                f"Copilot request failed ({type(exc).__name__}). "
                "Check runtime, model availability and permissions."
            ) from None
    raise ProviderError("Copilot request attempts exhausted.")


async def generate_async(request: LLMRequest) -> LLMResponse:
    """Run an explicit-provider request from an asynchronous caller."""
    _validate(request)
    if request.provider == "copilot":
        return await _copilot(request)
    call = _gemini if request.provider == "gemini" else _openai
    return await asyncio.to_thread(call, request)


def generate(request: LLMRequest) -> LLMResponse:
    """Run a request synchronously; async callers must await generate_async."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(generate_async(request))
    raise ConfigurationError("Use generate_async inside a running event loop.")


def generate_image(request: LLMRequest, *, aspect_ratio: str = "16:9") -> bytes:
    """Generate an image using a provider with explicit image-generation support."""
    _validate(request)
    if request.provider != "gemini":
        raise UnsupportedCapabilityError(
            "Image generation is currently supported only by Gemini."
        )
    if len(request.inputs) != 1 or not isinstance(request.inputs[0], TextInput):
        raise UnsupportedCapabilityError("Image generation requires one text input.")
    if request.output_mode != "text" or request.fusion_tier is not None:
        raise ConfigurationError("Invalid image-generation request.")
    if any(key in request.generation_options for key in (
        "system_instruction", "systemInstruction", "http_options", "httpOptions",
        "tools", "tool_config", "toolConfig", "response_modalities", "responseModalities",
        "image_config", "imageConfig",
    )):
        raise ConfigurationError("Unsupported image-generation options.")
    from utils.gemini_utils import generate_image_with_gemini

    options = {
        **request.generation_options,
        "http_options": types.HttpOptions(
            timeout=max(1, int(request.timeout * 1000)),
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
        **({"system_instruction": request.system_instruction}
           if request.system_instruction else {}),
    }
    try:
        types.GenerateContentConfig(
            **options, response_modalities=["IMAGE"],
            image_config=types.ImageConfig(aspect_ratio=aspect_ratio, image_size="1k"),
        )
    except (TypeError, ValueError):
        raise ConfigurationError("Invalid Gemini image-generation options.") from None
    for attempt in range(request.max_attempts):
        try:
            image = generate_image_with_gemini(
                model_name=request.model, prompt=request.inputs[0].text,
                aspect_ratio=aspect_ratio, generation_configs=options,
                max_retries=1, safe_errors=True,
            )
            if not image:
                raise InvalidOutputError("Gemini did not generate an image.")
            try:
                return base64.b64decode(image, validate=True)
            except ValueError:
                raise InvalidOutputError("Gemini returned invalid image data.") from None
        except gemini_errors.APIError as exc:
            if exc.code in (401, 403):
                raise AuthenticationError("Gemini authentication or access failed.") from None
            if exc.code in (408, 429, 500, 502, 503, 504) and attempt + 1 < request.max_attempts:
                time.sleep(min(2 ** attempt, 8))
                continue
            if exc.code == 408:
                raise ProviderTimeoutError("Gemini image request timed out (HTTP 408).") from None
            raise ProviderError(f"Gemini image request failed (HTTP {exc.code}).") from None
        except (TimeoutError, ConnectionError, httpx.TransportError) as exc:
            if attempt + 1 == request.max_attempts:
                if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
                    raise ProviderTimeoutError("Gemini image request timed out.") from None
                raise ProviderError("Gemini image connection failed.") from None
            time.sleep(min(2 ** attempt, 8))
        except ValueError:
            raise AuthenticationError("Gemini credentials are not configured.") from None
        except BackendError:
            raise
        except Exception as exc:
            raise ProviderError(f"Gemini image generation failed ({type(exc).__name__}).") from None
    raise ProviderError("Gemini image request attempts exhausted.")
