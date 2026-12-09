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

"""Resolve the writing backend independently from individual model choices."""

import asyncio
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values

from utils.llm_adapters import (
    AuthenticationError, BackendError, ConfigurationError, LLMRequest, LLMResponse,
    MediaInput, OutputMode, ProviderError, ProviderTimeoutError, TextInput,
    UnsupportedCapabilityError, generate,
)


@dataclass(frozen=True)
class WorkflowConfig:
    provider: str | None
    default_model: str | None
    writer_model: str | None
    reflection_model: str | None
    agent_models: dict[str, str]
    search_provider: str
    fusion_tier: str | None

    def model_for(self, agent: str) -> str:
        stage_model = (
            self.reflection_model
            if agent in ("review", "refinement", "formatting")
            else self.writer_model
        )
        model = self.agent_models.get(agent) or stage_model or self.default_model
        if not model:
            raise ConfigurationError(
                f"An explicit model is required for {self.provider} ({agent})."
            )
        return model


def resolve_workflow_config(
    provider_override: str | None = None,
    default_model: str | None = None,
    writer_model: str | None = None,
    reflection_model: str | None = None,
    agent_models: dict[str, str] | None = None,
    search_provider: str | None = None,
    fusion_tier: str | None = None,
    dotenv_path: str | Path | None = None,
) -> WorkflowConfig:
    env_file = dotenv_path or Path(__file__).resolve().parent.parent / ".env"
    env_values = dotenv_values(env_file)
    provider = provider_override
    if provider is None:
        if "LLM_PROVIDER" in os.environ:
            provider = os.environ["LLM_PROVIDER"]
        elif "LLM_PROVIDER" in env_values:
            provider = env_values["LLM_PROVIDER"] or ""
    if provider is not None:
        provider = provider.strip().lower()
        if provider not in ("gemini", "openai", "copilot"):
            raise ConfigurationError("Unknown LLM provider.")
    if default_model is None and provider in (None, "gemini"):
        default_model = "gemini-3.1-pro-preview"
    if search_provider is not None and search_provider not in ("gemini_google", "semantic_scholar"):
        raise ConfigurationError("Unknown literature search provider.")
    if fusion_tier is not None and (
        provider != "copilot"
        or fusion_tier not in ("standard", "high", "max")
        or "fusion" not in (default_model, writer_model, reflection_model, *(agent_models or {}).values())
    ):
        raise ConfigurationError("Fusion tiers require a Copilot fusion model.")
    return WorkflowConfig(
        provider=provider,
        default_model=default_model,
        writer_model=writer_model,
        reflection_model=reflection_model,
        agent_models=agent_models or {},
        search_provider=search_provider or (
            "semantic_scholar" if provider in ("copilot", "openai") else "gemini_google"
        ),
        fusion_tier=fusion_tier,
    )


def generate_for_agent(
    config: WorkflowConfig,
    agent: str,
    inputs: tuple[TextInput | MediaInput, ...],
    output_mode: OutputMode,
    system_instruction: str | None = None,
) -> LLMResponse:
    model = config.model_for(agent)
    if config.provider == "copilot":
        provider = "copilot"
    elif config.provider == "openai":
        provider = "openai"
    elif config.provider == "gemini":
        provider = "gemini"
    else:
        provider = "openai" if any(name in model.lower() for name in ("gpt", "o1", "o3")) else "gemini"
    tier = config.fusion_tier if provider == "copilot" and model == "fusion" else None
    print(f"LLM stage={agent} provider={provider} model={model}" + (f" tier={tier}" if tier else ""))
    response = generate(LLMRequest(
        provider=provider, model=model, inputs=inputs, system_instruction=system_instruction,
        output_mode=output_mode, fusion_tier=tier, max_attempts=5,
    ))
    if response.actual_model or response.fusion_source_model:
        print(
            f"LLM stage={agent} actual_model={response.actual_model or 'unavailable'}"
            f" fusion_source_model={response.fusion_source_model or 'unavailable'}"
        )
    return response


def has_figure_files(materials_dir: str | Path) -> bool:
    figures_dir = Path(materials_dir) / "figures"
    return figures_dir.is_dir() and any(
        path.is_file() and path.suffix.lower() in (".pdf", ".png", ".jpg", ".jpeg", ".gif", ".webp")
        for path in figures_dir.rglob("*")
    )


def validate_workflow(config: WorkflowConfig, *, requires_section_images: bool = False) -> None:
    for agent in ("outline", "literature", "section", "review", "refinement", "formatting"):
        config.model_for(agent)
    if config.provider != "copilot":
        return
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        raise ConfigurationError("The synchronous workflow cannot run inside an event loop.")

    async def check() -> None:
        from copilot import CopilotClient

        client = CopilotClient(mode="coding-agent", observability={"log_level": "none"})
        try:
            await client.start()
            if not (await client.get_auth_status()).is_authenticated:
                raise AuthenticationError("Copilot is not authenticated.")
            models = {model.id: model for model in await client.list_models()}
            image_agents = {"refinement", "formatting"}
            if requires_section_images:
                image_agents.add("section")
            for name in {config.model_for(agent) for agent in image_agents}:
                selected = models.get(name)
                supports = selected.capabilities.supports if selected else None
                if supports and supports.vision is False:
                    raise UnsupportedCapabilityError(
                        f"Copilot model {name} does not support required image input."
                    )
                if not supports or supports.vision is None:
                    print(f"Copilot image capability is not advertised for model={name}.")
        finally:
            await client.stop()

    try:
        asyncio.run(asyncio.wait_for(check(), timeout=60))
    except TimeoutError:
        raise ProviderTimeoutError("Copilot capability check timed out.") from None
    except BackendError:
        raise
    except Exception as exc:
        raise ProviderError(f"Copilot capability check failed ({type(exc).__name__}).") from None
