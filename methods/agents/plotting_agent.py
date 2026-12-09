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
import json
import base64
import concurrent.futures

from utils.common_utils import load_md_file
from utils.workflow_config import WorkflowConfig
from utils.llm_adapters import ConfigurationError, ProviderError, UnsupportedCapabilityError
from utils.paper_banana_utils import (
    retrieve_few_shot_examples,
    predict_figure_content,
    style_figure_content,
    generate_figure_visuals,
    critique_and_revise_figure,
    generate_figure_caption,
    image_media_type,
)


def process_single_figure(
    fig_plan,
    raw_materials_dir,
    model_name="gemini-3.1-pro-preview",
    image_model_name="gemini-3-pro-image-preview",
    max_critic_rounds=3,
    workflow_config: WorkflowConfig | None = None,
):
    if workflow_config and workflow_config.provider not in (None, "gemini"):
        raise ConfigurationError("Plotting requires Gemini image-generation support.")
    agent_options = {"workflow_config": workflow_config} if workflow_config else {}
    print(f"Processing figure: {fig_plan.get('figure_id', 'Unknown')}")
    title = fig_plan.get("title", "")
    plot_type = fig_plan.get("plot_type", "").lower()
    data_source_str = fig_plan.get("data_source", "").lower()
    objective = fig_plan.get("objective", "")
    aspect_ratio = fig_plan.get("aspect_ratio", "16:9")

    if plot_type not in ["plot", "diagram"]:
        task_name = "plot" if "chart" in plot_type or "plot" in plot_type else "diagram"
    else:
        task_name = plot_type

    # Gather raw material
    raw_content = ""
    for filename in os.listdir(raw_materials_dir):
        if not filename.endswith(".md"):
            continue

        match = False
        filename_lower = filename.lower()
        if "idea" in data_source_str and "idea" in filename_lower:
            match = True
        if "experiment" in data_source_str and "experiment" in filename_lower:
            match = True

        if match or filename_lower in data_source_str:
            filepath = os.path.join(raw_materials_dir, filename)
            raw_content += f"\n--- {filename} ---\n"
            raw_content += load_md_file(filepath)

    if not raw_content:
        for filename in ["experimental_log.md", "idea_sparse.md"]:
            filepath = os.path.join(raw_materials_dir, filename)
            if os.path.exists(filepath):
                raw_content += f"\n--- {filename} ---\n"
                raw_content += load_md_file(filepath)

    # 1. Retrieve few-shot examples
    print(f"[{fig_plan.get('figure_id', 'Unknown')}] Retrieving few-shot examples...")
    visual_intent = f"Title: {title}\nObjective: {objective}"
    examples = retrieve_few_shot_examples(
        task_name=task_name,
        raw_content=raw_content,
        description=visual_intent,
        model_name=model_name,
        **agent_options,
    )

    # 2. Plan/Predict Content
    print(f"[{fig_plan.get('figure_id', 'Unknown')}] Planning figure content...")
    figure_desc = predict_figure_content(
        task_name=task_name,
        raw_content=raw_content,
        description=visual_intent,
        examples=examples,
        model_name=model_name,
        **agent_options,
    )

    # 3. Stylist Refinement
    print(f"[{fig_plan.get('figure_id', 'Unknown')}] Styling figure content...")
    styled_figure_desc = style_figure_content(
        task_name=task_name,
        raw_content=raw_content,
        description=visual_intent,
        figure_desc=figure_desc,
        model_name=model_name,
        **agent_options,
    )

    # 4. Initial Generation
    print(
        f"[{fig_plan.get('figure_id', 'Unknown')}] Generating initial visual with aspect ratio {aspect_ratio}..."
    )
    base64_img = generate_figure_visuals(
        task_name=task_name,
        figure_description=styled_figure_desc,
        model_name=model_name,
        image_model_name=image_model_name,
        aspect_ratio=aspect_ratio,
        **agent_options,
    )

    current_description = styled_figure_desc
    current_img = base64_img

    # 5. Critic Iteration
    critic_history = []
    for round_idx in range(max_critic_rounds):
        print(
            f"[{fig_plan.get('figure_id', 'Unknown')}] Running critic round {round_idx + 1}/{max_critic_rounds}..."
        )
        try:
            revised_desc, suggestions = critique_and_revise_figure(
                task_name=task_name,
                raw_content=raw_content,
                description=visual_intent,
                figure_desc=current_description,
                base64_image=current_img,
                round_idx=round_idx,
                model_name=model_name,
                **agent_options,
            )

            critic_history.append(
                {
                    "round": round_idx,
                    "suggestions": suggestions,
                    "revised_description": revised_desc,
                }
            )

            if suggestions.strip() == "No changes needed.":
                print(
                    f"[{fig_plan.get('figure_id', 'Unknown')}] Critic round {round_idx + 1}: No changes needed. Finishing refinement."
                )
                break

            print(
                f"[{fig_plan.get('figure_id', 'Unknown')}] Critic round {round_idx + 1}: Changes needed. Re-generating based on suggestions..."
            )
            new_img = generate_figure_visuals(
                task_name=task_name,
                figure_description=revised_desc,
                model_name=model_name,
                image_model_name=image_model_name,
                aspect_ratio=aspect_ratio,
                **agent_options,
            )

            if new_img:
                current_description = revised_desc
                current_img = new_img
            else:
                print(
                    f"[ERROR in {fig_plan.get('figure_id', 'Unknown')} Critic Round {round_idx + 1}]: "
                    "Revised figure generation failed; keeping the previous image and description."
                )
        except Exception as e:
            if workflow_config:
                raise
            print(
                f"[ERROR in {fig_plan.get('figure_id', 'Unknown')} Critic Round {round_idx + 1}]: {e}"
            )
            break

    if workflow_config and not current_img:
        raise ProviderError("Plot code did not produce an image after the available critic rounds.")

    print(f"[{fig_plan.get('figure_id', 'Unknown')}] Generating caption...")
    caption = generate_figure_caption(
        task_name=task_name,
        raw_content=raw_content,
        description=visual_intent,
        figure_desc=current_description,
        base64_image=current_img,
        model_name=model_name,
        **agent_options,
    )

    clean_description = current_description
    if "Detailed Description:" in clean_description:
        clean_description = clean_description.replace(
            "Detailed Description:", ""
        ).strip()
    if "**Detailed Description:**" in clean_description:
        clean_description = clean_description.replace(
            "**Detailed Description:**", ""
        ).strip()

    print(f"[{fig_plan.get('figure_id', 'Unknown')}] Figure processing complete.")
    return {
        "figure_id": fig_plan.get("figure_id"),
        "title": title,
        "task_name": task_name,
        "description": clean_description,
        "caption": caption,
        "aspect_ratio": aspect_ratio,
        "critic_history": critic_history,
        "base64_img": current_img,
    }


class PlottingAgent:
    def __init__(
        self,
        model_name: str = "gemini-3.1-pro-preview",
        image_model_name: str = "gemini-3-pro-image-preview",
        max_critic_rounds: int = 3,
        workflow_config: WorkflowConfig | None = None,
    ):
        if workflow_config and workflow_config.provider not in (None, "gemini"):
            raise ConfigurationError("Plotting requires Gemini image-generation support.")
        self.model_name = model_name
        self.image_model_name = image_model_name
        self.max_critic_rounds = max_critic_rounds
        self.workflow_config = workflow_config

    def run(
        self,
        outline_json_path: str,
        raw_materials_dir: str,
        output_filepath: str = None,
    ):
        with open(outline_json_path, "r", encoding="utf-8") as f:
            outline_data = json.load(f)

        plotting_plan = outline_data.get("plotting_plan", [])

        results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            futures = {
                executor.submit(
                    process_single_figure,
                    plan,
                    raw_materials_dir,
                    self.model_name,
                    self.image_model_name,
                    self.max_critic_rounds,
                    **({"workflow_config": self.workflow_config} if self.workflow_config else {}),
                ): plan
                for plan in plotting_plan
            }
            for future in concurrent.futures.as_completed(futures):
                try:
                    res = future.result()
                    results.append(res)
                except Exception as e:
                    if self.workflow_config:
                        raise
                    plan = futures[future]
                    import traceback

                    print(f"[ERROR] Failed processing {plan.get('figure_id')}: {e}")
                    traceback.print_exc()

        if output_filepath:
            output_dir = os.path.dirname(output_filepath)
            os.makedirs(output_dir, exist_ok=True)
            figures_dir = os.path.join(output_dir, "figures")
            os.makedirs(figures_dir, exist_ok=True)

            for res in results:
                if self.workflow_config and not res.get("base64_img"):
                    raise ProviderError("Plotting did not produce a figure image.")
                if res.get("base64_img"):
                    fig_id = res.get("figure_id")
                    if self.workflow_config and (
                        not isinstance(fig_id, str) or not fig_id.strip()
                        or fig_id in (".", "..") or "/" in fig_id or "\\" in fig_id
                    ):
                        raise ProviderError("Generated figure has an invalid identifier.")
                    fig_id_clean = res["figure_id"].replace(" ", "_").lower()
                    try:
                        image_data = base64.b64decode(res["base64_img"])
                        extension = "jpg"
                        if self.workflow_config:
                            image_type = image_media_type(image_data)
                            if image_type not in ("image/jpeg", "image/png"):
                                raise UnsupportedCapabilityError(
                                    "Generated figures must be JPEG or PNG for LaTeX."
                                )
                            extension = "jpg" if image_type == "image/jpeg" else "png"
                        img_path = os.path.join(figures_dir, f"{fig_id_clean}.{extension}")
                        with open(img_path, "wb") as fh:
                            fh.write(image_data)
                        print(f"Saved {img_path}")
                        res["image_path"] = f"figures/{fig_id_clean}.{extension}"
                    except Exception as e:
                        if self.workflow_config:
                            if isinstance(e, UnsupportedCapabilityError):
                                raise
                            raise ProviderError("Could not save generated figure.") from None
                        print(f"Failed to save image {fig_id_clean}: {e}")

                if "base64_img" in res:
                    del res["base64_img"]

            with open(output_filepath, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=4)

        return results
