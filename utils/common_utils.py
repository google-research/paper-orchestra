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

import datetime
import json
import os
import os.path as osp

PROVIDED_FIGURE_EXTENSIONS = (".pdf", ".png", ".jpg", ".jpeg")


def index_provided_figures(figures_dir: str) -> str:
    """Write ``figures_dir/info.json`` from the figure files present on disk.

    Used when user-supplied figures were copied into the LaTeX workspace but no
    inventory (``info.json``) exists yet, e.g. on the non-plotting path. The
    generated entries carry only the ``name`` key so the section writer composes
    captions from the materials instead of receiving a blank caption line.
    Returns the path of the inventory file, or "" when nothing was written.
    """
    figures_info_path = osp.join(figures_dir, "info.json")
    if not osp.isdir(figures_dir) or osp.exists(figures_info_path):
        return ""
    provided = sorted(
        name
        for name in os.listdir(figures_dir)
        if name.lower().endswith(PROVIDED_FIGURE_EXTENSIONS)
    )
    if not provided:
        return ""
    with open(figures_info_path, "w", encoding="utf-8") as f:
        json.dump([{"name": name} for name in provided], f, indent=4)
    return figures_info_path


def create_log_folder(
    prefix: str = "",
    date_str: str = "",
    log_dir: str = "./logs/paper_writing",
):
    now = datetime.datetime.now()
    timestamp_str = now.strftime("%Y_%m_%d_%H_%M_%S")

    log_dir_name = f"log_{timestamp_str}"
    if prefix != "":
        log_dir_name = f"{prefix}_" + log_dir_name

    if date_str == "":
        date_str = now.strftime("%Y%m%d")
    log_path = os.path.join(log_dir, date_str, log_dir_name)

    os.makedirs(log_path, exist_ok=True)

    print(f"Generated Log Directory Name: **{log_dir_name}**")
    print(f"Full Log Path: **{log_path}**")

    return log_path


def load_md_file(md_file_path: str):
    if not osp.exists(md_file_path):
        print(
            f"Error! Markdown file not found at '{md_file_path}', use empty string..."
        )
        return None

    with open(md_file_path, "r") as f:
        prompt_content = f.read()

    return prompt_content


# Map image file extensions to their MIME types.
_IMAGE_EXTENSION_MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}


def get_image_mime_type(image_path: str, default: str = "image/png") -> str:
    """Returns the MIME type for an image based on its file extension, with a customizable default type."""
    extension = osp.splitext(image_path)[1].lower()
    return _IMAGE_EXTENSION_MIME_TYPES.get(extension, default)
