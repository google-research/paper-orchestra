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

"""Render PDF pages for image-capable writing providers."""

from pathlib import Path

import pymupdf

from utils.llm_adapters import MediaInput, UnsupportedCapabilityError


def render_pdf_pages(path: str | Path) -> tuple[MediaInput, ...]:
    with pymupdf.open(str(path)) as document:
        pages = tuple(
            MediaInput(page.get_pixmap(matrix=pymupdf.Matrix(2, 2)).tobytes("png"), "image/png")
            for page in document
        )
    if not pages:
        raise UnsupportedCapabilityError("Cannot render a PDF without pages.")
    return pages


def pdf_inputs(path: str | Path, provider: str | None) -> tuple[MediaInput, ...]:
    if provider == "gemini":
        return (MediaInput(Path(path).read_bytes(), "application/pdf"),)
    return render_pdf_pages(path)
