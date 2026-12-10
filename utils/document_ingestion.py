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

"""Page-preserving PDF ingestion, independent of writing and model providers."""

import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Literal

import pymupdf


@dataclass
class SourcePage:
    page: int
    embedded_text: str
    ocr_text: str | None = None
    method: Literal["embedded", "ocr", "unavailable"] = "embedded"
    engine: str = "PyMuPDF"
    engine_version: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return (self.ocr_text or "") if self.method == "ocr" else self.embedded_text


@dataclass
class SourceDocument:
    path: str
    sha256: str
    pages: list[SourcePage] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    reviewed_chunks: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class SourceChunk:
    id: str
    page: int
    start: int
    end: int
    text: str
    method: str


class DocumentIngestionError(ValueError):
    def __init__(self, message: str, document: SourceDocument | None = None):
        super().__init__(message)
        self.document = document


def _block_text(page: pymupdf.Page, *, textpage: pymupdf.TextPage | None = None) -> str:
    blocks = page.get_text("blocks", textpage=textpage, sort=True)
    # Sorting plain text joins physical lines across neighboring columns.
    return "\n".join(block[4] for block in blocks if block[6] == 0)


def local_ocr(page: pymupdf.Page) -> str:
    """Use PyMuPDF's Tesseract integration; no subprocess or hosted OCR."""
    textpage = page.get_textpage_ocr(language="eng", dpi=300, full=True)
    return _block_text(page, textpage=textpage)


def ingest_pdf(
    path: str | Path,
    *,
    ocr: Literal["off", "auto"] = "off",
    ocr_engine: Callable[[pymupdf.Page], str] = local_ocr,
) -> SourceDocument:
    if ocr not in ("off", "auto"):
        raise DocumentIngestionError("OCR must be off or auto.")
    source = Path(path).resolve()
    content = source.read_bytes()
    result = SourceDocument(str(source), hashlib.sha256(content).hexdigest())
    try:
        pdf = pymupdf.open(stream=content, filetype="pdf")
    except (RuntimeError, ValueError):
        raise DocumentIngestionError("Cannot open the supplied PDF.", result) from None
    with pdf:
        if pdf.needs_pass or not pdf.is_pdf or not len(pdf):
            raise DocumentIngestionError("The PDF is encrypted, empty, or invalid.", result)
        for index in range(len(pdf)):
            record = SourcePage(index + 1, "", engine_version=str(pymupdf.VersionBind))
            result.pages.append(record)
            try:
                page = pdf[index]
            except (RuntimeError, ValueError):
                record.method = "unavailable"
                record.warnings.append("Page loading failed.")
                result.errors.append(f"Page {record.page}: page loading failed.")
                continue
            extraction_failed = False
            image_detection_failed = False
            try:
                record.embedded_text = _block_text(page)
            except (RuntimeError, ValueError):
                extraction_failed = True
                record.warnings.append("Embedded-text extraction failed.")
            try:
                images = page.get_image_info()
                has_images = bool(images)
                large_image = any(
                    (pymupdf.Rect(image["bbox"]) & page.rect).get_area()
                    >= page.rect.get_area() / 2
                    for image in images
                )
            except (RuntimeError, ValueError):
                has_images = large_image = False
                image_detection_failed = True
                record.warnings.append("Image detection failed; inspect page coverage manually.")
            text = record.embedded_text
            low_text = len(text.strip()) < 80
            broken_text = "\ufffd" in text
            if low_text:
                record.warnings.append("Low text volume; inspect the original page.")
            if has_images:
                record.warnings.append("Images are present; their scientific content is not assessed.")
            needs_recovery = extraction_failed or broken_text or large_image or (low_text and has_images)
            if low_text or needs_recovery or image_detection_failed:
                record.warnings.append("Extraction coverage may be incomplete.")
            if needs_recovery and ocr == "auto":
                try:
                    recovered = ocr_engine(page)
                except (RuntimeError, ValueError, OSError):
                    if not text.strip():
                        record.method = "unavailable"
                    record.warnings.append("Requested OCR failed; check Tesseract and English tessdata.")
                    result.errors.append(f"Page {record.page}: requested OCR failed.")
                    continue
                if not isinstance(recovered, str) or not recovered.strip():
                    if not text.strip():
                        record.method = "unavailable"
                    record.warnings.append("Requested OCR produced no text.")
                    result.errors.append(f"Page {record.page}: requested OCR produced no text.")
                    continue
                record.ocr_text = recovered
                record.method = "ocr"
                record.engine = "PyMuPDF/Tesseract"
                record.engine_version = (
                    f"PyMuPDF {pymupdf.VersionBind}; linked Tesseract version not exposed"
                )
                record.warnings.append(
                    "OCR text is unverified recognition; check quotations, numbers, and equations visually."
                )
            elif needs_recovery:
                record.warnings.append("Text recovery may require opt-in OCR (--ocr auto).")
                if extraction_failed:
                    result.errors.append(f"Page {record.page}: embedded-text extraction failed.")
            if not record.text.strip():
                record.method = "unavailable"
    if result.errors:
        raise DocumentIngestionError("PDF ingestion encountered errors; see source_pages.json.", result)
    if not any(page.text.strip() for page in result.pages):
        raise DocumentIngestionError("No readable text; inspect the PDF or enable OCR.", result)
    return result


def source_chunks(document: SourceDocument, max_characters: int = 8000) -> list[SourceChunk]:
    if max_characters < 1:
        raise ValueError("Chunk size must be positive.")
    chunks = []
    for page in document.pages:
        for start in range(0, len(page.text), max_characters):
            text = page.text[start:start + max_characters]
            if text.strip():
                chunks.append(SourceChunk(
                    f"P{page.page}:{start}-{start + len(text)}",
                    page.page, start, start + len(text), text, page.method,
                ))
    return chunks
