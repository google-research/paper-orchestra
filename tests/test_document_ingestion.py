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

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pymupdf

from utils.document_ingestion import (
    DocumentIngestionError, SourceDocument, SourcePage, ingest_pdf, local_ocr, source_chunks,
)


def make_pdf(path: Path, *, scanned: bool = False) -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((60, 80), "A controlled research study", fontsize=20)
        page.insert_text(
            (60, 120), "We compare two methods using repeated measurements.", fontsize=14,
        )
        if scanned:
            image = page.get_pixmap(dpi=150).tobytes("png")
            pdf.delete_page(0)
            page = pdf.new_page()
            page.insert_image(page.rect, stream=image)
        pdf.save(path)


class DocumentIngestionTests(unittest.TestCase):
    def test_two_columns_keep_multiline_evidence_contiguous(self):
        from methods.agents.paper_assessment_agent import validate_assessment

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "columns.pdf"
            quote = "Robots visit charging stations\nbefore their batteries are exhausted."
            with pymupdf.open() as pdf:
                page = pdf.new_page()
                page.insert_text((40, 50), "A study of energy-aware planning")
                page.insert_textbox(
                    (320, 80, 570, 160),
                    "The baseline uses fixed routes.\nIts costs are evaluated separately.",
                )
                page.insert_textbox((40, 80, 290, 160), quote)
                page.insert_text((40, 200), "Figure 1. The experimental platform.")
                pdf.save(path)
            document = ingest_pdf(path)
            chunk, = source_chunks(document)
            self.assertIn(quote, chunk.text)
            self.assertIn("Its costs are evaluated separately.", chunk.text)
            self.assertIn("Figure 1. The experimental platform.", chunk.text)
            validate_assessment({
                "summary": [{
                    "statement": "Robots recharge before exhausting their batteries.",
                    "interpretation": "reported", "qualifier": "",
                    "evidence": [{"page": 1, "quote": quote}],
                }],
                "contributions": [], "findings": [],
            }, chunk)

    def test_local_ocr_preserves_blocks_from_its_textpage(self):
        quote = "An online planner adjusts routes\nwhen energy consumption changes."
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            page.insert_textbox((40, 80, 290, 160), quote)
            page.insert_textbox(
                (320, 80, 570, 160), "A different column reports\nsimulation measurements.",
            )
            textpage = page.get_textpage()
            with patch.object(pymupdf.Page, "get_textpage_ocr", return_value=textpage):
                recovered = local_ocr(page)
            self.assertIn(quote, recovered)
            self.assertIn("simulation measurements.", recovered)

    def test_embedded_text_preserves_source_pages_hash_and_avoids_ocr(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paper.pdf"
            make_pdf(path)
            original = path.read_bytes()
            engine = Mock(side_effect=RuntimeError("should not run"))
            document = ingest_pdf(path, ocr_engine=engine)
            self.assertEqual(document.sha256, hashlib.sha256(original).hexdigest())
            self.assertEqual(document.pages[0].page, 1)
            self.assertIn("controlled research study", document.pages[0].embedded_text)
            self.assertEqual(path.read_bytes(), original)
            engine.assert_not_called()

    def test_image_pdf_requires_opt_in_and_records_ocr_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scan.pdf"
            make_pdf(path, scanned=True)
            engine = Mock(return_value="Recovered study text.")
            with self.assertRaises(DocumentIngestionError) as raised:
                ingest_pdf(path, ocr_engine=engine)
            self.assertEqual(raised.exception.document.pages[0].method, "unavailable")
            engine.assert_not_called()
            result = ingest_pdf(path, ocr="auto", ocr_engine=engine)
            self.assertEqual(result.pages[0].embedded_text, "")
            self.assertEqual(result.pages[0].ocr_text, "Recovered study text.")
            self.assertEqual(result.pages[0].method, "ocr")
            self.assertIn("Tesseract", result.pages[0].engine)
            self.assertTrue(result.pages[0].warnings)

    def test_requested_ocr_failure_is_explicit_and_retains_source_record(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scan.pdf"
            make_pdf(path, scanned=True)
            for engine in (Mock(side_effect=RuntimeError("missing tessdata")), Mock(return_value="")):
                with self.subTest(engine=engine), self.assertRaises(DocumentIngestionError) as raised:
                    ingest_pdf(path, ocr="auto", ocr_engine=engine)
                self.assertTrue(raised.exception.document.errors)
                self.assertEqual(len(raised.exception.document.pages), 1)

    def test_blank_page_is_not_assumed_to_need_ocr(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "blank.pdf"
            with pymupdf.open() as pdf:
                pdf.new_page()
                pdf.save(path)
            engine = Mock()
            with self.assertRaises(DocumentIngestionError):
                ingest_pdf(path, ocr="auto", ocr_engine=engine)
            engine.assert_not_called()

    def test_explicit_ocr_can_recover_an_embedded_extraction_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paper.pdf"
            make_pdf(path)
            with patch.object(pymupdf.Page, "get_text", side_effect=RuntimeError("broken encoding")):
                document = ingest_pdf(path, ocr="auto", ocr_engine=Mock(return_value="Recovered text"))
                self.assertEqual(document.pages[0].method, "ocr")
                self.assertFalse(document.errors)
                with self.assertRaises(DocumentIngestionError):
                    ingest_pdf(path)

    def test_mixed_pages_recover_large_scanned_region_even_with_embedded_header(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            native, scan, mixed = root / "native.pdf", root / "scan.pdf", root / "mixed.pdf"
            make_pdf(native)
            make_pdf(scan, scanned=True)
            with pymupdf.open(native) as pdf, pymupdf.open(scan) as scanned:
                pdf.insert_pdf(scanned)
                pdf[1].insert_textbox(
                    (60, 300, 540, 500), "An embedded accessibility header " * 8, fontsize=12,
                )
                pdf.save(mixed)
            engine = Mock(return_value="Header and recovered scanned body.")
            document = ingest_pdf(mixed, ocr="auto", ocr_engine=engine)
            self.assertEqual([page.method for page in document.pages], ["embedded", "ocr"])
            self.assertGreater(len(document.pages[1].embedded_text), 80)
            engine.assert_called_once()
            without_ocr = ingest_pdf(mixed)
            self.assertTrue(any(
                "coverage may be incomplete" in warning
                for warning in without_ocr.pages[1].warnings
            ))

    def test_chunk_ranges_cover_each_readable_character_without_truncation(self):
        document = SourceDocument("paper.pdf", "hash", [
            SourcePage(1, "abcde " * 10), SourcePage(2, ""),
            SourcePage(3, "", ocr_text="Recognized text", method="ocr"),
        ])
        chunks = source_chunks(document, 13)
        for page in (document.pages[0], document.pages[2]):
            selected = [chunk for chunk in chunks if chunk.page == page.page]
            self.assertEqual("".join(chunk.text for chunk in selected), page.text)
            self.assertTrue(all(chunk.end - chunk.start <= 13 for chunk in selected))
        self.assertEqual(chunks[-1].method, "ocr")
        with self.assertRaises(ValueError):
            source_chunks(document, 0)
        long_page = SourceDocument("paper.pdf", "hash", [SourcePage(1, "x" * 16001)])
        self.assertEqual([len(chunk.text) for chunk in source_chunks(long_page)], [8000, 8000, 1])

    def test_corrupt_and_encrypted_pdfs_fail_explicitly(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.pdf"
            path.write_bytes(b"not a PDF")
            with self.assertRaises(DocumentIngestionError):
                ingest_pdf(path)
            with pymupdf.open() as pdf:
                pdf.new_page().insert_text((60, 80), "Private research")
                pdf.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="example")
            with self.assertRaisesRegex(DocumentIngestionError, "encrypted"):
                ingest_pdf(path)

    def test_later_page_load_failure_retains_previously_extracted_text(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paper.pdf"
            with pymupdf.open() as pdf:
                pdf.new_page().insert_text((60, 80), "Previously extracted evidence.")
                pdf.new_page()
                pdf.save(path)
            original = pymupdf.Document.__getitem__

            def load_page(document, index):
                if index == 1:
                    raise RuntimeError("unreadable page")
                return original(document, index)

            with patch.object(pymupdf.Document, "__getitem__", new=load_page):
                with self.assertRaises(DocumentIngestionError) as raised:
                    ingest_pdf(path)
            document = raised.exception.document
            self.assertIn("Previously extracted evidence", document.pages[0].embedded_text)
            self.assertEqual(document.pages[1].method, "unavailable")
            self.assertTrue(document.errors)


if __name__ == "__main__":
    unittest.main()
