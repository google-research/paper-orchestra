"""Tests for image MIME type handling.

Run with: python -m pytest tests/
"""

import base64

import pytest

from utils import paper_banana_utils as pb
from utils.common_utils import get_image_mime_type, get_image_mime_type_from_bytes

# Only the leading signature matters: the helpers sniff magic bytes and the
# call sites forward the payload without decoding it, so synthetic
# buffers keep the suite free of binary fixtures. They are padded past
# 75 bytes because the call sites ignore images whose base64 form is
# 100 characters or less.
PAYLOAD_PADDING = bytes(200)
PNG_BYTES = bytes.fromhex("89504e470d0a1a0a") + PAYLOAD_PADDING
JPEG_BYTES = bytes.fromhex("ffd8ff") + PAYLOAD_PADDING
GIF87_BYTES = b"GIF87a" + PAYLOAD_PADDING
GIF89_BYTES = b"GIF89a" + PAYLOAD_PADDING
WEBP_BYTES = b"RIFF" + bytes(4) + b"WEBPVP8 " + PAYLOAD_PADDING
UNKNOWN_BYTES = bytes(4) + PAYLOAD_PADDING


# --------------------------------------------------------------------------
# get_image_mime_type (path based)
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "image_path,expected",
    [
        ("figure.png", "image/png"),
        ("figure.PNG", "image/png"),
        ("figure.jpg", "image/jpeg"),
        ("figure.jpeg", "image/jpeg"),
        ("figure.gif", "image/gif"),
        ("figure.webp", "image/webp"),
        ("/abs/dir/plot.jpg", "image/jpeg"),
    ],
)
def test_get_image_mime_type_from_extension(image_path, expected):
    assert get_image_mime_type(image_path) == expected


def test_get_image_mime_type_uses_caller_default():
    assert get_image_mime_type("figure.tiff") == "image/png"
    assert get_image_mime_type("figure.tiff", default="image/jpeg") == "image/jpeg"


# --------------------------------------------------------------------------
# get_image_mime_type_from_bytes (signature based)
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "image_bytes,expected",
    [
        (PNG_BYTES, "image/png"),
        (JPEG_BYTES, "image/jpeg"),
        (GIF87_BYTES, "image/gif"),
        (GIF89_BYTES, "image/gif"),
        (WEBP_BYTES, "image/webp"),
        (UNKNOWN_BYTES, "image/jpeg"),
    ],
)
def test_get_image_mime_type_from_bytes(image_bytes, expected):
    assert get_image_mime_type_from_bytes(image_bytes) == expected


def test_get_image_mime_type_from_bytes_prefers_signature_over_nothing():
    # A PNG payload is reported as PNG even though callers used to assume JPEG.
    assert get_image_mime_type_from_bytes(PNG_BYTES) == "image/png"


# --------------------------------------------------------------------------
# Call sites in paper_banana_utils
# --------------------------------------------------------------------------


class _CapturingCall:
    """Stand-in for call_gemini_with_contents that records the sent parts."""

    def __init__(self):
        self.contents = None

    def __call__(self, contents, **kwargs):
        self.contents = contents
        return {"raw_response": "", "parsed_response": "No changes needed."}


@pytest.fixture
def captured(monkeypatch):
    call = _CapturingCall()
    monkeypatch.setattr(pb, "call_gemini_with_contents", call)
    return call


def _image_parts(contents):
    return [part for part in contents if part.inline_data]


def _assert_declares(batch, mime_type, payload):
    parts = _image_parts(batch.contents)
    assert len(parts) == 1
    assert parts[0].inline_data.mime_type == mime_type
    assert parts[0].inline_data.data == payload


def test_generate_figure_caption_declares_png_for_diagram_bytes(captured):
    pb.generate_figure_caption(
        task_name="diagram",
        raw_content="context",
        description="intent",
        figure_desc="description",
        base64_image=base64.b64encode(PNG_BYTES).decode(),
    )
    _assert_declares(captured, "image/png", PNG_BYTES)


def test_generate_figure_caption_keeps_jpeg_for_plot_bytes(captured):
    pb.generate_figure_caption(
        task_name="plot",
        raw_content="context",
        description="intent",
        figure_desc="description",
        base64_image=base64.b64encode(JPEG_BYTES).decode(),
    )
    _assert_declares(captured, "image/jpeg", JPEG_BYTES)


def test_critique_and_revise_figure_declares_png_for_diagram_bytes(captured):
    pb.critique_and_revise_figure(
        task_name="diagram",
        raw_content="context",
        description="intent",
        figure_desc="description",
        base64_image=base64.b64encode(PNG_BYTES).decode(),
        round_idx=0,
    )
    _assert_declares(captured, "image/png", PNG_BYTES)


def test_predict_figure_content_declares_png_for_png_reference(
    tmp_path, monkeypatch, captured
):
    reference_dir = tmp_path / "data" / "PaperBananaBench" / "diagram"
    reference_dir.mkdir(parents=True)
    (reference_dir / "gt.png").write_bytes(PNG_BYTES)
    monkeypatch.setattr(pb, "PB_DIR", str(tmp_path))

    pb.predict_figure_content(
        task_name="diagram",
        raw_content="context",
        description="intent",
        examples=[
            {"content": "example", "visual_intent": "intent", "path_to_gt_image": "gt.png"}
        ],
    )
    _assert_declares(captured, "image/png", PNG_BYTES)


def test_predict_figure_content_keeps_jpeg_for_jpeg_reference(
    tmp_path, monkeypatch, captured
):
    reference_dir = tmp_path / "data" / "PaperBananaBench" / "plot"
    reference_dir.mkdir(parents=True)
    (reference_dir / "gt.jpg").write_bytes(JPEG_BYTES)
    monkeypatch.setattr(pb, "PB_DIR", str(tmp_path))

    pb.predict_figure_content(
        task_name="plot",
        raw_content="context",
        description="intent",
        examples=[
            {"content": "example", "visual_intent": "intent", "path_to_gt_image": "gt.jpg"}
        ],
    )
    _assert_declares(captured, "image/jpeg", JPEG_BYTES)


def test_predict_figure_content_skips_missing_reference(tmp_path, monkeypatch, captured):
    monkeypatch.setattr(pb, "PB_DIR", str(tmp_path))

    pb.predict_figure_content(
        task_name="diagram",
        raw_content="context",
        description="intent",
        examples=[
            {
                "content": "example",
                "visual_intent": "intent",
                "path_to_gt_image": "missing.png",
            }
        ],
    )
    assert _image_parts(captured.contents) == []
