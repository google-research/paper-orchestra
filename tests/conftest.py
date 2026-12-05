# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Conftest: install all stubs BEFORE any test module is collected.

This lets the router and CLI modules be imported without requiring the full
third-party dependency tree (OpenAI, Gemini SDK, cv2, pymupdf, etc.).
"""

import sys
import types as _t


def _stub(name, **attrs):
    """Return (creating if necessary) a sys.modules stub for `name`."""
    if name not in sys.modules:
        m = _t.ModuleType(name)
        sys.modules[name] = m
    else:
        m = sys.modules[name]
    for k, v in attrs.items():
        setattr(m, k, v)
    return m


# ── google.genai ──────────────────────────────────────────────────────────────
_google = _stub("google")


class _FakePart:
    @staticmethod
    def from_text(text):
        return {"k": "text", "text": text}

    @staticmethod
    def from_bytes(data, mime_type):
        return {"k": "bytes", "mime": mime_type, "len": len(data)}


class _FakeGtypes:
    Part = _FakePart

    class Tool:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class GoogleSearch:
        pass


_genai = _stub("google.genai")
_genai.types = _FakeGtypes
_google.genai = _genai

# ── anthropic ────────────────────────────────────────────────────────────────
_anthropic = _stub("anthropic")
_anthropic.Anthropic = type("Anthropic", (), {"__init__": lambda s, **kw: None})

# ── openai ───────────────────────────────────────────────────────────────────
_openai = _stub("openai")
_openai.OpenAI = type("OpenAI", (), {"__init__": lambda s, **kw: None})

# ── cv2 / PIL ─────────────────────────────────────────────────────────────────
_stub("cv2")
_pil = _stub("PIL")
_pil.Image = _stub("PIL.Image")

# ── sklearn ───────────────────────────────────────────────────────────────────
_sk = _stub("sklearn")
_sk_m = _stub("sklearn.metrics")
_sk_m.cosine_similarity = lambda a, b: [[1.0]]
_sk.metrics = _sk_m

# ── pymupdf / pymupdf4llm ────────────────────────────────────────────────────
class _FakePage:
    def get_text(self):
        return "[fake page text]" * 10  # > 100 chars to pass min_size check

class _FakeDoc(list):
    def __init__(self, path):
        super().__init__([_FakePage()])
    def __getitem__(self, key):
        if isinstance(key, slice):
            return list.__getitem__(self, key)
        return list.__getitem__(self, key)

_pymupdf = _stub("pymupdf")
_pymupdf.open = _FakeDoc
_stub("pymupdf4llm")

# ── pypdf ─────────────────────────────────────────────────────────────────────
class _FakePdfReader:
    def __init__(self, *a, **kw):
        self.pages = [type("P", (), {"extract_text": lambda s: "[fake]"})()]

_pypdf = _stub("pypdf")
_pypdf.PdfReader = _FakePdfReader

# ── json_repair ───────────────────────────────────────────────────────────────
_jr = _stub("json_repair")
_jr.loads = lambda x: {}

# ── numpy ─────────────────────────────────────────────────────────────────────
if "numpy" not in sys.modules:
    _np = _stub("numpy")
    _np.mean = lambda x: sum(x) / len(x)
    _np.array = lambda x, **kw: x

# ── pydantic ──────────────────────────────────────────────────────────────────
_stub("pydantic").BaseModel = object

# ── matplotlib ────────────────────────────────────────────────────────────────
_stub("matplotlib")
_stub("matplotlib.pyplot")

# ── dotenv ────────────────────────────────────────────────────────────────────
_stub("dotenv").load_dotenv = lambda *a, **kw: None

# ── rich ──────────────────────────────────────────────────────────────────────
_stub("rich")
_stub("rich.console").Console = type("Console", (), {
    "__init__": lambda s, *a, **kw: None,
    "print": lambda s, *a, **kw: None,
})
_stub("rich.progress")
_stub("rich.table").Table = type("Table", (), {
    "__init__": lambda s, *a, **kw: None,
    "add_column": lambda s, *a, **kw: None,
    "add_row": lambda s, *a, **kw: None,
})

# ── tqdm ──────────────────────────────────────────────────────────────────────
_tqdm_m = _stub("tqdm")
_tqdm_m.tqdm = type("tqdm", (), {
    "__init__": lambda s, iterable=None, **kw: setattr(s, "_it", iterable),
    "__iter__": lambda s: iter(s._it or []),
})
_stub("tqdm.auto").tqdm = _tqdm_m.tqdm

# ── requests ──────────────────────────────────────────────────────────────────
if "requests" not in sys.modules:
    _req = _stub("requests")
    _req.get = lambda *a, **kw: None
    _req.post = lambda *a, **kw: None

# ── scholarly / semantic-scholar client ───────────────────────────────────────
_stub("scholarly")
_stub("semanticscholar")
_stub("semanticscholar.SemanticScholar")
