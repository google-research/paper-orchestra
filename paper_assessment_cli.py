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

"""Assess an existing PDF without invoking the manuscript-writing pipeline."""

import argparse
import re
import sys
from datetime import date
from pathlib import Path

from methods.paper_assessor import assess_paper
from utils.literature_cache import LiteratureCache
from utils.llm_adapters import BackendError, ConfigurationError
from utils.workflow_config import resolve_workflow_config


def _read_context(path: str | None) -> str:
    if path is None:
        return ""
    with Path(path).open(encoding="utf-8") as file:
        content = file.read(32001)
    if len(content) > 32000:
        raise ValueError("Each optional context document is limited to 32000 characters.")
    return content


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Assess an existing research PDF and propose an evidence-grounded extension roadmap.",
    )
    parser.add_argument("--paper_pdf", required=True)
    parser.add_argument("--output_dir", required=True, help="A new directory; existing paths are rejected.")
    parser.add_argument("--ocr", choices=("off", "auto"), default="off",
                        help="Opt-in local English OCR; requires Tesseract English tessdata only when used.")
    parser.add_argument("--research_context", help="UTF-8 file containing optional context/goals.")
    parser.add_argument("--journal_guidelines", help="UTF-8 file; user-supplied policy, not independently verified.")
    parser.add_argument("--publication_date", help="Confirmed source publication date: YYYY-MM-DD.")
    parser.add_argument("--research_cutoff", default=date.today().strftime("%Y-%m"),
                        help="Exclusive YYYY-MM literature boundary; defaults to the current month.")
    parser.add_argument("--llm_provider", choices=("gemini", "openai", "copilot"))
    parser.add_argument("--llm_model")
    parser.add_argument("--llm_timeout", type=float)
    parser.add_argument("--llm_fusion_tier", choices=("standard", "high", "max"))
    parser.add_argument("--llm_agent_model", action="append", default=[], metavar="AGENT=MODEL",
                        help="Unique review=MODEL or literature=MODEL override; roadmap uses review.")
    parser.add_argument("--literature_search", choices=("gemini_google", "semantic_scholar", "openalex"))
    parser.add_argument("--literature_cache_dir", type=Path,
                        default=Path(__file__).resolve().parent / ".literature_cache")
    parser.add_argument("--refresh_literature_cache", action="store_true")
    args = parser.parse_args(argv)
    try:
        models = {}
        for override in args.llm_agent_model:
            role, separator, model = override.partition("=")
            if (
                not separator or role not in ("review", "literature")
                or not model.strip() or role in models
            ):
                raise ConfigurationError("Use unique review=MODEL or literature=MODEL overrides.")
            models[role] = model.strip()
        publication_date = None
        if args.publication_date is not None:
            if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", args.publication_date):
                raise ValueError("Publication date must be YYYY-MM-DD.")
            publication_date = date.fromisoformat(args.publication_date)
        config = resolve_workflow_config(
            provider_override=args.llm_provider, default_model=args.llm_model,
            agent_models=models, search_provider=args.literature_search,
            fusion_tier=args.llm_fusion_tier, timeout=args.llm_timeout,
        )
        cache = LiteratureCache(args.literature_cache_dir, refresh=args.refresh_literature_cache)
        print("PDF-derived text will be sent to the configured model provider.")
        print("Only topic queries should be sent to literature discovery; inspect sensitive inputs before use.")
        status = assess_paper(
            args.paper_pdf, args.output_dir, config=config, research_cutoff=args.research_cutoff,
            cache=cache, ocr=args.ocr, publication_date=publication_date,
            context=_read_context(args.research_context),
            journal_guidance=_read_context(args.journal_guidelines),
        )
    except (BackendError, OSError, ValueError) as exc:
        print(f"Assessment failed: {exc}", file=sys.stderr)
        return 1
    print(f"Assessment {status['status']}: {Path(args.output_dir).resolve() / 'assessment_report.md'}")
    if status["status"] == "partial":
        print("WARNING: Review coverage, roadmap evidence limits, and unresolved citations before relying on this report.",
              file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
