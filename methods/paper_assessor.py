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

"""Assessment orchestration and deterministic reports; no manuscript generation."""

import hashlib
import json
import re
from datetime import date
from pathlib import Path
from typing import Literal

from methods.agents.extension_planning_agent import ExtensionPlanningAgent, cutoff_boundary
from methods.agents.paper_assessment_agent import PaperAssessmentAgent
from utils.document_ingestion import DocumentIngestionError, SourceDocument, ingest_pdf
from utils.literature_cache import LiteratureCache
from utils.workflow_config import WorkflowConfig


def _write_json(directory: Path, filename: str, data: dict) -> None:
    target = directory / filename
    temporary = directory / (filename + ".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
    )
    temporary.replace(target)


def _text(value: str) -> str:
    return re.sub(r"([\\`*_\[\]<>#!|])", r"\\\1", value).replace("\n", " ")


def render_report(
    status: dict,
    document: SourceDocument | None,
    assessment: dict | None,
    literature: dict | None,
    unresolved: dict,
    roadmap: dict | None,
) -> str:
    lines = [
        "# Existing-paper assessment",
        "",
        f"Run status: **{status['status']}**",
        "",
        "This is an assessment and proposed research roadmap, not a journal manuscript,",
        "independent experimental verification, novelty certification, or submission approval.",
        "Matching a quotation verifies extracted-text traceability, not scientific correctness.",
        "",
        "## Stages",
        *[f"- {stage}: {state}" for stage, state in status["stages"].items()],
    ]
    if "error_type" in status:
        lines += ["", f"Failure type: {_text(status['error_type'])}. See the CLI diagnostic."]
    if document:
        lines += ["", "## Source and coverage", f"- SHA-256: `{document.sha256}`"]
        lines += [
            f"- Page {page.page} ({page.method}): {_text(warning)}"
            for page in document.pages for warning in page.warnings
        ]
        lines += [
            "- Text-first review does not establish figure, table, or equation understanding.",
            "- OCR recognition is unverified; inspect the original page for critical claims.",
        ]
    if assessment:
        coverage = assessment["coverage"]
        lines += [
            f"- Reviewed chunks: {len(coverage['reviewed_chunks'])}/{len(coverage['planned_chunks'])}.",
            f"- Pages without reviewable text: {coverage['unreviewed_pages']}.",
            "- Observations are chunk-scoped; apparent omissions may be addressed elsewhere.",
        ]
        for group, title in (
            ("summary", "Research summary"), ("contributions", "Reported contributions"),
            ("findings", "Strengths, weaknesses, evidence gaps, and questions"),
        ):
            lines += ["", f"## {title}"]
            if not assessment[group]:
                lines.append("No grounded observations recorded in this category.")
            for observation in assessment[group]:
                kind = observation.get("kind", observation["interpretation"])
                lines.append(
                    f"- **{observation['id']} ({kind})**: {_text(observation['statement'])}"
                )
                if observation["qualifier"]:
                    lines.append(f"  - Qualification: {_text(observation['qualifier'])}")
                for evidence in observation["evidence"]:
                    lines.append(f"  - Page {evidence['page']}: \"{_text(evidence['quote'])}\"")
    if literature:
        lines += ["", "## Related literature", _text(literature["evidence_limit"])]
        for query in literature["queries"]:
            lines.append(f"- Search: {_text(query['query'])} ({query['candidate_count']} candidates)")
        for paper in literature["papers"]:
            lines.append(
                f"- **{paper['id']}**: {_text(paper['title'])}; "
                f"{paper['historical_classification']}; abstract-only evidence."
            )
            lines.append(f"  - Evidence source: {_text(paper['evidence_source'])}")
        if literature["omitted_source_ids"]:
            lines.append(
                "- Planning context omitted these observations due to its size limit: "
                + ", ".join(literature["omitted_source_ids"])
            )
    if roadmap:
        lines += [
            "", "## Literature comparisons",
            "These are model interpretations anchored to abstract quotations, not verified refutations.",
        ]
        for comparison in roadmap["comparisons"]:
            lines += [
                f"- {comparison['source_id']} / {comparison['literature_id']}: "
                + _text(comparison["statement"]),
                f"  - Abstract quote: \"{_text(comparison['quote'])}\"",
            ]
        lines += [
            "", "## Proposed extension roadmap",
            f"Journal policy status: {roadmap['journal_policy_status']}.",
        ]
        for item in roadmap["items"]:
            lines += [
                "", f"### {item['id']} ({item['priority']} priority)",
                _text(item["proposed_contribution"]),
                "- Addresses: " + ", ".join(item["source_ids"]),
                "- Difference: " + _text(item["difference_from_reported_work"]),
                "- Literature: " + (", ".join(item["literature_ids"]) or "Unresolved; no supporting comparison."),
                "- Evidence limits: " + _text(item["evidence_limits"]),
                "- Required work:",
                *["  - " + _text(work) for work in item["required_work"]],
                "- Observable success criteria:",
                *["  - " + _text(criterion) for criterion in item["success_criteria"]],
                "- Depends on: " + (", ".join(item["depends_on"]) or "None"),
                "- Journal guidance: " + _text(item["journal_guidance"]),
            ]
    lines += ["", "## Unresolved citations"]
    issues = unresolved["unresolved_citations"]
    lines += [
        f"- {issue['id']}: {_text(issue['hint'])} ({issue['reason']})."
        for issue in issues
    ] or ["No individual citation misses recorded; this is not proof of exhaustive literature coverage."]
    lines += [
        "", "## Next actions",
        "- Inspect source-page coverage and visually verify critical quotations and OCR.",
        "- Resolve citation/evidence gaps and inspect relevant full papers.",
        "- Confirm the target journal's current extension, disclosure, and permission policies.",
        "- Approve or revise proposed research before experiments or manuscript generation.",
        "",
    ]
    return "\n".join(lines)


def assess_paper(
    paper_pdf: str | Path,
    output_dir: str | Path,
    *,
    config: WorkflowConfig,
    research_cutoff: str,
    cache: LiteratureCache,
    ocr: Literal["off", "auto"] = "off",
    publication_date: date | None = None,
    context: str = "",
    journal_guidance: str = "",
) -> dict:
    cutoff_boundary(research_cutoff)
    if ocr not in ("off", "auto"):
        raise ValueError("OCR must be off or auto.")
    for role in ("review", "literature"):
        config.model_for(role)
    if len(context) > 32000 or len(journal_guidance) > 32000:
        raise ValueError("Each optional context document is limited to 32000 characters.")
    source = Path(paper_pdf).resolve()
    if not source.is_file():
        raise FileNotFoundError("The source PDF does not exist.")
    directory = Path(output_dir).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    status = {
        "status": "in_progress",
        "stages": dict.fromkeys(("ingestion", "assessment", "literature", "roadmap", "report"), "pending"),
        "configuration": {
            "provider": config.provider or "legacy_model_routing",
            "review_model": config.model_for("review"),
            "literature_model": config.model_for("literature"),
            "search_provider": config.search_provider,
            "research_cutoff": research_cutoff,
            "publication_date": publication_date.isoformat() if publication_date else None,
            "ocr": ocr,
            "research_context_sha256": hashlib.sha256(context.encode()).hexdigest() if context else None,
            "journal_guidance_sha256": hashlib.sha256(journal_guidance.encode()).hexdigest() if journal_guidance else None,
        },
    }
    document = None
    assessment = None
    literature = None
    roadmap = None
    unresolved = {"status": "discovery_in_progress", "unresolved_citations": []}
    current_stage = "ingestion"

    def save_status() -> None:
        _write_json(directory, "run_status.json", status)

    def start(stage: str) -> None:
        nonlocal current_stage
        current_stage = stage
        status["stages"][stage] = "in_progress"
        save_status()

    def save_assessment(output: dict) -> None:
        nonlocal assessment
        assessment = output
        _write_json(directory, "assessment.json", output)
        if document:
            _write_json(directory, "source_pages.json", document.to_dict())

    def save_literature(output: dict, citations: dict) -> None:
        nonlocal literature, unresolved
        literature, unresolved = output, citations
        _write_json(directory, "literature.json", literature)
        _write_json(directory, "unresolved_citations.json", unresolved)
        if citations["status"] != "discovery_in_progress":
            status["stages"]["literature"] = (
                "partial" if citations["unresolved_citations"] else "complete"
            )
            start("roadmap")

    try:
        start("ingestion")
        try:
            document = ingest_pdf(source, ocr=ocr)
        except DocumentIngestionError as exc:
            document = exc.document
            if document:
                _write_json(directory, "source_pages.json", document.to_dict())
            raise
        _write_json(directory, "source_pages.json", document.to_dict())
        limited_extraction = any(
            not page.text.strip() or page.method == "ocr"
            or any("coverage may be incomplete" in warning for warning in page.warnings)
            for page in document.pages
        )
        status["stages"]["ingestion"] = "partial" if limited_extraction else "complete"
        start("assessment")
        assessment = PaperAssessmentAgent(config).run(
            document, context=context, on_progress=save_assessment,
        )
        status["stages"]["assessment"] = "partial" if limited_extraction else "complete"
        start("literature")
        literature, unresolved, roadmap = ExtensionPlanningAgent(config, cache).run(
            assessment, cutoff=research_cutoff, publication_date=publication_date,
            context=context, journal_guidance=journal_guidance, on_progress=save_literature,
        )
        _write_json(directory, "extension_roadmap.json", roadmap)
        status["stages"]["roadmap"] = (
            "partial" if literature["omitted_source_ids"]
            or any(not item["literature_ids"] for item in roadmap["items"])
            else "complete"
        )
        start("report")
        status["stages"]["report"] = "complete"
        status["status"] = (
            "partial" if "partial" in status["stages"].values() else "complete"
        )
        (directory / "assessment_report.md").write_text(
            render_report(status, document, assessment, literature, unresolved, roadmap),
            encoding="utf-8",
        )
        save_status()
    except Exception as exc:
        status["status"] = "failed"
        status["stages"][current_stage] = "failed"
        status["error_type"] = type(exc).__name__
        save_status()
        if current_stage != "report":
            (directory / "assessment_report.md").write_text(
                render_report(status, document, assessment, literature, unresolved, roadmap),
                encoding="utf-8",
            )
        raise
    return status
