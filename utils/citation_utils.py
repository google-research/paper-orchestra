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

"""Local citation repair and visible incomplete-draft notices."""

import json
import re
import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationError

from utils.llm_adapters import ConfigurationError


class LocalCitation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    hint: str = Field(min_length=1)
    title: str = Field(min_length=1)
    authors: list[str] = Field(min_length=1)
    year: int = Field(ge=1000, le=9999)
    abstract: str = Field(min_length=1)
    verified: StrictBool
    publication_date: str | None = None
    venue: str = ""
    url: str | None = None
    pdf: str | None = None


def load_local_citations(materials: Path) -> dict[str, dict]:
    path = materials / "local_citations.json"
    if not path.exists():
        return {}
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(entries, list):
            raise ValueError
        citations = [LocalCitation.model_validate(entry) for entry in entries]
    except (ValueError, ValidationError):
        raise ConfigurationError("Invalid local_citations.json; see the local citation schema in README.") from None
    result = {}
    for citation in citations:
        key = citation.hint.strip().casefold()
        if (
            not citation.verified or not key or key in result
            or not citation.title.strip() or not citation.abstract.strip()
            or any(not author.strip() for author in citation.authors)
        ):
            raise ConfigurationError("Local citations must be verified, nonempty, and have unique hints.")
        if citation.publication_date is not None:
            try:
                date = datetime.date.fromisoformat(citation.publication_date)
            except ValueError:
                raise ConfigurationError("Local publication_date must be an ISO date (YYYY-MM-DD).") from None
            if date.year != citation.year:
                raise ConfigurationError("Local publication_date must agree with the publication year.")
        if citation.pdf:
            pdf = (materials / citation.pdf).resolve()
            if not pdf.is_relative_to(materials.resolve()) or pdf.suffix.lower() != ".pdf":
                raise ConfigurationError("A local citation PDF must be inside raw_materials.")
            import pymupdf

            with pymupdf.open(pdf) as document:
                text = " ".join(page.get_text() for page in document)
            normalize = lambda value: re.sub(r"\W+", "", value.casefold())
            if (
                normalize(citation.title) not in normalize(text)
                or normalize(citation.abstract) not in normalize(text)
            ):
                raise ConfigurationError("The local PDF does not contain the supplied title and abstract.")
        result[key] = {
            "paperId": f"local:{key}", "title": citation.title, "year": citation.year,
            "authors": [{"name": author} for author in citation.authors],
            "abstract": citation.abstract, "venue": citation.venue,
            "publicationDate": citation.publication_date, "url": citation.url,
            "abstract_source": "user-verified local_citations.json" + (f":{citation.pdf}" if citation.pdf else ""),
        }
    return result


def read_unresolved(citation_map_path: str) -> list[dict]:
    report = Path(citation_map_path).with_name("unresolved_citations.json")
    if not report.exists():
        return []
    data = json.loads(report.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("unresolved_citations"), list):
        raise ConfigurationError("Invalid unresolved citation report.")
    issues = data["unresolved_citations"]
    if any(
        not isinstance(issue, dict)
        or any(not isinstance(issue.get(field), str) or not issue[field].strip()
               for field in ("id", "hint", "section"))
        for issue in issues
    ):
        raise ConfigurationError("Unresolved citation entries must include an ID, hint, and section.")
    return issues


def citation_instructions(issues: list[dict]) -> str:
    if not issues:
        return ""
    return (
        "\nThis is an INCOMPLETE DRAFT with unresolved citations. Do not invent references "
        "or create \\cite keys for them. Mark each affected passage with "
        "\\textbf{[citation needed: ID]}, using its report ID. Preserve these markers "
        "through all revisions; do not imply unverified claims have supporting evidence. "
        "User-verified local metadata or a supplied PDF does not verify every claim.\n"
        + json.dumps(issues)
    )


def escape_latex_text(value: str) -> str:
    """Escape plain text, treating any existing LaTeX markup literally."""
    escapes = {
        "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "%": r"\%", "&": r"\&",
        "#": r"\#", "$": r"\$", "_": r"\_", "^": r"\textasciicircum{}", "~": r"\textasciitilde{}",
    }
    return "".join(escapes.get(char, char) for char in value)


def mark_incomplete_draft(latex: str, issues: list[dict]) -> str:
    if not issues:
        return latex
    if r"\end{document}" not in latex or r"\begin{document}" not in latex:
        raise ConfigurationError("Cannot mark an incomplete draft without a LaTeX document.")
    # This block is regenerated at every compilation, including after LLM refinements.
    latex = re.sub(r"% BEGIN UNRESOLVED CITATIONS\n.*?% END UNRESOLVED CITATIONS\n", "", latex, flags=re.DOTALL)
    latex = re.sub(r"\n?% BEGIN INCOMPLETE DRAFT\n.*?% END INCOMPLETE DRAFT\n", "", latex, flags=re.DOTALL)
    banner = (
        "\n% BEGIN INCOMPLETE DRAFT\n"
        r"\par\noindent\textbf{DRAFT: unresolved citations; not submission-ready.}\par" "\n"
        "% END INCOMPLETE DRAFT\n"
    )
    preamble, begin, body = latex.partition(r"\begin{document}")
    title = re.search(r"(?m)^[ \t]*\\maketitle[ \t]*(?:%[^\n]*)?$", body)
    if title:
        body = body[:title.end()] + banner + body[title.end():]
    else:
        body = banner + body
    latex = preamble + begin + body
    items = "\n".join(
        r"\item \textbf{[citation needed: " + escape_latex_text(issue["id"]) + "]} "
        + escape_latex_text(issue["hint"]) + " (" + escape_latex_text(issue["section"]) + ")."
        for issue in issues
    )
    notice = (
        "% BEGIN UNRESOLVED CITATIONS\n"
        r"\section*{DRAFT: Unresolved citations}" "\n"
        "This draft is not submission-ready. Citation evidence is missing for the following passages.\n"
        "\\begin{itemize}\n" + items + "\n\\end{itemize}\n"
        "% END UNRESOLVED CITATIONS\n"
    )
    return latex.replace(r"\end{document}", notice + r"\end{document}")
