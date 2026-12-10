# Assess an existing paper

The assessment workflow reads a supplied research PDF, records page-grounded
observations, searches related literature, and proposes a prioritized extension
roadmap. It does not modify the source PDF, run experiments, generate a journal
manuscript, or certify scientific validity, novelty, publisher permissions, or
submission readiness. The existing writing CLI and Streamlit UI are unchanged.

For CLI-backed orchestration from Copilot in a separate research directory,
use the [paper-orchestra-assessment skill](copilot-assessment-skill.md).

## Run

Use the normal project environment and dependencies:

```bash
python paper_assessment_cli.py \
  --paper_pdf /research/source/conference_paper.pdf \
  --output_dir /research/assessment/run_001 \
  --llm_provider copilot \
  --llm_model fusion \
  --literature_search openalex \
  --research_cutoff 2026-12
```

The output directory must not already exist. Use a new directory for each run,
including retries; completed artifacts are retained after a later-stage failure.
No LaTeX template, experimental log, or LaTeX installation is required.

The command can also run from a separate research directory: invoke
`/path/to/paper-orchestra/paper_assessment_cli.py` with the Python environment
containing the project dependencies and use absolute input/output paths.
Configuration still comes from the process environment or application-root
`.env`, not automatically from the research directory.

Optional inputs:

- `--research_context /path/goals.md`: supplied context or extension goals.
- `--publication_date YYYY-MM-DD`: confirmed source publication date. Without
  it, historical literature classification is unknown; no date is guessed.
- `--journal_guidelines /path/guidelines.md`: user-supplied policy evidence, not
  independently verified journal policy. Without it, suitability is unassessed.
- `--ocr auto`: enable local English OCR where page extraction appears to need
  recovery. The default is `--ocr off`.

Each optional UTF-8 context/guidelines file is limited to 32,000 characters.
PDF-derived text, supplied context, and journal guidance are sent to the
configured model provider. Images and the PDF itself are not sent by this
text-first workflow. OCR runs locally, with no hosted OCR uploads. Search-query
generation is instructed to use only necessary topic terms; do not supply
confidential material unless its processing by the configured providers is
authorized.

## Models, discovery, and dates

Provider authentication follows the writing workflow; see
[Copilot setup](../README.md#copilot-setup-and-verification) when using Copilot.
Synthesis and discovery remain independent selections:

- `--llm_provider gemini|openai|copilot` and `--llm_model MODEL` select synthesis.
- `--llm_agent_model review=MODEL` controls source assessment and roadmap
  generation; `--llm_agent_model literature=MODEL` controls query generation.
- `--llm_timeout SECONDS` and `--llm_fusion_tier standard|high|max` follow the
  existing provider rules.
- `--literature_search openalex|semantic_scholar|gemini_google` selects discovery
  independently. Defaults remain Google for legacy/Gemini and Semantic Scholar
  for Copilot/OpenAI.
- Google discovery uses the existing Gemini Google Search integration/model
  (`gemini-3-flash-preview`), then requires a unique exact-title match against
  Semantic Scholar. Ambiguous matches remain unresolved. It therefore needs
  Gemini access even with Copilot/OpenAI synthesis.
- OpenAlex and Semantic Scholar use their existing credential requirements.
  OpenAlex candidates without abstracts can use the existing identity-checked,
  cutoff-checked linked arXiv abstract retrieval.
- `--research_cutoff YYYY-MM` means **strictly before the first day of that
  month**, not through its end. Without a full publication date, a candidate's
  entire possible publication year must precede the cutoff to qualify.
- Year-only dates spanning the source publication date have unknown historical
  classification. Later work can motivate an extension without disproving an
  earlier novelty claim.
- `--literature_cache_dir DIR` changes the default repository
  `.literature_cache`; `--refresh_literature_cache` refreshes successful results.
  Assessment also caches successful Google title-candidate responses, keyed by
  query and cutoff, and their Semantic Scholar lookups. Model-based source
  assessments and roadmap judgments are not cached. This differs from the
  writing workflow's uncached Google candidate generation.

Discovery is bounded to three queries with five candidates per query (Google
title verification searches up to three scholarly records per title).
Candidates need provider identity metadata, authors, a qualifying date, and
usable abstract evidence. This is not an exhaustive search or independent
cross-provider verification. Comparisons must quote available abstract evidence;
matching a quote does not prove that the interpretation is scientifically correct.
Abstract excerpts are limited to 8,000 characters and marked when truncated.
Planning selects complete assessment observations within a 24,000-character
budget and records omitted observation IDs rather than silently truncating them.

## Workflow and implementation

```text
Source PDF
  -> embedded-text extraction / opt-in local OCR
  -> page-chunk assessment with checked quotations
  -> configured literature discovery and evidence checks
  -> proposed extension roadmap with validated links and dependencies
  -> readable report, structured artifacts, and run status
```

| Responsibility | Module | Model role |
| --- | --- | --- |
| Arguments and configuration | [Assessment CLI](../paper_assessment_cli.py) | None |
| Page extraction and OCR provenance | [Document ingestion](../utils/document_ingestion.py) | None; OCR is local |
| Source observations and quotation checks | [PaperAssessmentAgent](../methods/agents/paper_assessment_agent.py) | `review` |
| Search queries, discovery, comparisons, roadmap | [ExtensionPlanningAgent](../methods/agents/extension_planning_agent.py) | `literature` for queries; `review` for roadmap |
| Artifact handoff, status, report rendering | [Assessment orchestrator](../methods/paper_assessor.py) | None directly |

Assessment prompts live separately in
[source-assessment instructions](../methods/prompts/paper_assessment_agent.py)
and [extension-planning instructions](../methods/prompts/extension_planning_agent.py).
This preserves the existing writing/refinement workflow and avoids inheriting
the standalone reviewer's required conference score. Shared model routing,
scholarly search, and response caching are reused rather than running the writing
pipeline to obtain literature.

## Optional OCR and coverage limits

The implementation uses PyMuPDF's Tesseract integration, not a hosted Baidu
product. Ordinary embedded-text extraction does not require Tesseract.
To use OCR, install Tesseract and its English (`eng`) language data for your
operating system. PyMuPDF must be able to find the tessdata directory; where
necessary, set `TESSDATA_PREFIX` to that directory before running the command.

Embedded text is extracted first, preserving text blocks rather than merging
physical lines across neighboring columns. The same block-preserving extraction
is used for local OCR text pages. Block ordering is not a guarantee of correct
reading order for every layout; figures, tables, equations, and complex layouts
still need visual inspection. Exact quotations are checked against the resulting
page chunk without whitespace normalization or reconstructed sentences.

In auto mode, extraction failures, replacement characters,
low-text image pages, or images occupying at least half the page trigger OCR.
These are recovery heuristics, not proof of a scanned page: figures can trigger
them, and other layout/extraction problems may remain undetected. Low text
volume on its own does not trigger OCR.

Original extracted text and OCR text are stored separately. Page records include
the extraction method, PyMuPDF version, and warnings; the linked Tesseract
version is explicitly recorded as unavailable rather than inferred from a
possibly different executable. Missing OCR support, unusable recognition, and
requested OCR failures are explicit errors, not successful empty extractions.

Assessment uses page-local chunks of at most 8,000 characters, preserving exact
text ranges. Each substantive observation needs page evidence; interpretations
need explicit qualifiers. Observations are collected across chunks without
claiming a holistic scientific review. An apparently absent detail may appear
elsewhere in the paper. Invalid assessment schema, quotations, or inference
qualifiers are retried up to three model responses per chunk, with explicit
validation feedback and logged retries. Only a validated response advances
coverage or is persisted. Exhausted validation retries and provider/service
errors still fail the run, retaining earlier validated chunks. These
validation retries are separate from the model adapter's request retries and
can increase latency and usage.

Quotations are validated against the reviewed extracted
chunk, not the page image. Verify important OCR text, equations, tables, graphs,
and numbers manually. Low-text, unreadable, and OCR-derived coverage is flagged.

## Outputs and exit status

| Output | Contents |
| --- | --- |
| `source_pages.json` | Source hash, numbered embedded/OCR text, extraction warnings, reviewed chunk IDs. |
| `assessment.json` | Summary, contributions, findings, exact source quotations, chunk coverage. |
| `literature.json` | Queries, provider metadata, dates, abstracts, provenance, planning context selection. |
| `unresolved_citations.json` | Individual identity/date/evidence misses, persisted during discovery. |
| `extension_roadmap.json` | Proposed contributions, source/literature links, work, success criteria, priorities, acyclic dependencies. |
| `assessment_report.md` | Deterministically rendered assessment, evidence limits, literature comparisons, roadmap, next actions. |
| `run_status.json` | Selected configuration, input-context hashes, and stage-level completion/failure. |

Artifacts appear as stages complete; a failed run may not contain all outputs.
Partial source assessment is saved after each validated chunk. A later model or
service failure does not erase it or the already recorded citation misses.

- Exit `0`: all stages completed within the documented text-first scope.
- Exit `2`: a report was produced, but extraction coverage, citation support,
  or roadmap evidence/context coverage is explicitly partial.
- Exit `1`: input, extraction, model/service, schema, or filesystem failure.
  Invalid command-line syntax uses argparse's exit `2` and produces no run.

A complete workflow is not a complete scientific validation. Every roadmap
requires researcher approval before experiments or manuscript generation.
Inspect unresolved references and the target journal's current disclosure,
extension, and permission requirements before acting.

## Troubleshooting and reruns

| Symptom | Action |
| --- | --- |
| Output path already exists | Choose a new run directory. Existing runs are never overwritten or resumed. |
| No readable text | Inspect the PDF. For an image-only document, install local English OCR support and rerun with `--ocr auto`. Encrypted or corrupt inputs need an accessible, valid source. |
| Requested OCR fails | Check Tesseract English tessdata and `TESSDATA_PREFIX`; inspect page warnings in `source_pages.json`. The run fails explicitly rather than quietly reverting to embedded text. |
| Exit `2` with a report | Inspect `run_status.json`, coverage warnings, `unresolved_citations.json`, and roadmap evidence limits. OCR-derived text, omitted planning observations, or unsupported roadmap items can make a report partial even when citation discovery completed. |
| Model, authentication, rate-limit, or search failure | Resolve the provider error, retain existing artifacts, and start a fresh run. The workflow does not switch providers automatically. |
| Cached response is corrupt or needs updating | Rerun with `--refresh_literature_cache`, using a fresh output directory. Failed fetches are not saved as successful responses. |

Assessment does **not** consume the writing workflow's `local_citations.json`
repair manifest. Review missing evidence manually or select another configured
discovery backend on a fresh run; no automatic repair or provider fallback is
implied. Keep input PDFs, extracted text, reports, and literature caches private
when they contain sensitive research.

## Validation

```bash
python -m unittest tests.test_document_ingestion tests.test_paper_assessment tests.test_extension_planning -v
python -m unittest discover -s tests -v
```

The normal suite uses fake OCR/model/search responses where appropriate. Actual
local OCR was separately checked on a generated image-only PDF with known text.
Live model/search quality and real-paper scientific quality are not established
by offline tests; external-service verification requires explicit approval.
