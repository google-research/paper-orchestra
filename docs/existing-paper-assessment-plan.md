# Existing-paper assessment and extension planning

## Status and objective

The assessment-first scope, optional OCR, and implementation are approved.
All three implementation stages below are implemented on `feat/paper-assessment`.
The code follows the targeted organization in this plan; validation and the
mandatory review/fix loop are recorded with the implementation results.
See the [assessment guide](paper-assessment.md) for the available interface and
its text-first, chunk-scoped review limitations. Live model/search and real-paper
scientific quality have not been verified by the offline tests.

Given a published conference paper as a PDF, help the researcher understand
its contributions, assess strengths and weaknesses, find relevant literature,
and prioritize substantive work toward a possible journal extension.
The output is an assessment and research roadmap, not a journal manuscript
or a certification of scientific validity, novelty, or acceptance.

## Scope

### In scope

- Read a supplied PDF and preserve page-level source provenance.
- Offer opt-in OCR for pages whose embedded text cannot be adequately extracted.
- Summarize the research question, contributions, methods, reported experiments,
  results, and stated limitations.
- Assess strengths, weaknesses, missing evidence, and open questions.
- Find relevant research using the configured literature discovery backend.
- Distinguish literature available at publication from subsequent work when
  the source publication date is established.
- Propose an evidence-grounded, prioritized extension roadmap.
- Produce structured artifacts and a readable report that can later inform
  a separately approved writing workflow.

### Out of scope

- Generating or submitting a journal manuscript.
- Running experiments, inventing results, or independently reproducing the study.
- Automatically changing the current paper-writing pipeline or Streamlit UI.
- Treating additional prose or citations as proof of substantive novelty.
- Inferring publisher permissions or a journal's extension policy.
- Mandatory OCR, implicit PDF uploads to an OCR service, or a guarantee of
  visual/table/equation understanding.
- Restoring or depending on the separately stashed Copilot skill work.

## Working terminology

These terms are defined in the [project glossary](../GLOSSARY.md):

- **Source paper:** the supplied publication being assessed.
- **Paper assessment:** a source-grounded account of the research, its reported
  evidence, strengths, weaknesses, and unresolved questions.
- **Extension roadmap:** proposed additions and the evidence required to
  evaluate them, rather than a record of completed new research.

Keep three evidence classes separate throughout:

1. What the source paper reports, with page/section references.
2. What retrieved literature supports, with verified identity and evidence.
3. What is proposed for the extension, or supplied separately as new evidence.

An unreported detail is not automatically a methodological flaw. A PDF review
does not independently verify experiments. Literature cannot substitute for
missing results from the researcher's own study.

## User interface

Use the separate [assessment CLI](../paper_assessment_cli.py), leaving the existing
[writing CLI](../paper_writing_cli.py) and its required arguments unchanged.
For example:

```bash
python paper_assessment_cli.py \
  --paper_pdf /research/source/conference_paper.pdf \
  --output_dir /research/assessment/run_001 \
  --llm_provider copilot \
  --llm_model fusion \
  --literature_search openalex \
  --research_cutoff 2026-12
```

This command is available in the implementation.

- Required input: a readable PDF and an output location.
- Optional inputs: research context/goals, a confirmed publication date, and
  user-supplied target-journal guidelines.
- OCR option: `--ocr off|auto`, defaulting to `off`. With `auto`,
  evaluate extraction quality page by page and apply the configured OCR engine
  only where recovery heuristics identify a possible need. The implementation
  uses local PyMuPDF/Tesseract English OCR, not a hosted Baidu offering.
- Reuse provider, model overrides, timeout, literature backend, and cache
  configuration where applicable, without requiring writing-only options.
- Preserve the existing cutoff convention: publications strictly before the
  YYYY-MM boundary. Do not equate that boundary with the source publication date.
- If publication date is ambiguous, mark the historical literature distinction
  unknown rather than guessing from a filename or proceedings year.
- If journal guidance is absent, give a general research roadmap and explicitly
  leave journal-specific suitability unassessed.
- Require a fresh output directory; preserve the input PDF and existing runs.

## Workflow and artifacts

### 1. Ingest and establish coverage

Preserve the input, record its content hash, and extract text as numbered pages.
Use bounded chunks that retain page identifiers and record which pages were
actually reviewed. Consolidation must preserve evidence pointers.

Handle unreadable, encrypted, and image-only PDFs explicitly. Flag low-text
pages and extraction problems. Low text volume alone does not establish a need
for OCR: a figure-only page may legitimately contain little text.

Try embedded-text extraction first. When explicitly enabled, use OCR on pages
identified as needing text recovery; otherwise record the coverage limitation.
Preserve embedded text and OCR text separately with page IDs, extraction method,
engine/version, and recognition warnings. Quotation checks must identify the
extracted representation used; matching OCR text does not verify its fidelity
to the page image. Do not silently treat uncertain recognition as verified text.
An unavailable requested engine or failed OCR must remain an explicit error
with partial/blocked coverage, not an empty successful extraction.

Keep the OCR dependency optional and load it only when requested. Prefer a local
engine; any future hosted engine requires explicit authorization before sending
PDF content. OCR does not bypass PDF access restrictions or establish figure,
table, or equation understanding. Such content still requires manual inspection
or a later approved visual-review capability.

Artifact: `source_pages.json`, including document provenance, page text,
extraction warnings, and review coverage.

### 2. Assess the source paper

Generate a structured summary, contribution inventory, strengths, weaknesses,
evidence gaps, limitations, and questions. Each substantive observation needs
page/section evidence or an explicit inference/coverage qualifier.

Validate quoted evidence against the extracted source. Preserve distinctions
between the paper's claims, the reviewer's interpretation, and established
contradictions. Avoid unsupported accusations and arbitrary confidence scores.
Do not force conference acceptance decisions or ML-specific review criteria.

Artifact: `assessment.json`, with stable finding IDs and evidence pointers.

### 3. Discover and assess related literature

Derive focused queries from the source topic, contributions, and assessment
findings. Reuse configured discovery and successful-response caching, rather
than hard-coding Gemini or treating the writing model as a search service.
Preserve the existing backend-specific credential and capability requirements.

Record query provenance, source identifiers, dates, and available evidence.
Candidates require identity and claim-support checks before they support a
comparison or roadmap item. Abstract-only evidence must be labeled as such.
Avoid claiming the search is exhaustive.

Distinguish contemporaneous literature from later work when dates permit:
later publications can motivate an extension but do not by themselves refute
a novelty claim made at the earlier conference date.

Artifacts: `literature.json` and `unresolved_citations.json`. Reuse the current
unresolved-citation reporting contract where applicable and persist misses
before later operations can fail.

### 4. Build the extension roadmap

For each proposed addition, record:

- The source-paper finding or opportunity it addresses.
- The proposed contribution and how it differs from prior reported work.
- Supporting literature and the limits of that evidence.
- Required methods, comparisons, experiments, data, or analysis.
- Observable success criteria, dependencies, and a reasoned priority.
- Applicable user-supplied journal guidance, or an explicit policy uncertainty.

Keep proposals conditional. Never manufacture completed improvements, numerical
results, significance, or a universal percentage of required novelty.
Require researcher approval before any later experiment or manuscript workflow.

Artifact: `extension_roadmap.json`, linked to assessment and literature IDs.

### 5. Report and hand off

Render `assessment_report.md` from validated artifacts. Include the summary,
strengths/weaknesses, evidence gaps, related-work discussion, roadmap, coverage
limits, unresolved references, and next actions.

Maintain `run_status.json` with stage-level completion, partial, blocked, or
failed states. Keep completed artifacts when a later stage fails.
Individual citation misses may produce an explicitly partial report; service,
authentication, exhausted quota/rate limits, and malformed model/service output
must remain explicit errors, not successful empty reviews.

## Reuse and isolation

- Reuse PDF library support from [PDF utilities](../utils/pdf_utils.py), but add
  page-preserving extraction without changing `load_paper` behavior for callers.
- Reuse configured reviewer/model routing used by the
  [review agent](../autoraters/agent_review.py), not its conference scoring
  requirements unchanged. A new assessment schema must not accidentally inherit
  validation requiring an overall conference score.
- Keep new assessment instructions separate from
  [draft-refinement prompts](../methods/prompts/content_refinement_agent.py),
  which are designed to edit existing text rather than propose new experiments.
- Reuse [workflow configuration](../utils/workflow_config.py),
  [scholarly search](../utils/scholar_utils.py), and
  [literature caching](../utils/literature_cache.py). Extract a small shared
  discovery seam only if necessary; do not fabricate an outline or instantiate
  the full writing pipeline just to search.
- Send only necessary topic queries to search services. Document that PDF text
  supplied for review is transmitted to the configured model provider.
  Treat retrieved material as evidence, not executable instructions.

## Code organization

Use an additive assessment workflow, not a repository-wide reorganization.
Follow the existing separation of orchestration, agents, prompts, and utilities:

```text
paper_assessment_cli.py                    # Arguments, configuration, exit status
methods/
  paper_assessor.py                       # Assessment stages and artifact handoff
  agents/
    paper_assessment_agent.py              # Grounded assessment and validation
    extension_planning_agent.py            # Literature comparison and roadmap
  prompts/
    paper_assessment_agent.py              # Source-assessment instructions
    extension_planning_agent.py            # Extension-planning instructions
utils/
  document_ingestion.py                    # Page extraction and optional OCR
tests/
  test_paper_assessment.py                 # Assessment and orchestration behavior
  test_document_ingestion.py               # Extraction, OCR, coverage, provenance
```

These modules are implemented. Literature/roadmap tests additionally live in
[test_extension_planning.py](../tests/test_extension_planning.py).
Keep schemas and deterministic report rendering beside the assessment workflow;
split them only if their size or actual reuse warrants it.

- Give the CLI one assessment-workflow interface rather than making it coordinate
  agents, extraction, search, and reporting itself.
- Hide page recovery and engine-specific OCR details behind one ingestion
  interface. Accept the OCR dependency explicitly for offline tests; do not build
  a general plugin framework or add multiple engines speculatively.
- Reuse existing provider routing, search, and cache modules. If discovery logic
  needed by both workflows is currently inside the writing literature agent,
  extract only that shared logic and regression-test both callers.
- Do not put the new workflow inside the conference-scored evaluator or the
  draft-refinement loop. Their output requirements and purposes differ.
- Leave both existing paper writers, the writing CLI, and Streamlit behavior
  unchanged except for any narrowly required shared extraction.
- Defer merging the duplicated plotting/non-plotting writers, moving all modules
  into a new package layout, and introducing a generic workflow framework.
  None is required to deliver assessment.

## Implementation stages and acceptance criteria

### Stage 1: Grounded PDF assessment - [#15](https://github.com/vuanhduy/paper-orchestra/issues/15)

- Implement page-preserving ingestion with optional OCR, coverage metadata,
  assessment schema, and domain-neutral prompts/model calls.
- Validate page IDs and quoted evidence; keep inference and extraction limits
  explicit.
- Test normal multi-page input, extraction failures, low-text and mixed pages,
  OCR disabled/enabled, missing OCR dependencies, OCR failure/provenance, chunk
  coverage, invalid model output, and preservation of the source file.
  Use a fake OCR engine in normal offline tests; verify the selected real engine
  separately on suitable fixtures before claiming OCR support works.
- Reuse relevant patterns in
  [media tests](../tests/test_workflow_media.py) and
  [review configuration tests](../tests/test_workflow_config.py).

Done when an offline fixture produces a traceable assessment without inventing
unsupported findings or claiming unreviewed content was assessed.

### Stage 2: Literature and roadmap - [#16](https://github.com/vuanhduy/paper-orchestra/issues/16)

Depends on Stage 1.

- Add configured discovery, identity/evidence checks, temporal classification,
  unresolved-citation persistence, and roadmap generation.
- Test backend routing/cache use, cutoff boundaries, unknown publication dates,
  unsupported citations, service failures, and roadmap-to-finding/source links.
- Follow [discovery tests](../tests/test_scholarly_discovery.py),
  [cache tests](../tests/test_literature_cache.py), and
  [citation workflow tests](../tests/test_citation_workflow.py).

Done when every roadmap item traces to an assessment finding or explicit goal,
literature support is qualified, and proposed work cannot be mistaken for
completed experimental evidence.

### Stage 3: CLI, reporting, and integration - [#14](https://github.com/vuanhduy/paper-orchestra/issues/14)

Depends on Stages 1 and 2.

- Add the separate CLI, deterministic report rendering, stage status, and
  user documentation.
- Verify fresh-directory behavior, explicit failure exit status, partial
  artifact preservation, provider/model/search configuration, and OCR opt-in.
- Verify text-only assessment does not require the optional OCR dependency.
- Add mocked end-to-end coverage and preserve existing writing CLI/UI behavior.
- Run focused tests, the offline regression suite, and the project's mandatory
  OCR review/fix loop, including supplemental review of default-excluded text.
- Offer an opt-in, bounded live test with a suitable public or authorized PDF
  and configured services; report live verification separately from offline
  tests. Do not run external-service tests without approval.

Done when a researcher can obtain the documented assessment artifacts through
the new CLI, with no silent fallback, overwritten research, fabricated evidence,
or regression in the existing paper-writing workflow.

## Scope boundary

The implementation is text-first with opt-in local English OCR, uses a separate
CLI, accepts optional journal guidance, and delivers a roadmap rather than a
journal manuscript. OCR recognition and chunk-level model observations are not
a guarantee of holistic document or scientific understanding.
Adding visual PDF assessment, automated journal-policy retrieval, or manuscript
generation would require an explicit scope update.
