# LLM backend contract and legacy baseline

This document describes the configured adapter API and preserves the historical
baseline behind the [backend migration](./llm-backend-migration-plan.md).
The adapter API is wired into the core workflow when a provider, search backend,
agent-model override, or explicit model-request timeout is selected.
Configured plotting and standalone evaluators also use the adapter interfaces;
legacy calls without configuration retain their existing paths.
The [assessment workflow](paper-assessment.md) uses configured model routing for
source assessment, search-query generation, and extension planning; its separate
output contract is summarized below.

## Configured workflow

Configured model requests use a positive, finite timeout in seconds, resolved
from CLI `--llm_timeout`, then process `LLM_TIMEOUT`, then project-root `.env`
`LLM_TIMEOUT`, then the default **1,500 seconds (25 minutes)**. It is passed
through `WorkflowConfig` to each `LLMRequest`, including Copilot's SDK call and
outer timeout guard. The timeout is per attempt, with up to five attempts,
not a total workflow deadline. Low-level adapter calls that construct requests
directly retain their own defaults. Search HTTP, preflight, and LaTeX timeouts
are unchanged.

The pipeline keeps discovery separate from model-based selection and writing.
An unresolved citation is an individual identity/evidence outcome, not a
service failure; see the [glossary](../GLOSSARY.md). A configured provider,
authentication, rate-limit, network, or structured-output failure remains fatal
after any applicable bounded retries. Configured failures do not restart the
entire paper workflow or switch providers automatically.

### Output and verification contract

The following contract describes paper writing. Assessment has a
[separate contract](#existing-paper-assessment-contract).

- Successful completion produces `<output_dir>/final_paper.pdf`. Citation
  status is recorded separately in
  `literature_agent_output/unresolved_citations.json`; completion does not
  imply submission readiness.
- Unresolved entries retain the hint, stable hint-derived ID, section, outline
  location, reason, and available diagnostic details. A repeated hint can have
  multiple section entries with the same ID. Reports and cached research data
  must be treated as sensitive.
- Local repair accepts a strict `local_citations.json` metadata manifest from
  the input-materials directory. User attestation, cutoff checks, and optional
  confined PDF title/abstract checks are not general claim verification.
  The [README](../README.md#unresolved-citations-and-local-repair) defines the
  supported fields.
- Successful OpenAlex/Semantic Scholar responses and verified enrichment are persisted
  immediately; cutoff filtering and model relevance selection are reapplied.
  Search reuse does not resume a pipeline stage or cache provider failures.
  Gemini Google Search candidate selection runs again because it combines
  retrieval and model judgment; its Semantic Scholar enrichment is reusable.
- Section output and refinement compilations enforce PDF draft notices and
  unresolved-citation lists. Accepted refinement and formatting revisions retain
  the marked compiled source for export as `final_refined_paper.tex`.

On 2026-12-09, a complete live Copilot Fusion + OpenAlex non-plotting run
produced a seven-page CVPR draft with 20 cited references and no
undefined-citation warnings. Seven unique unresolved hints were retained across
18 section entries and visibly marked in the PDF. This is a one-account,
one-sample verification, not certification of paper quality or optional paths.
See the [live verification snapshot](../README.md#live-verification-snapshot-2026-12-09)
for configuration and limits.

## Existing-paper assessment contract

The [assessment CLI](../paper_assessment_cli.py) calls
[assess_paper](../methods/paper_assessor.py) with `WorkflowConfig`.
Source assessment and roadmap generation use the `review` role; query generation
uses `literature`. These calls use the configured text/JSON adapter path even
without an explicit provider, retaining model-name routing in that case.
Google discovery separately uses the existing unified Gemini Google Search
wrapper, not a search capability inferred from the synthesis provider.

The source-assessment schema validates page-local quotations and inference
qualifiers rather than inheriting the evaluator's required `Overall` conference
score. Model inputs are extracted text and supplied context, not native PDFs or
rendered page images; opt-in OCR is local.

The workflow emits assessment/literature/roadmap JSON, a readable report, and
stage status rather than LaTeX or `final_paper.pdf`. Individual evidence misses
and limited coverage produce explicit partial status; model/service/schema
failures remain errors and retain earlier artifacts. Existing output directories
are rejected, so retained artifacts are not a checkpoint/resume mechanism.

Assessment reuses scholarly-response caching and also caches Google title
candidates by query and cutoff; source-review and roadmap judgments are not
cached. It does not consume the writing workflow's local citation-repair
manifest. See the [assessment guide](paper-assessment.md) for precise outputs,
exit codes, cache controls, and coverage limits. The paper-writing live
verification snapshot above does not establish live assessment quality.

## Legacy provider call inventory (historical)

The inventory below records the pre-migration baseline, not the current
configured workflow or a guarantee that every unconfigured helper is unchanged.

| Caller | Baseline request and response |
| --- | --- |
| [LLM wrapper](../utils/llm_backend_utils.py) | Routes model names containing `gpt`, `o1`, or `o3` to OpenAI and all others to Gemini. Text and image calls pass a system instruction, prompt, model and parser; PDF calls send PDF bytes to Gemini but extract text for OpenAI. Returns `raw_response` and `parsed_response`. OpenAI wrapper calls remove `temperature` and translate `system_instruction` to `system_prompt`. |
| [OutlineAgent](../methods/agents/outline_agent.py) | Calls Gemini directly with prompt, idea, experimental log, template and guidelines as text parts. Expects parsed JSON and writes `outline.json`. |
| [HybridLiteratureAgent](../methods/agents/literature_review_agent.py) | Uses Gemini with Google Search and hard-coded `gemini-3-flash-preview` for discovery, then Semantic Scholar title lookup for metadata. Synthesizes introduction and related work using the writer model and a Gemini system instruction, returning LaTeX. Writes `outline_v1.json`, `updated_template.tex`, `references.bib`, and `citation_map.json`. |
| [SectionWritingAgent](../methods/agents/section_writing_agent.py) | Uses the shared image wrapper with the writer model, context text, system instruction and raster figure paths. Expects LaTeX and writes `raw_draft_paper.tex`; PDF figures are named in the prompt but not attached as images. |
| [ContentRefinementAgent](../methods/agents/content_refinement_agent.py) | Uses Gemini directly for PDF-based content revision, image-based formatting review, and text-based formatting fixes. The revision parser returns a JSON-encoded object containing worklog JSON and LaTeX. Compiles and saves final LaTeX/PDF and worklogs. |
| [AgentReview](../autoraters/agent_review.py) | Called by refinement. Uses Gemini directly with paper text and review instructions; by default it runs three reviews, a meta-review, and averages valid scores. |
| [Plotting utilities](../utils/paper_banana_utils.py) | Use Gemini directly for text, example images, figure critique, generated plotting code and diagram image generation. Diagram generation uses a separate image model. |
| Standalone evaluators and helpers | [Citation priority](../autoraters/citation_f1.py), [literature quality](../autoraters/lit_review_quality.py), [side-by-side literature](../autoraters/sxs_lit_review_quality.py), and [PDF reference extraction](../utils/pdf_utils.py) use the wrapper. [Side-by-side paper quality](../autoraters/sxs_paper_quality.py) uses Gemini/OpenAI directly; [citation title extraction](../utils/content_parsing_utils.py) calls Gemini directly with a hard-coded model. |

### Baseline defaults, parsers, and failure behavior

- The original [CLI](../paper_writing_cli.py) defaulted to
  `gemini-3.1-pro-preview` for writing, reflection, and plotting, and
  `gemini-3-pro-image-preview` for generated images. It defaulted plotting to
  false and the research cutoff to the current month. Model flags grouped
  several agents; literature discovery ignored the writer model.
- Gemini and OpenAI JSON parsers recover some malformed JSON, including
  trailing commas. The Gemini LaTeX parser extracts a fenced block or returns
  the response as-is; the refinement parser serializes a combined JSON/LaTeX
  result as a JSON string.
- Gemini and OpenAI request helpers normally attempt up to five calls with
  backoff; Gemini exits early for certain input/400 errors. Both pipeline
  entry points retry the complete paper workflow up to three times and return
  `False` after exhaustion.
- Baseline error handling was inconsistent: literature search could return no
  candidates after retries and enrichment could silently discard errors;
  section writing could return a read-error string; peer review converted errors
  to a zero-score result; refinement could retain an earlier valid PDF after
  errors. Gemini image generation could return `None`. These are historical
  behaviors, not guarantees of the configured interface.
- [Semantic Scholar lookup](../utils/scholar_utils.py) requests up to three
  title matches and can return `None` for errors or no match. Its date check
  treats a known publication date as strictly before the first day of the
  cutoff month; year-only metadata has a different rule.

## Provider-neutral contract

The following defines the observable adapter requirements:

1. **Request:** an explicit provider and model or routing choice; ordered text
   and image/PDF inputs with media types; an optional system instruction;
   output mode (`text`, JSON, LaTeX, or combined worklog/LaTeX); and supported
   generation options. Preserve input order and make the requested output
   validation explicit. Do not expose Gemini/OpenAI SDK types to agents.
2. **Response:** raw text plus the validated output appropriate to the
   requested mode. Include provider, requested model/routing mode, and actual
   models or usage metadata only when the provider exposes them. Do not require
   a provider to invent unavailable metadata.
3. **Selection:** `LLM_PROVIDER` in the project-root `.env`
   sets the writing provider; an existing process environment value overrides
   `.env`, and an explicit `--llm_provider` CLI option overrides both for that
   run. Reject invalid explicit values without falling back. When no provider
   is selected, retain legacy model-name routing. Explicit search, agent-model,
   or timeout configuration can still activate the adapter workflow.

   Select models independently: resolve an agent override, then stage override,
   then run default, then the documented provider default. Explicit model flags
   remain overrides, but implicit Gemini CLI defaults are not user-selected
   models for an explicitly selected non-Gemini provider. If that provider has
   no documented default, require an explicit model. Copilot Fusion is a
   Copilot routing choice, not another provider.
4. **Capabilities:** represent text, structured output, image input, PDF input,
   search, and image generation separately. Validate the selected provider and
   model or routing mode before a stage runs where possible. If capability
   availability is unknown until execution, surface the provider error; do not
   claim it was verified. Search is independently configurable from writing.
5. **Failures:** distinguish invalid configuration, unsupported capabilities,
   authentication/permission errors, provider and search failures, timeouts,
   and invalid or incomplete output. Propagate actionable errors with stage
   context; never silently change providers, omit requested media, fabricate a
   successful response, or log credentials or research prompts. Retries must
   be bounded and must not hide exhaustion.
6. **Lifecycle:** adapters own client/session creation and cleanup, including
   asynchronous Copilot sessions and concurrent literature tasks. The boundary
   must support the current synchronous callers without starting an event loop
   inside an already running one.

If a future adapter uses PDF text extraction instead of a native PDF or
rendered-page input, that must be an explicit, documented choice; it is not
equivalent to preserving visual information.

## Verification coverage and remaining limits

The offline suite covers explicit provider selection, core workflow artifacts,
search, media, parsing, retries, authentication, and Copilot session cleanup.
The following remain relevant to ongoing and future migration verification:

- Provider selection independent of model name, model precedence, legacy
  defaults, Copilot Fusion tiers, and unknown or unavailable models.
- CLI provider override versus process environment and project `.env`;
  absent and invalid provider settings; explicit versus implicit model flags;
  both pipeline variants and frontend-launched runs.
- Independent literature-search configuration, including legacy Gemini search
  and Copilot runs with no Gemini credentials or network calls.
- Exact system instruction, ordered text/media content, response format,
  parsing and validation, including malformed or incomplete responses.
- Missing search, PDF, image input or image generation capabilities; no silent
  provider switch, media loss or successful-looking fallback.
- Authentication, timeout, provider and search errors; bounded retries and
  explicit exhaustion; session cleanup after both success and failure.
- Concurrent calls and both pipeline variants, with output artifacts and
  privacy-safe metadata preserved. Live provider and search tests are opt-in
  and reported separately from offline tests.

## Adapter API

`LLMRequest` selects `gemini`, `openai`, or `copilot` explicitly and requires a
model and ordered `TextInput`/`MediaInput` parts. `generate` is the synchronous
entry point; use `await generate_async` in an existing event loop. Both return
raw text, parsed output, the requested provider/model, and actual model or token
metadata only when returned by the provider. Workflow configuration chooses
stage models separately; legacy calls still use their existing paths.

```python
from utils.llm_adapters import LLMRequest, TextInput, generate

result = generate(LLMRequest(
    provider="copilot",
    model="fusion",
    fusion_tier="standard",  # optional
    timeout=1500,  # seconds per attempt; direct requests otherwise default to 60
    inputs=(TextInput("Write a short outline."),),
))
print(result.output)
```

Gemini accepts ordered text, image bytes, and PDF bytes. OpenAI accepts ordered
text and image bytes; native PDF input is rejected rather than silently
extracting text. The existing legacy OpenAI PDF wrapper still extracts text.
Copilot accepts text and raster image attachments, but not native PDF. The
core workflow renders PDF pages to images for Copilot and OpenAI: visual
layout is preserved, while native PDF structure and text semantics are lost.
Image support is checked against advertised model capabilities where available;
unknown support must still be verified at execution. The text adapter does not provide search. The separate `generate_image` entry
point supports Gemini diagram generation and rejects Copilot and OpenAI.
Semantic Scholar discovery is separate from
writing. Configured paper writing can select OpenAlex or Semantic Scholar
discovery via `LITERATURE_SEARCH` (`--literature_search` takes precedence over
the process environment, then `.env`). OpenAlex provides normalized paper
metadata, including reconstructed abstracts when available. Broad results
without abstracts are skipped; required OpenAlex citations can obtain a
verified, pre-cutoff abstract from a linked arXiv version. Individual no-match
and unavailable/unverifiable-evidence outcomes become unresolved citations,
not provider failures. They are reported immediately in
`literature_agent_output/unresolved_citations.json` and omitted from BibTeX.
The outline retains unresolved hints and locations for writers. Section writing
and every refinement compilation enforce visible incomplete-draft warnings and
an unresolved list; `final_paper.pdf` is not submission-ready in this state.
This sends the public paper ID to arXiv and records the abstract source in the
citation map. The standalone citation evaluator remains Semantic Scholar-based.
Google candidate discovery still uses Semantic Scholar enrichment, requiring one
exact normalized title/year match instead of fuzzy title substitution.
Title-based reuse occurs only after evidence checks, and conflicting identities
remain unresolved rather than inheriting another paper's citation. Provider
failure never triggers an automatic switch. Broad search results are screened by the configured writing model,
and only IDs returned by the search service can be selected. Relevance still
requires human review. Authentication, exhausted rate limits/quota, network/service
errors, and malformed structured output remain fatal. A user-verified
`raw_materials/local_citations.json` can supply matching metadata/abstracts and
optional confined local PDF evidence; this is not blanket claim verification.
Successful OpenAlex/Semantic Scholar responses and verified enrichment are atomically persisted
in the gitignored project-local `.literature_cache/`, without credentials.
Cache hits reapply cutoff and model selection; failures and selection judgments
are not cached. CLI refresh and clear controls do not imply pipeline resume.
Google's combined search/model candidate selection is rerun, not cached.
Rate-limit retries are bounded, and configured LaTeX
compilation checks command failures without printing document-bearing compiler
output. Gemini Google Search remains available explicitly. Copilot and OpenAI
plotting are rejected. Gemini plotting uses explicit plotting and image models;
it executes generated Python code with local process permissions. Standalone
evaluators accept `workflow_config` and use the `review` model; PDF evaluators
send native PDFs to Gemini and rendered pages to Copilot/OpenAI. Their automatic
cache names distinguish provider, model and Fusion tier. Configured evaluator
batches run sequentially, ignoring `max_workers`, to avoid unsupported PyMuPDF
multithreading; callers must not run PDF-processing operations concurrently in
threads. These optional paths
have not been live-verified. See the [README](../README.md#selecting-a-writing-provider)
for configuration, privacy, and live-verification limits.

Output modes are `text`, `json`, `latex`, and `json_latex`. JSON must parse
and cannot contain non-finite numbers;
`json_latex` requires both fenced blocks and returns a dictionary with `json`
and `latex` keys. LaTeX accepts a nonempty fenced block or plain text. Gemini
and OpenAI responses that do not finish normally are rejected as incomplete.
JSON output must be requested in the prompt; it is validated
after generation, not guaranteed by a provider schema. Provider-specific
generation options are supported for Gemini and OpenAI, except tools and
transport overrides; Copilot generation options are rejected.

Failures raise `BackendError` subclasses for configuration, unsupported
capabilities, authentication, provider failures/timeouts, or invalid output.
For Copilot, recognized structured status and error codes distinguish model,
access, quota, and rate-limit failures without including provider error text.
Other Copilot failures remain generic when the SDK does not expose a recognized
structured classification.
The adapters do not fall back to another provider. `max_attempts` defaults to
one; transient provider errors may be retried up to the requested bound, and
`timeout` applies per attempt. Synchronous callers inside an event loop must
use `generate_async`. Legacy callers keep their existing behavior.

The current offline baseline uses Python's `unittest` and mocks external calls:

```bash
.venv/bin/python -m unittest discover -s tests -v
```
