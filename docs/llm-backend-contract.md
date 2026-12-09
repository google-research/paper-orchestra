# LLM baseline and proposed backend contract

This document records the legacy baseline and the
[backend migration](./llm-backend-migration-plan.md). The explicit adapter API
is wired into the core workflow when a provider or search backend is selected.
Configured plotting and standalone evaluators also use the adapter interfaces;
legacy calls without configuration retain their existing paths.

## Legacy provider call inventory

| Caller | Current request and response |
| --- | --- |
| [LLM wrapper](../utils/llm_backend_utils.py) | Routes model names containing `gpt`, `o1`, or `o3` to OpenAI and all others to Gemini. Text and image calls pass a system instruction, prompt, model and parser; PDF calls send PDF bytes to Gemini but extract text for OpenAI. Returns `raw_response` and `parsed_response`. OpenAI wrapper calls remove `temperature` and translate `system_instruction` to `system_prompt`. |
| [OutlineAgent](../methods/agents/outline_agent.py) | Calls Gemini directly with prompt, idea, experimental log, template and guidelines as text parts. Expects parsed JSON and writes `outline.json`. |
| [HybridLiteratureAgent](../methods/agents/literature_review_agent.py) | Uses Gemini with Google Search and hard-coded `gemini-3-flash-preview` for discovery, then Semantic Scholar title lookup for metadata. Synthesizes introduction and related work using the writer model and a Gemini system instruction, returning LaTeX. Writes `outline_v1.json`, `updated_template.tex`, `references.bib`, and `citation_map.json`. |
| [SectionWritingAgent](../methods/agents/section_writing_agent.py) | Uses the shared image wrapper with the writer model, context text, system instruction and raster figure paths. Expects LaTeX and writes `raw_draft_paper.tex`; PDF figures are named in the prompt but not attached as images. |
| [ContentRefinementAgent](../methods/agents/content_refinement_agent.py) | Uses Gemini directly for PDF-based content revision, image-based formatting review, and text-based formatting fixes. The revision parser returns a JSON-encoded object containing worklog JSON and LaTeX. Compiles and saves final LaTeX/PDF and worklogs. |
| [AgentReview](../autoraters/agent_review.py) | Called by refinement. Uses Gemini directly with paper text and review instructions; by default it runs three reviews, a meta-review, and averages valid scores. |
| [Plotting utilities](../utils/paper_banana_utils.py) | Use Gemini directly for text, example images, figure critique, generated plotting code and diagram image generation. Diagram generation uses a separate image model. |
| Standalone evaluators and helpers | [Citation priority](../autoraters/citation_f1.py), [literature quality](../autoraters/lit_review_quality.py), [side-by-side literature](../autoraters/sxs_lit_review_quality.py), and [PDF reference extraction](../utils/pdf_utils.py) use the wrapper. [Side-by-side paper quality](../autoraters/sxs_paper_quality.py) uses Gemini/OpenAI directly; [citation title extraction](../utils/content_parsing_utils.py) calls Gemini directly with a hard-coded model. |

### Defaults, parsers, and failure behavior

- The [CLI](../paper_writing_cli.py) defaults to
  `gemini-3.1-pro-preview` for writing, reflection, and plotting, and
  `gemini-3-pro-image-preview` for generated images. It defaults plotting to
  false and the research cutoff to the current month. Existing model flags
  group several agents; literature discovery ignores the writer model.
- Gemini and OpenAI JSON parsers recover some malformed JSON, including
  trailing commas. The Gemini LaTeX parser extracts a fenced block or returns
  the response as-is; the refinement parser serializes a combined JSON/LaTeX
  result as a JSON string.
- Gemini and OpenAI request helpers normally attempt up to five calls with
  backoff; Gemini exits early for certain input/400 errors. Both pipeline
  entry points retry the complete paper workflow up to three times and return
  `False` after exhaustion.
- Existing error handling is inconsistent: literature search can return no
  candidates after retries and enrichment can silently discard errors;
  section writing may return a read-error string; peer review converts errors
  to a zero-score result; refinement may retain an earlier valid PDF after
  errors. Gemini image generation may return `None`. These are current
  behaviors, not desired guarantees of the new interface.
- [Semantic Scholar lookup](../utils/scholar_utils.py) requests up to three
  title matches and can return `None` for errors or no match. Its date check
  treats a known publication date as strictly before the first day of the
  cutoff month; year-only metadata has a different rule.

## Proposed provider-neutral contract

The following defines observable requirements, not a prescribed class layout:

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
   is selected, keep existing CLI behavior and legacy model-name routing until
   a separately documented migration changes it.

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

## Future contract tests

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

## Initial adapter API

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
writing. Broad search results are screened by the configured writing model,
and only IDs returned by the search service can be selected. Relevance still
requires human review. Rate-limit retries are bounded, and configured LaTeX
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
