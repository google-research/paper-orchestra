# LLM backend migration plan

## Implementation status: 2026-12-09

This is the historical delivery plan. For current behavior and configuration,
use the [backend contract](./llm-backend-contract.md) and
[README](../README.md#selecting-a-writing-provider).

- Gemini, OpenAI, and Copilot adapters are integrated into configured core
  workflows. Provider selection is independent of model and search selection;
  Copilot Fusion and per-agent model overrides are available.
- OpenAlex, Semantic Scholar, and Gemini Google Search are independently
  selectable. Individual citation misses now produce repairable incomplete
  drafts, while authentication, service, and exhausted rate-limit failures
  remain fatal without automatic provider switching.
- Local citation manifests and optional PDF evidence support later repair.
  Successful literature responses and verified enrichment persist across runs;
  this is search reuse, not pipeline resume.
- Configured model timeouts resolve from CLI, environment, then `.env`, with a
  default of 1,500 seconds (25 minutes) per attempt and up to five attempts.
- The non-plotting Copilot Fusion + OpenAlex path completed a full live CVPR
  example run, including review/refinement and PDF compilation. The resulting
  PDF was correctly marked as an incomplete draft. See the
  [verification snapshot](../README.md#live-verification-snapshot-2026-12-09).
- Accepted refinement/formatting revisions retain the marked compiled LaTeX for
  export; offline regressions cover the source/PDF warning mismatch found live.
  Gemini Google candidate judgments are rerun, while underlying Semantic Scholar
  enrichment responses can be reused. Optional plotting and standalone
  evaluator provider paths have offline coverage but remain unverified live.
- Copilot/OpenAI plotting and a dedicated Claude adapter remain unsupported.

## Goal and scope

Make the paper-writing pipeline usable with GitHub Copilot, without Gemini
credentials, while retaining the existing Gemini and OpenAI integrations.
Separate provider selection from model selection and route agents through a
provider-neutral backend. Design the interface so another provider, such as
Claude, can be added as a dedicated adapter.

The first delivery target is the complete paper-writing workflow with plotting
disabled, including literature search, section writing, review, refinement, and
PDF compilation, preceded by baseline tests and contract work. Subsequent
milestones cover optional plotting and standalone evaluators. This is a staged
delivery plan, not a claim that all providers offer identical capabilities. A
Claude adapter is future work, not a requirement for the first delivery target.

This plan does not include adapting prompts to a new research domain.

## Organization and work tracking

- Keep the existing agent, prompt, and frontend organization. Do not undertake
  a broad directory reorganization or add an agent framework as a prerequisite.
- Add provider adapters where the migration needs them. Consolidate the
  duplicated pipeline entry points only if a concrete need arises during the
  work; otherwise keep both paths consistent and verify both.
- Track each implementation milestone as a separate GitHub issue, linking
  related issues and dependencies as described in
  [Copilot instructions](../.github/copilot-instructions.md).

## Baseline before migration

- [LLM backend utilities](../utils/llm_backend_utils.py) provide a partial
  Gemini/OpenAI wrapper, choosing the provider by model-name substrings.
- The [outline](../methods/agents/outline_agent.py),
  [literature](../methods/agents/literature_review_agent.py), and
  [refinement](../methods/agents/content_refinement_agent.py) agents call
  Gemini directly. Literature discovery hard-codes a Gemini model and Google
  Search; Semantic Scholar is used afterward to enrich candidates.
- [AgentReview](../autoraters/agent_review.py) is called by the core
  refinement workflow and also calls Gemini directly.
- [Plotting utilities](../utils/paper_banana_utils.py) use Gemini for text,
  images, and image generation. Some standalone evaluation utilities also
  call providers directly.
- The [CLI](../paper_writing_cli.py) and [frontend](../frontend/app.py) pass
  model names but do not select a provider explicitly. The plotting and
  non-plotting pipeline entry points duplicate orchestration and must remain
  consistent.
- The initial migration added focused offline baseline tests and an explicit
  adapter API. Core and optional workflows use that API when configured;
  Copilot and OpenAI plotting remain unsupported and optional workflows have
  not been live-verified. No linter is currently configured.

## Design

1. Define a small provider-neutral request/response contract covering system
   instructions, text, image and PDF inputs, structured or text responses,
   model selection, and errors. Keep parsing and validation of the JSON,
   LaTeX, and combined JSON/LaTeX outputs consistent with current callers.
2. Provide distinct Gemini, OpenAI, and Copilot adapters behind the common
   interface. Keep provider-specific SDK types and authentication inside
   adapters; do not infer a provider from a model name when an explicit
   provider is selected.
3. Treat search and image generation as explicit capabilities, not as features
   every text model has. Check required capabilities before a workflow starts
   and report unsupported combinations clearly. Do not silently substitute a
   different provider, omit images, or bypass a search.
4. Separate literature discovery from writing so that the search implementation
   can vary independently. Retain Gemini's Google Search behavior for existing
   Gemini users. For Copilot, first verify an available and appropriately
   permitted search tool; if unavailable, implement and validate a suitable
   scholarly-search alternative. Keep Semantic Scholar enrichment, cutoff
   filtering, citation mapping, and artifact formats.
5. Account for the Copilot SDK's asynchronous client and session lifecycle
   within the existing synchronous pipeline, including concurrent literature
   tasks. Ensure sessions are closed, failures propagate, and no event loop is
   started in an already running loop.
6. Preserve current CLI/model defaults and existing Gemini/OpenAI behavior
   unless the user explicitly selects a new backend. Introduce explicit
   provider configuration and pass it consistently through both pipeline
   variants and the frontend. Document how stage-specific models map to the
   selected provider.

### Provider and model configuration

- Let the project-root `.env` set the default writing provider with
  `LLM_PROVIDER`. An explicit `--llm_provider` CLI option overrides it for
  one run; an already-set process environment variable takes precedence over
  the `.env` value. Resolve configuration consistently before starting either
  pipeline variant, including runs launched from the frontend.
- If no provider is selected through the CLI, environment, or `.env`, retain
  the existing CLI defaults and legacy model-name routing. A configured
  provider is explicit even when it comes from `.env`; do not infer a different
  provider from the model name. Reject an invalid explicit provider rather
  than falling back.
- Keep provider selection separate from model selection. An explicitly supplied
  model flag remains an override, but the CLI's implicit Gemini model defaults
  must not be treated as user choices when a different provider is selected.
  Use the selected provider's documented default or require an explicit model
  if it has no default.
- Configure literature discovery independently of the writing provider.
  Preserve the existing Gemini Google Search path for legacy runs, and do not
  silently use Gemini search for a Copilot run: the Copilot core workflow must
  work without Gemini credentials or network calls.
- Keep `.env` out of version control. Document non-secret configuration
  examples separately from provider authentication and do not log credentials
  or research inputs.

- Select a provider for the run and allow a default model or routing choice,
  with optional stage and agent overrides. Resolve choices in this order:
  agent override, stage override, run default, then the documented default for
  that provider. Keep existing model flags and their behavior compatible.

### Copilot Fusion

- Offer Copilot Fusion as an explicit Copilot model choice, not a new default
  or a separate provider. The
  [Copilot Python SDK](https://github.com/microsoft/copilot-sdk/blob/main/python/README.md)
  documents `model="fusion"` and optional `standard`, `high`, and `max` tiers.
  Tier support is experimental and depends on the SDK/runtime version, account,
  and policies; validate availability and report errors rather than silently
  falling back.
- Keep fixed model selection available, including stage overrides, and accept
  new model identifiers without requiring application changes. Validate
  availability and required capabilities with the selected provider.
  Search, PDF, image input, and image generation still require separate
  capability checks; Fusion does not guarantee them.
- Record the selected provider, model or Fusion mode, tier, and stage. Record
  actual routed models only when the SDK exposes them. Do not log prompts or
  credentials for this purpose. Explain that routing may vary between runs
  and affect reproducibility, cost, and latency.

## Implementation milestones

### 1. Baseline and contract

- Establish a minimal automated test setup and add focused offline baseline
  tests before refactoring. Mock provider and search calls; cover the
  observable request and output behavior used by the core workflow and both
  pipeline entry points, without requiring credentials or live services.
- Inventory existing request shapes, call sites, parsers, retries, defaults,
  and output artifacts. Record important agent inputs, outputs, and errors so
  the migration can preserve their contracts.
- Define the contract, provider selection, capability checks, and error
  behavior. Document how unsupported inputs and provider failures are reported.
- Verify: run the baseline tests against the existing implementation before
  refactoring. Contract tests exercise system prompts, text, structured results,
  image/PDF handling, unsupported capabilities, and provider selection as those
  interfaces are introduced.

### 2. Existing adapters and Copilot adapter

- Encapsulate existing Gemini and OpenAI integrations as adapters without
  changing their observable defaults or output formats.
- Add the Copilot SDK dependency, runtime setup, authentication and session
  handling. Confirm available models and permissions for the target account;
  do not assume search, PDF, image, or image-generation support.
- Support explicit Fusion selection and fixed models, including available
  Fusion tiers. Verify the SDK/runtime behavior and expose useful model
  attribution where available.
- Configure only the tools and permissions needed for the workflow; avoid
  blanket permission approval. Explain that research inputs may be sent to
  selected providers and search services, and avoid logging credentials or
  sensitive input.
- Verify: mocked adapter tests cover requests, response parsing, cleanup,
  authentication errors, retries and failures; an opt-in authenticated smoke
  test checks the configured Copilot model.

### 3. Copilot core workflow

- Migrate outline generation, literature discovery and synthesis, section
  writing, AgentReview, content refinement, and formatting calls to the shared
  interfaces. Remove Gemini-specific types and hard-coded models from these
  callers.
- Implement the selected Copilot-compatible literature discovery strategy.
  Preserve the distinction between broad searches and targeted citations and
  make failed discovery or enrichment visible rather than reporting a
  successful search with silently incomplete results.
- Support the actual image/PDF inputs used by the core workflow or fail
  explicitly before execution. If a text-extraction or image-rendering
  alternative is chosen, document and test any loss of visual context.
- Resolve `.env`, process environment, and CLI provider settings and thread
  them through both pipeline variants and the frontend. Keep existing
  invocations compatible; distinguish explicitly supplied model flags from
  legacy defaults, including values automatically passed by the frontend.
  Apply and test model selection precedence, including stage and agent
  overrides.
- Expose stage failures and selected provider/model metadata without logging
  research prompts or credentials; do not mask failures as successful runs.
- Verify: a deterministic, mocked end-to-end run produces the expected
  outline, bibliography, citation map, LaTeX and final-PDF workflow without
  any Gemini calls or credentials. Run an opt-in live Copilot smoke test with
  user-provided sample materials, approved search access and local LaTeX
  tools; check the resulting citations and PDF manually. Record any unavailable
  external prerequisite rather than claiming the live test passed.

### 4. Optional workflows and additional providers

- Migrate plotting utilities, remaining PDF/content helpers, and standalone
  evaluators to shared interfaces. Preserve Gemini plotting and evaluation
  behavior; gate unsupported Copilot capabilities with actionable errors.
- Validate plotting and image-generation support separately; do not claim
  Copilot plotting works until its required capabilities are verified.
- Add a Claude adapter only when its required authentication, capabilities and
  desired workflow scope are established. Reuse the same contract tests.
- Verify: focused offline regression tests cover plotting and evaluator paths;
  provider-specific live tests remain opt-in.

### 5. Documentation and release checks

- Update the README and frontend instructions with provider selection,
  supported capabilities, authentication, runtime setup, search behavior,
  limitations, and examples. Document Fusion selection, tier availability,
  model overrides, `.env` and CLI precedence, and routing's cost and
  reproducibility implications. Document that PDF compilation requires local
  LaTeX tools.
- Run the focused test suite and CLI/frontend smoke checks; compare existing
  Gemini defaults and output artifacts against the baseline. Clearly separate
  offline test results from live-provider verification.

## Acceptance criteria

- With Copilot selected, the non-plotting workflow can complete with no
  Gemini credentials or Gemini network calls, given working Copilot access,
  search access, sample materials, and local LaTeX dependencies.
- Existing Gemini and OpenAI configurations retain their documented behavior;
  provider selection does not depend on ambiguous model-name matching.
- The project `.env` can select the provider, an explicit CLI provider wins
  for one run, and the process environment takes precedence over `.env`.
  Unset provider selection preserves legacy behavior; invalid explicit values
  fail visibly.
- Users can explicitly choose Fusion or a fixed Copilot model and override
  models for stages or agents; precedence, unsupported choices, and observable
  routing metadata are tested without applying implicit Gemini model defaults
  to another explicitly selected provider.
- Literature discovery is independently configurable, performs a real
  configured search, applies the cutoff, produces verifiable citations, and
  surfaces search/enrichment failures.
- Required multimodal inputs and structured outputs are handled faithfully or
  rejected explicitly; unsupported functionality is never silently skipped.
- Tests cover both successful and failing adapter paths, and documentation
  states which providers and optional workflows have actually been verified.
- Baseline tests run offline before refactoring; both pipeline entry points
  remain covered and consistent. No broad reorganization or agent framework is
  required to deliver the migration.
