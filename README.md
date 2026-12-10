# <div align="center">🎻 PaperOrchestra: A Multi-Agent Framework for Automated AI Research Paper Writing</div>
<div align="center">Yiwen Song<sup>1</sup>, Yale Song<sup>1</sup>, Tomas Pfister<sup>1</sup>, and Jinsung Yoon<sup>1</sup></div>
<div align="center"><sup>1</sup>Google Cloud AI Research</div>
<br><br>

PaperOrchestra is a multi-agent framework for automated AI research paper writing. It transforms pre-writing materials (ideas and experimental logs) into LaTeX drafts and compiled PDFs, including literature synthesis and optional generated visuals, such as plots and conceptual diagrams. Generated papers require human review; successful compilation does not establish citation completeness, scientific validity, or submission readiness.

Acting like an orchestrated team of specialized agents, it handles outline generation, literature review, section writing, content refinement, and optional plotting. Individual unresolved citations produce a visibly marked incomplete draft rather than stopping the paper.

For an existing publication, a separate assessment workflow accepts a PDF and
produces page-grounded observations, related literature, and a proposed research
extension roadmap. This text-first workflow supports optional local OCR; it
does not automatically turn a conference paper into a journal manuscript.

<div align="center">
  <img src="assets/overview.png" alt="PaperOrchestra Overview" width="90%"/>
</div>

## Key Features

- **Multi-Agent Pipeline**: Orchestrates specialized agents (Outline, Literature Review, Section Writing, Content Refinement, Plotting) for end-to-end paper generation.
- **Configurable Writing Providers**: Select Gemini, OpenAI, or GitHub Copilot, including Copilot Fusion and per-agent model overrides.
- **Independent Literature Discovery**: Search with OpenAlex, Semantic Scholar, or Gemini Google Search; writing-provider selection does not imply search capability.
- **Repairable Citations and Search Reuse**: Report unresolved hints, accept user-verified local citation metadata, and persist successful lookups across runs.
- **Existing-Paper Assessment**: Assess a supplied PDF with page-grounded observations, optional local OCR, related literature, and a proposed extension roadmap; see the [assessment guide](docs/paper-assessment.md).
- **Visuals Generation**: Gemini plotting can generate plots and conceptual diagrams; non-plotting workflows can use supplied figures.
- **LaTeX Automation**: Generates manuscripts using target conference templates, compiles PDFs, and visibly marks drafts with unresolved citations.

## Installation

1.  **Environment Setup**: The project relies on a Conda environment named `paper_orchestra`. You can set up a similar environment with Python 3.11 and install the required dependencies.
    ```bash
    conda create -n paper_orchestra python=3.11
    conda activate paper_orchestra
    pip install -r requirements.txt
    ```

2.  **Environment Variables**: Create a `.env` file in the root of the project and add your API keys:
    ```env
    # Add keys if you have them, otherwise leave them empty
    # You need to specify related keys if you want to use the model
    # For example, if you want to use Gemini models, you need to specify either VERTEX_AI_PROJECT and VERTEX_AI_LOCATION, or GEMINI_API_KEY
    # If you want to use OpenAI models, you need to specify OPENAI_API_KEY
    
    SEMANTIC_SCHOLAR_API_KEY=your_semantic_scholar_api_key
    # OPENALEX_API_KEY=your_optional_openalex_api_key
    # LITERATURE_SEARCH=openalex
    # LLM_PROVIDER=copilot
    # LLM_TIMEOUT=1500  # seconds per model attempt; default is 25 minutes
    OPENAI_API_KEY=your_openai_api_key
    VERTEX_AI_PROJECT=your_vertex_ai_project
    VERTEX_AI_LOCATION=your_vertex_ai_location
    GEMINI_API_KEY=your_gemini_api_key

    # if you want to run demo and send emails to yourself at the end, set these 2 fields as well
    SMTP_EMAIL=your_email
    SMTP_PASSWORD=your_password
    ```

    Configure only the credentials needed for your chosen providers. Copilot
    uses its own authentication rather than a Gemini/OpenAI API key; see
    [Copilot setup](#copilot-setup-and-verification). Keep `.env` private.

3.  **PDF Compilation**: Install local `pdflatex` and `bibtex` executables and
    the LaTeX packages required by the chosen template. Python dependencies
    alone do not provide a complete LaTeX installation. These tools are needed
    for paper generation, not existing-paper assessment.

4.  **Optional Assessment OCR**: Embedded-text PDFs need no OCR installation.
    To enable `--ocr auto` for assessment, install local Tesseract and its English
    language data; see [OCR setup and limitations](docs/paper-assessment.md#optional-ocr-and-coverage-limits).
    No hosted OCR service or additional Python package is required.

## Dataset

The dataset used for paper generation is **not included** in this code repository. It will be released separately at a later date.
Once available, you should download the dataset and place it under the `datasets/` directory.

## Usage

Choose the workflow that matches your input:

| Goal | Entry point | Required research input | Output |
| --- | --- | --- | --- |
| Write a new paper draft | [Writing CLI](paper_writing_cli.py) | Ideas, experimental log, LaTeX template | LaTeX and compiled draft PDF |
| Assess an existing paper | [Assessment CLI](paper_assessment_cli.py) | Source PDF | Assessment report, evidence artifacts, proposed extension roadmap |

### Assessing an existing paper

```bash
python paper_assessment_cli.py \
  --paper_pdf /research/source/conference_paper.pdf \
  --output_dir /research/assessment/run_001 \
  --llm_provider copilot \
  --llm_model fusion \
  --literature_search openalex
```

Use a **new output directory** for every run. OCR is off by default; add
`--ocr auto` for opt-in local text recovery. Optional inputs include
`--research_context`, `--publication_date`, and `--journal_guidelines`.
No LaTeX template or experimental log is required.

Read `assessment_report.md` alongside `run_status.json` and the structured
evidence artifacts. Exit `0` means complete within the documented text-first
scope, `2` means a partial report (or invalid argument syntax), and `1` means a
workflow failure. Prior artifacts are retained after later-stage failures.
Assessment is chunk-scoped, uses abstract-only literature evidence, and requires
human verification of scientific conclusions and visual content.

See the [assessment guide](docs/paper-assessment.md) for all options, outputs,
OCR setup, data handling, and troubleshooting. The Streamlit UI still launches
the writing workflow only.

The following bash-script example, writing arguments, and draft outputs describe
paper generation, not assessment.

### Using the Bash Script
```bash
./paper_writing_cli.sh
```

### Using the Python CLI directly
```bash
python paper_writing_cli.py \
  --raw_materials_dir /path_to_your_raw_materials/ \
  --latex_template_dir /path_to_your_latex_template/ \
  --output_dir /path_to_your_output_folder/ \
  --use_plotting false
```

Supply existing figures for the non-plotting path. To generate figures with
Gemini instead, use `--use_plotting true`; this is not supported with Copilot
or OpenAI writing.

### Key Arguments
*   `--raw_materials_dir`: (Required) Directory containing the raw materials (e.g., idea and experimental log).
*   `--latex_template_dir`: (Required) Directory containing the LaTeX template (e.g., `templates/cvpr2025`).
*   `--output_dir`: Directory to output the generated paper. If not specified, an automatic folder with a timestamp is created.
*   `--idea_filename`: Idea document filename (CLI default: `idea_sparse.md`).
*   `--experimental_log_filename`: Experimental log filename (default: `experimental_log.md`).
*   `--research_cutoff YYYY-MM`: Only use literature verified before the first
    day of this month; defaults to the current month.
*   `--use_plotting`: Enable the plotting agent workflow to generate figures from code (Default: `False`).
*   `--writer_model_name`: LLM for writer and literature agents.
*   `--reflection_model_name`: LLM for reflection agents.
*   `--llm_provider`: Explicit writing provider (`gemini`, `openai`, or `copilot`).
*   `--llm_model`: Default model for the selected provider.
*   `--llm_timeout SECONDS`: Model request timeout per attempt (default:
    `1500`, or 25 minutes). Overrides `LLM_TIMEOUT` in the environment and `.env`.
*   `--llm_agent_model AGENT=MODEL`: Override `outline`, `literature`, `section`,
    `review`, `refinement`, or `formatting`; repeat for multiple agents.
*   `--llm_fusion_tier`: Optional Copilot Fusion tier (`standard`, `high`, or `max`).
*   `--literature_search`: Select `semantic_scholar`, `openalex`, or
    `gemini_google` independently of the writing provider.
*   `--refresh_literature_cache`: Bypass saved literature responses and replace
    them with fresh successful responses.
*   `--clear_literature_cache`: Delete saved literature-response entries before
    starting the run.

### Outputs and draft status

The CLI copies inputs into `<output_dir>/raw_materials/`. A successful run
produces the outputs below; failures can leave intermediate files and a
citation report without a final PDF.

| Output under `<output_dir>/` | Purpose |
| --- | --- |
| `final_paper.pdf` | Compiled paper; the filename does **not** mean submission-ready. |
| `outline.json` | Updated outline with citation candidates and unresolved-citation locations. |
| `literature_agent_output/references.bib` | Bibliography for enriched papers available to the writers; not all retrieved papers are necessarily cited. |
| `literature_agent_output/citation_map.json` | Citation keys, metadata, abstracts, and available abstract provenance. |
| `literature_agent_output/unresolved_citations.json` | Citation status and repair details, persisted even if a later stage fails. |
| `latex_writeup/raw_draft_paper.tex` | Full draft before refinement. |
| `content_refinement_workdir/final_refined_paper.tex` | Exported refined source, retaining draft warnings from the accepted compiled candidate. |

When the citation report has unresolved entries, the PDF is an **incomplete
draft** with visible warnings and citation-needed markers. A hint can occur in
multiple sections, so report-entry counts can exceed the number of unique
citation IDs. Fix missing evidence using [local citation repair](#unresolved-citations-and-local-repair).

Refinement and formatting retain the marked source used for the accepted PDF,
so exported LaTeX also carries the deterministic draft warning and unresolved
list. Preserve the citation report when independently recompiling or distributing
the source; warnings do not replace evidence repair.

### Interactive Demo

We provide an interactive Streamlit demo for the paper generation pipeline. For instructions on how to run and use it, please refer to the [README.md](frontend/README.md) in the `frontend` directory.

### Offline baseline tests

After installing the project dependencies, run:

```bash
python -m unittest discover -s tests -v
```

The tests mock provider and search calls; they do not require API credentials.
See the [backend contract and legacy baseline](docs/llm-backend-contract.md).

### Selecting a writing provider

Set `LLM_PROVIDER=copilot`, `gemini`, or `openai` in the project-root `.env`
to select a provider. The process environment overrides `.env`, and
`--llm_provider` overrides both for a run. With no provider selected, the
legacy model-name routing and defaults remain in effect. Invalid values fail.
Models resolve in this order: agent override, writer/reflection stage override
(`--writer_model_name` / `--reflection_model_name`), `--llm_model`, then the
provider default. Gemini has a default; Copilot and OpenAI require explicit
models. Fusion is an explicit Copilot model choice, not a provider default.

Configured model requests default to **25 minutes (1,500 seconds) per attempt**.
Set a different timeout in the project-root `.env`:

```dotenv
LLM_TIMEOUT=1500
```

Precedence is `--llm_timeout` > process `LLM_TIMEOUT` > `.env` `LLM_TIMEOUT` >
the 1,500-second default. Values must be positive, finite numbers of seconds.
For example, `--llm_timeout 1800` allows 30 minutes per attempt. An explicit
timeout also opts CLI runs without a selected provider into the configured
adapter path, retaining model-name provider routing. It applies to all configured
writing, review, refinement, and formatting requests, not literature-service HTTP
calls, capability checks, or LaTeX compilation. Retries remain bounded at five
attempts, so repeated timeouts can take roughly 125 minutes plus backoff at the
default; this is not a 25-minute limit for the whole workflow.

For example, after [authenticating with Copilot](#copilot-setup-and-verification):

```bash
python paper_writing_cli.py \
  --raw_materials_dir /path/to/materials \
  --latex_template_dir templates/cvpr2025 \
  --output_dir ./paper_output_copilot \
  --idea_filename idea_sparse.md \
  --llm_provider copilot --llm_model fusion \
  --literature_search openalex --llm_timeout 1500 \
  --use_plotting false
```

The command runs outline generation, discovery and literature synthesis,
section writing, review/refinement, formatting, and PDF compilation with live
services. It can incur provider usage and sends research materials to the
selected writing provider and search service.

### Selecting literature discovery

Set `LITERATURE_SEARCH=openalex` or `LITERATURE_SEARCH=semantic_scholar` in
`.env` to select literature discovery. `--literature_search` overrides the
process environment, which overrides `.env`. When unset, Copilot and OpenAI
default to Semantic Scholar; Gemini and legacy runs default to Gemini Google
Search. Google Search requires Gemini access and still uses Semantic Scholar
for enrichment.

OpenAlex and Semantic Scholar receive search queries derived from the research
materials. Both allow access without a key, subject to shared rate or usage
limits. For OpenAlex, `OPENALEX_API_KEY` is optional and its API has usage
budgets and potentially paid usage; see [OpenAlex pricing](https://help.openalex.org/access/pricing/).
Records without a verifiable date before the cutoff are excluded. Broad-search
records without an abstract are skipped. For a required OpenAlex citation
without an abstract, the workflow requests the linked arXiv paper's first
version and checks its identity and date before using the abstract. If it cannot
verify an abstract, that citation is reported as unresolved; it does not switch
search providers. The arXiv request discloses the public paper ID and may reveal
research interests. The selected writing model screens broad results for
relevance and selects targeted citations from returned records; its
judgment is not a guarantee of relevance, so review citations manually.
If a targeted search finds no match, the writing model may use the idea and
experimental log to create a shorter query for one additional search with the
same provider. The original hint is still used to verify the selected result;
unresolved citations are logged as errors and omitted from the bibliography.
Rate-limited requests are retried with bounded delays; unsuccessful discovery
service requests still fail visibly without switching providers. This selection
applies to the paper-writing workflow and the separate assessment workflow,
not the standalone citation evaluator. The writing-specific relevance selection
and targeted-query repair described above are not assessment behavior; see the
[assessment discovery contract](docs/paper-assessment.md#models-discovery-and-dates).
Provider selection never automatically falls back to another search service.

### Unresolved citations and local repair

This local-manifest repair mechanism applies to paper writing. Assessment
records its own citation misses but does not ingest `local_citations.json`.

A missing citation match or unverifiable abstract no longer stops paper writing.
The workflow logs an `ERROR` with a stable citation ID and writes
`<output_dir>/literature_agent_output/unresolved_citations.json` immediately,
even if a later writing stage fails. The report includes the hint, affected
section, outline location, and diagnostic details. Treat it as sensitive research
data. Authentication, exhausted quota/rate limits, service/network failures, and
malformed model/provider responses still stop the run; they are not citation misses.

Writers are instructed to mark affected passages with `[citation needed: ID]`,
never invented references. Section writing and every refinement compilation also
deterministically add a draft warning and an unresolved-citation list to the
PDF, even if a model omits the markers. The output remains named
`final_paper.pdf` for compatibility, but **it is an incomplete draft, not
submission-ready**, whenever the report contains unresolved citations.

To repair a citation on the next run, put `local_citations.json` in the input
raw-materials directory. Supply a JSON array with verified metadata:

```json
[
  {
    "hint": "Exact hint copied from unresolved_citations.json",
    "title": "Verified paper title",
    "authors": ["Verified Author"],
    "year": 2020,
    "abstract": "Replace this with the verified abstract.",
    "verified": true
  }
]
```

Replace the example values with evidence you have checked. `verified: true` is
your attestation, not automatic claim verification. Hint matching ignores case
and surrounding whitespace, not different wording; update the hint if a new
outline changes it. Matched local records bypass remote lookup and generate
BibTeX automatically. Optional fields: `venue`, `url`, `publication_date`
(`YYYY-MM-DD`, agreeing with `year`), and `pdf` (a path inside the input
raw-materials directory). If supplied, the PDF must contain the provided title
and abstract; image-only PDFs need text extraction/OCR before use. Its full text
is not automatically supplied to writers or treated as support for all claims.
The research cutoff still applies: papers from the cutoff year need an exact
publication date before the cutoff month. Invalid local manifests fail explicitly.
Supply bibliographic text as plain text, not pre-escaped LaTeX: generated BibTeX
escapes special characters in text fields and disambiguates keys without regard
to capitalization.

### Reusing literature searches

Successful OpenAlex/Semantic Scholar responses (including empty results) and verified arXiv
abstract enrichment are saved immediately in the project-local
`.literature_cache/`, including during runs that later fail. Subsequent runs reuse
matching provider/request results, but reapply cutoff filtering and model
selection. Failed requests and model relevance judgments are not cached.
Gemini Google Search combines retrieval with model candidate selection, so that
step runs again in paper writing; its Semantic Scholar enrichment responses can still be reused.
Enrichment requires an exact normalized title and matching year, rather than a
fuzzy title substitution. Ambiguous identities become unresolved citations.
This is response reuse, not a workflow checkpoint/resume mechanism.

Use `--refresh_literature_cache` to bypass saved responses and replace them with
fresh successes, or `--clear_literature_cache` to delete saved response entries
before a writing run. Assessment also supports refresh and caches its Google
title candidates, but does not offer the clear flag; see its
[cache behavior](docs/paper-assessment.md#models-discovery-and-dates).
Corrupt entries fail explicitly; refresh or clear them to recover.
The cache is gitignored but contains potentially sensitive titles and abstracts.
Do not share it. No API credentials are stored in cache keys or payloads.

### Figures and compiled PDFs

This section describes paper generation; assessment instead sends extracted text
and uses local OCR only when enabled.

The configured non-plotting workflow sends figures as images. For Copilot and
OpenAI, PDF pages are rendered into PNG images for refinement: their visual
layout is retained but native PDF structure and text semantics are not.
Gemini's configured path uses native PDF input. Model image support may be
unknown until a request is made. Local `pdflatex` and `bibtex` are required
for PDF compilation. Configured workflows fail on compiler errors without
printing compiler output, which can contain research text. The frontend offers
provider and model selection and launches the same CLI.

### Optional plotting and evaluators

Plotting remains Gemini-only: Copilot and OpenAI plotting are rejected before
the workflow starts, and their image generation is not supported. Configured
Gemini plotting uses `--plotting_model_name` for text and
`--image_model_name` for diagram generation. Plotting executes
model-generated Python code with the application's local permissions; use it
only in an appropriately isolated environment with trusted inputs.

Standalone evaluators can use an explicit `WorkflowConfig`; they use its
`review` model (agent override, reflection stage, then default). Existing calls
without a configuration retain legacy routing. For example:

```python
from autoraters.lit_review_quality import rate_single_paper
from utils.workflow_config import resolve_workflow_config

config = resolve_workflow_config(provider_override="copilot", default_model="fusion")
rating = rate_single_paper("paper.pdf", workflow_config=config)
```

The citation, literature-quality, and side-by-side evaluator batch functions
also accept `workflow_config`. For Copilot and OpenAI, PDF evaluators send
rendered page images instead of native PDFs; Gemini receives native PDFs.
OpenAI PDF evaluation also includes extracted paper text, as in the legacy
OpenAI evaluators.
Configured evaluator batches run sequentially, ignoring `max_workers`, because
PyMuPDF does not support multithreading. Do not run PDF-processing calls
concurrently in threads.
Automatic output/cache filenames distinguish configured provider, review model,
and Fusion tier. If supplying an explicit output or cache path, keep results
from different configurations separate. Citation evaluation sends extracted
titles to Semantic Scholar. Explicit configured failures are surfaced rather
than converted to empty ratings. Optional workflows have offline regression
coverage but have not been verified live with these provider paths.

### Copilot setup and verification

The pinned Microsoft Copilot SDK requires Python 3.11 or newer. After installing
dependencies, prepare its runtime and authenticate with GitHub Copilot:

```bash
python -m copilot download-runtime --in-process
gh auth login
```

The SDK can also use existing Copilot CLI credentials or supported token
environment variables; see the [SDK authentication documentation](https://github.com/microsoft/copilot-sdk/blob/main/docs/auth/README.md).
An authenticated GitHub account is not proof of Copilot entitlement or model
access. Runtime downloads require network access. Models and Fusion tiers
depend on the account, policy, and runtime.

For an explicitly opted-in live smoke test, choose an available model:

```bash
COPILOT_LIVE_TEST=1 COPILOT_TEST_MODEL=fusion \
  python -m unittest discover -s tests -p test_llm_adapters.py -v
```

Optionally set `COPILOT_TEST_FUSION_TIER=standard`, `high`, or `max` when
using `fusion`. The smoke test sends a fixed, non-research prompt to Copilot
and may incur usage or charges. Other offline tests do not contact providers.
Fusion text and a synthetic image have been checked with one account; other
models and tiers have not been verified.

#### Live verification snapshot: 2026-12-09

The complete **non-plotting Copilot Fusion + OpenAlex** workflow was run with
the public [CVPR demo materials](frontend/examples/cvpr_example.json), the
CVPR 2025 template, a `2026-12` research cutoff, and `--llm_timeout 1500`.
Outline, literature, section writing, review, refinement, formatting, and local
PDF compilation all executed against real services:

- The run retrieved 47 enriched paper records and produced a seven-page PDF
  citing 20 references, with no undefined-citation warnings.
- Seven unique unresolved citation hints appeared in 18 section-specific
  report entries. Their IDs and the incomplete-draft warning were verified in
  the PDF; citation misses did not abort the run.
- Successful search/enrichment responses persisted in the project cache.
- The run exposed an exported-source warning mismatch. Subsequent offline
  regressions verify corrected exports after both refinement and formatting;
  previously generated outputs are not retroactively changed.

An earlier run reached literature synthesis but exhausted five attempts at the
former 60-second timeout. The successful full run used the new 25-minute
per-attempt timeout. This verifies completion for one account and sample, not
general paper quality, all models/tiers, the Streamlit UI, plotting, or standalone
evaluators. The offline snapshot at the time was 130 passing tests and one
opt-in live test skipped; live runs are reported separately.

Fusion routing can vary between runs, affecting reproducibility, latency, and
usage or cost; actual model attribution is logged only when exposed.
The adapter disables tools, custom instructions, skills, hooks, and memory for
its Copilot sessions, and does not approve permission requests. The Copilot
runtime may still persist session data locally. Requests and research material
sent through an adapter are transmitted to the selected provider; inspect the
provider's data handling policies before sending sensitive material. Literature
queries are also transmitted to the selected search service.

## Contributor Workflow

For a separate research project, use the new
[paper-orchestra-writing Copilot skill](docs/copilot-skill.md): install the
skill into a research project, configure a shared engine installation, scaffold
research inputs, and invoke the existing writing pipeline through Copilot.
For an existing PDF, use the separate
[paper-orchestra-assessment Copilot skill](docs/copilot-assessment-skill.md)
to run assessment and extension planning with the same shared engine.
The CLI and Streamlit application remain available unchanged.

Implementation tasks finish with an automatic OCR review-and-fix loop, even when
no commit is requested. See the [Copilot workflow instructions](.github/copilot-instructions.md)
for the required review, validation, coverage reporting, and pre-commit gate.
This is an agent workflow, not a Git hook or CI check.

## Project Structure

*   [paper_writing_cli.py](paper_writing_cli.py): Existing draft-generation entry point.
*   [paper_assessment_cli.py](paper_assessment_cli.py): Existing-publication assessment entry point.
*   [methods/](methods/): Separate writing and assessment orchestrators, with agents in `agents/` and corresponding instructions in `prompts/`.
*   [methods/paper_assessor.py](methods/paper_assessor.py): Assessment stages, artifact persistence, status tracking, and deterministic report rendering.
*   [utils/document_ingestion.py](utils/document_ingestion.py): Page-preserving extraction and optional local OCR; independent of the existing writing PDF loader.
*   [utils/](utils/): Shared model routing, scholarly search, literature caching, and PDF utilities.
*   [autoraters/](autoraters/): Standalone evaluation scripts; distinct from the source-assessment agents.
*   [frontend/](frontend/): Streamlit interface for paper generation.
*   [templates/](templates/): LaTeX templates for target conferences.
*   [tests/](tests/): Offline regression tests, including assessment and OCR failure cases.

For assessment stage ownership and model roles, see the
[workflow architecture](docs/paper-assessment.md#workflow-and-implementation).

## Citation

If you find this repo or our paper helpful, please cite it as follows:

```bibtex
@article{song2026paperorchestra,
  title={PaperOrchestra: A Multi-Agent Framework for Automated AI Research Paper Writing},
  author={Song, Yiwen and Song, Yale and Pfister, Tomas and Yoon, Jinsung},
  journal={arXiv preprint arXiv:2604.05018},
  year={2026}
}
```

# Disclaimer

This is not an officially supported Google product.
