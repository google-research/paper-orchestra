# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

PaperOrchestra is a multi-agent pipeline that turns raw research materials (an idea doc plus an experimental log, optionally figures) into a compiled LaTeX paper for a target conference template. It is research code with a small offline test suite (`tests/`) for the LLM router and backends, and no build step.

## Setup and commands

Dependencies are managed with uv (`pyproject.toml` + `uv.lock`, Python limited to 3.11 by `requires-python`). It is not an installable package: modules are imported as top-level packages (`methods`, `utils`, ...), so run everything from the repo root.

```bash
uv sync                 # create/update .venv
uv add <pkg>            # add a dependency (updates pyproject.toml and uv.lock)
```

A TeX distribution with `pdflatex` and `bibtex` on `PATH` is required — the pipeline compiles the paper itself (`utils/pdf_utils.py:compile_latex`).

API keys go in `.env` at the repo root (gitignored). `utils/gemini_utils.py`, `utils/openai_utils.py`, `utils/claude_utils.py` and `utils/scholar_utils.py` each call `load_dotenv` at import time:
- Gemini: either `VERTEX_AI_PROJECT` + `VERTEX_AI_LOCATION`, or `GEMINI_API_KEY`
- OpenAI: `OPENAI_API_KEY`
- Claude: `CLAUDE_TOKEN` (an Anthropic API key). If it is unset, the `anthropic` SDK uses its own credentials (`ANTHROPIC_API_KEY` or an `ant auth login` profile).
- `SEMANTIC_SCHOLAR_API_KEY` (literature agent and citation autorater)
- `SMTP_EMAIL` / `SMTP_PASSWORD` (only for the Streamlit demo's email notification)

Run one paper:
```bash
uv run paper_writing_cli.py \
  --raw_materials_dir <dir> --latex_template_dir templates/cvpr2025 \
  --output_dir <out> --use_plotting true
```
`scripts/paper_writing_cli.sh` runs the same thing (from the repo root) under `nohup uv run` against `datasets/cvpr2025/papers/<PAPER_ID>/raw_materials` (the dataset is not in the repo; `datasets/` and `paper_output*` are gitignored).

Streamlit demo (spawns `paper_writing_cli.py` as a subprocess with `sys.executable`): `uv run streamlit run frontend/app.py`. Kill orphaned runs with `pkill -f paper_writing_cli.py`.

## Inputs

- `raw_materials_dir` must contain the idea file (CLI default `idea_sparse.md`) and `experimental_log.md`. Without `--use_plotting`, figures must be supplied in `raw_materials/figures/` with an `info.json` list of `{name, caption}` entries; with plotting, the PlottingAgent generates figures and writes `info.json`.
- A template dir must contain `template.tex` and `guidelines.md` (conference rules the agents read as prompt context), plus its `.sty`/`.bst` files. Add a conference by adding a folder under `templates/`.

## Architecture

Pipeline orchestration lives in `methods/paper_writer.py` (provided figures) and `methods/paper_writer_with_plotting.py` (generated figures). The two files are near-duplicates; a change to the flow usually needs to be made in both. `write_single_paper` runs the whole pipeline inside a retry loop (3 attempts, catching any exception), working in `<output_dir>`:

1. **OutlineAgent** → `outline.json`.
2. **HybridLiteratureAgent** (`literature_agent_output/`): LLM proposes candidate papers per outline section, each is verified/enriched via Semantic Scholar and filtered by `research_cutoff` (YYYY-MM), then it writes `references.bib`, `citation_map.json`, an `updated_template.tex` with intro/related-work filled in, and `outline_v1.json`. These are copied back over `outline.json` and `latex_writeup/template.tex`. In the plotting variant this step runs in parallel (ThreadPoolExecutor) with the **PlottingAgent**, which uses `utils/paper_banana_utils.py` for plot/diagram generation with critic rounds.
3. **SectionWritingAgent** → `latex_writeup/raw_draft_paper.tex`, using the outline, citation map and figure info.
4. **ContentRefinementAgent** (`content_refinement_workdir/`): compiles the draft, renders PDF page images, gets an LLM peer review score, then iteratively revises the LaTeX (up to `max_reflections`). A revision is accepted if the Overall score rises; if Overall drops, or stays equal while the sub-axis drops outweigh the gains, it reverts to the last good version and stops. Iteration history goes to `content_refinement_worklog.json`. Its output PDF is copied to `final_paper.pdf`.

`paper_writer.py` also has `run_batch_writeup` (ProcessPoolExecutor over many papers, resumable via `paper_writing_log.json`); it is not wired to the CLI.

Agents live in `methods/agents/`, with their prompt text kept separately in `methods/prompts/` (same filenames). `utils/prompt_utils.py` holds `UNIVERSAL_NO_LEAKAGE_PROMPT`, which instructs models to use only the provided materials and keep the paper anonymous; keep that constraint intact when editing prompts.

### LLM backend routing

`utils/llm_backend_utils.py` (`call_llm_with_text_prompt`, `call_llm_with_images`, `call_llm_with_pdf`, `call_llm_with_contents`) picks the provider by **substring match on the model name**: `claude` goes to Claude (`utils/claude_utils.py`, streamed, `temperature` dropped, `system_instruction` sent as `system`); `gpt`, `o1` or `o3` go to OpenAI (`utils/openai_utils.py`, which drops `temperature` and lifts `system_instruction` into a system prompt); everything else goes to Gemini (`utils/gemini_utils.py`). Responses are JSON-parsed by default (`return_json=True`). When adding a provider or model family, update the routing condition in all four functions and `get_llm_parser`.

`call_llm_with_contents` takes lists of strings and Gemini `types.Part` objects (text plus inline image/PDF bytes) and converts them for Claude and OpenAI; OpenAI gets PDFs as extracted text. The Claude backend raises refusals, cut-off replies and 4xx errors at once and retries only the rest (the SDK itself already retries 429/5xx). Claude rejects images whose bytes don't match the declared media type, so `claude_utils` detects the real type from the bytes.

Calls that still go straight to `utils/gemini_utils.py`, and so need a Gemini model whatever `--writer_model_name` says: the HybridLiteratureAgent's paper search (`_discover_candidates`, hard-coded `gemini-3-flash-preview` with Google Search; its writing step is routed and uses `--literature_model_name`, which defaults to the writer model), diagram image generation (`--image_model_name`), `utils/content_parsing_utils.py` (hard-coded `gemini-3-flash-preview`) and `autoraters/sxs_paper_quality.py`.

### Autoraters

`autoraters/` contains evaluation functions (not CLI scripts — no `__main__`): citation F1 against ground-truth references via Semantic Scholar, literature-review quality, side-by-side (SxS) paper and lit-review comparisons, and an AgentReview-style reviewer. Their prompts are in `autoraters/prompts/`. Call them from Python.

## CI and releases

- `.github/workflows/ci.yml` runs `uvx ruff check .` (rules in `pyproject.toml`: syntax errors and undefined names only), `uv sync --locked`, an import of every module except `frontend/app.py`, `paper_writing_cli.py --help`, and the offline tests (`uv run python -m unittest discover -s tests`; all LLM calls are mocked, Claude requests go through the real SDK into a fake server). Run the same commands locally before pushing.
- PR titles must be Conventional Commits with a lowercase subject (`.github/workflows/pr-title.yml`), because PRs are squash-merged and release-please reads the titles: `fix`/`perf` give a patch bump, `feat` a minor bump, `!` or `BREAKING CHANGE:` a major bump (minor while below 1.0).
- Never edit the version in `pyproject.toml`, `uv.lock`, `.github/release-please-manifest.json` or `CHANGELOG.md` by hand. The release-please config is in `.github/release-please-config.json`. release-please opens a release PR; merging it bumps them and tags `vX.Y.Z`.

## Conventions

- Every source file starts with the Google Apache-2.0 license header; keep it on new files.
- Contributions go through GitHub PRs and require the Google CLA (see `.github/CONTRIBUTING.md`).
