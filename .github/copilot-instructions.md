# Copilot Instructions

PaperOrchestra: multi-agent pipeline that turns raw research materials (idea + experimental log) into a compiled LaTeX paper/PDF. Offline baseline tests use Python's `unittest`; no linter is configured.

## Work tracking

- Use GitHub issues, not Jira, to track features and implementation work.
- For a multi-step plan, track each implementation step in a separate GitHub issue and link related issues and dependencies.
- Prefer the `gh` CLI for GitHub issue operations.

## Run

```bash
conda create -n paper_orchestra python=3.11 && conda activate paper_orchestra
pip install -r requirements.txt

python paper_writing_cli.py --raw_materials_dir <dir> --latex_template_dir templates/cvpr2025 \
  --output_dir ./paper_output_x --use_plotting true      # or ./paper_writing_cli.sh
streamlit run frontend/app.py                            # demo UI (spawns paper_writing_cli.py as a subprocess)
python -m unittest discover -s tests -v                 # offline baseline tests
```

- API keys come from a root `.env` (`GEMINI_API_KEY` or `VERTEX_AI_PROJECT`/`VERTEX_AI_LOCATION`, `OPENAI_API_KEY`, `SEMANTIC_SCHOLAR_API_KEY`). `.env`, `datasets/`, `paper_output*`, `*.log` are gitignored.
- The final PDF needs a local `pdflatex` + `bibtex` (see `utils/pdf_utils.py`).
- Running the pipeline needs live LLM/Semantic Scholar calls; there is no way to validate end-to-end offline.

## Architecture

`paper_writing_cli.py` lazily imports one of two entry points, chosen by `--use_plotting`:
`methods/paper_writer.py` or `methods/paper_writer_with_plotting.py`. Both expose `write_single_paper(...)` (plus batch helpers `process_paper_task` / `run_batch_writeup`) and are kept in sync by duplication — changes to pipeline steps usually must be made in both files.

Pipeline steps (each is a class in `methods/agents/`, with its prompts in the same-named file under `methods/prompts/`):
1. `OutlineAgent` → `outline.json`
2. `HybridLiteratureAgent` (in parallel with `PlottingAgent` in the plotting variant) → `literature_agent_output/` (`outline_v1.json`, `updated_template.tex`, `references.bib`, `citation_map.json`); these are copied back over the outline and the `latex_writeup/` template files
3. `SectionWritingAgent` → `raw_draft_paper.tex`
4. `ContentRefinementAgent` (reflection loop, `max_reflections=3`) → compiled PDF, copied to `<output_dir>/final_paper.pdf`

The whole pipeline retries up to 3 times on any exception. Working layout under `output_dir`: `raw_materials/` (copied input; `figures/` with `info.json` is copied into `latex_writeup/figures`) and `latex_writeup/` (copy of the template dir, wiped on each run).

Other pieces:
- `templates/<conf>/` must contain `template.tex` and `guidelines.md` (both asserted at runtime); add a conference by adding a folder.
- `utils/llm_backend_utils.py` is the unified LLM entry point: routes by substring of the model name (`gpt`/`o1`/`o3` → `openai_utils`, everything else → `gemini_utils`) and picks the matching JSON parser. Call LLMs through it rather than the provider modules directly.
- `utils/paper_banana_utils.py` supports the plotting agent; `utils/scholar_utils.py` wraps Semantic Scholar.
- `autoraters/` are standalone LLM-judge evaluation scripts (citation F1, literature-review quality, side-by-side comparisons); they load `.env` and expect a `datasets/` dir that is not in the repo.

## Conventions

- Idea filename defaults to `idea_sparse.md` in the CLI but `idea_dense.md` in `write_single_paper`'s own default; pass `--idea_filename` explicitly when it matters. Experimental log default: `experimental_log.md`.
- `--research_cutoff` (YYYY-MM) bounds literature search; defaults to the current month in the CLI.
- Prompts are Python string constants in `methods/prompts/` and `autoraters/prompts/`; shared blocks such as `UNIVERSAL_NO_LEAKAGE_PROMPT` (forbids using prior knowledge of the paper or inventing author metadata) live in `utils/prompt_utils.py` and should be reused in new writing prompts.
- Source files carry the Apache 2.0 Google LLC license header; keep it on new files. Contributions require review and a Google CLA (`CONTRIBUTING.md`).
