# Copilot Instructions

PaperOrchestra: separate workflows for research-material-to-paper generation and
existing-PDF assessment/extension planning. Offline tests use Python's `unittest`;
no linter is configured.

## Work tracking

- Use GitHub issues, not Jira, to track features and implementation work.
- For a multi-step plan, track each implementation step in a separate GitHub issue and link related issues and dependencies.
- Prefer the `gh` CLI for GitHub issue operations.

## After implementation: mandatory OCR review

After implementing a task, including code, tests, configuration, or documentation,
automatically perform this Copilot-led review before reporting completion.
Run it even when no commit was requested; no separate review request is needed.

1. Identify all changes belonging to the task, including staged, unstaged, and
   untracked files, and run the relevant validation. Preserve unrelated work and
   the existing staging state. Respect user exclusions and report any resulting
   coverage limits.
2. Invoke the `open-code-review-delegate` skill in workspace mode and follow
   its preview, rule, diff, and coverage steps for every intended file.
   Workspace mode includes unrelated changes too; exclude those paths rather
   than expanding the task. Review the current working-tree content, not just
   the staged diff. For intended text files excluded solely by OCR defaults
   (`unsupported_ext` or `default_path`, such as Markdown or tests), resolve
   their OCR rules and perform a supplemental host review of their diffs and
   context. Report that review separately from OCR coverage; respect all user
   and policy exclusions.
3. Fix every verified, actionable finding in scope, regardless of severity,
   and rerun the relevant validation. Repeat OCR on the updated task changes
   until no actionable findings remain. Evaluate findings against the actual
   requirements; record why any reported finding needs no change.
4. Account for every intended file and report review coverage, exclusions,
   findings fixed, and validation results. If a finding cannot be resolved,
   an intended reviewable file was skipped, or the skill or OCR CLI is
   unavailable, report the blocker instead of claiming completion or a clean
   review. Identify excluded files explicitly as not OCR-reviewed.

## Before committing

When asked to commit, stage only the intended changes and apply the review gate
above to the exact staged snapshot. A clean post-implementation review can be
reused only if every intended file still matches the reviewed content and its
staged content. If an intended staged file has additional unstaged edits or an
untracked replacement, resolve the snapshot mismatch before committing. Repeat
OCR and validation after any further changes. Preserve unrelated staged,
unstaged, and untracked work; commit only after the gate passes.

This is an agent workflow, not an automatic Git hook or CI enforcement.

## Run

```bash
conda create -n paper_orchestra python=3.11 && conda activate paper_orchestra
pip install -r requirements.txt

python paper_writing_cli.py --raw_materials_dir <dir> --latex_template_dir templates/cvpr2025 \
  --output_dir ./paper_output_x --use_plotting true      # or ./paper_writing_cli.sh
python paper_assessment_cli.py --paper_pdf <paper.pdf> --output_dir <new-run-dir> \
  --llm_provider copilot --llm_model fusion --literature_search openalex
streamlit run frontend/app.py                            # demo UI (spawns paper_writing_cli.py as a subprocess)
python -m unittest discover -s tests -v                 # offline baseline tests
python -m unittest tests.test_pipeline_baseline -v      # one test module
python -m unittest tests.test_pipeline_baseline.<Class>.<test_name>   # single test
```

- API keys come from a root `.env` (`GEMINI_API_KEY` or `VERTEX_AI_PROJECT`/`VERTEX_AI_LOCATION`, `OPENAI_API_KEY`, `SEMANTIC_SCHOLAR_API_KEY`). `.env`, `datasets/`, `paper_output*`, `*.log` are gitignored.
- Writing a compiled PDF needs local `pdflatex` + `bibtex` (see `utils/pdf_utils.py`); assessment needs neither.
- Live workflows need configured model/search access. Offline fixtures verify workflow contracts, not live access or scientific quality.

## Architecture

`paper_writing_cli.py` lazily imports one of two entry points, chosen by `--use_plotting`:
`methods/paper_writer.py` or `methods/paper_writer_with_plotting.py`. Both expose `write_single_paper(...)` (plus batch helpers `process_paper_task` / `run_batch_writeup`) and are kept in sync by duplication — changes to pipeline steps usually must be made in both files.

Pipeline steps (each is a class in `methods/agents/`, with its prompts in the same-named file under `methods/prompts/`):
1. `OutlineAgent` → `outline.json`
2. `HybridLiteratureAgent` (in parallel with `PlottingAgent` in the plotting variant) → `literature_agent_output/` (`outline_v1.json`, `updated_template.tex`, `references.bib`, `citation_map.json`); these are copied back over the outline and the `latex_writeup/` template files
3. `SectionWritingAgent` → `raw_draft_paper.tex`
4. `ContentRefinementAgent` (reflection loop, `max_reflections=3`) → compiled PDF, copied to `<output_dir>/final_paper.pdf`

The whole pipeline retries up to 3 times on any exception. Working layout under `output_dir`: `raw_materials/` (copied input; `figures/` with `info.json` is copied into `latex_writeup/figures`) and `latex_writeup/` (copy of the template dir, wiped on each run).

Assessment uses `paper_assessment_cli.py` -> `methods/paper_assessor.py`, separate
from both writers and the conference-scored evaluator. For changes to assessment,
OCR, roadmap generation, or report status, read
[the assessment guide](../docs/paper-assessment.md). It defines stage ownership,
the `review`/`literature` model roles, optional local English OCR, fresh-directory
and partial-artifact behavior, and the focused test command. Keep assessment
prompts separate from draft-refinement instructions.

Other pieces:
- `templates/<conf>/` must contain `template.tex` and `guidelines.md` (both asserted at runtime); add a conference by adding a folder.
- `utils/llm_backend_utils.py` is the unified LLM entry point: routes by substring of the model name (`gpt`/`o1`/`o3` → `openai_utils`, everything else → `gemini_utils`) and picks the matching JSON parser. Call LLMs through it rather than the provider modules directly.
- `utils/paper_banana_utils.py` supports the plotting agent; `utils/scholar_utils.py` wraps Semantic Scholar.
- `autoraters/` are standalone LLM-judge evaluation scripts (citation F1, literature-review quality, side-by-side comparisons); they load `.env` and expect a `datasets/` dir that is not in the repo.

## Conventions

- Domain terms (e.g. citation hint, unresolved citation, citation repair) are defined in `GLOSSARY.md`; use them consistently. LLM backend design is in `docs/llm-backend-contract.md`.
- Idea filename defaults to `idea_sparse.md` in the CLI but `idea_dense.md` in `write_single_paper`'s own default; pass `--idea_filename` explicitly when it matters. Experimental log default: `experimental_log.md`.
- `--research_cutoff` (YYYY-MM) bounds literature search; defaults to the current month in the CLI.
- Prompts are Python string constants in `methods/prompts/` and `autoraters/prompts/`; shared blocks such as `UNIVERSAL_NO_LEAKAGE_PROMPT` (forbids using prior knowledge of the paper or inventing author metadata) live in `utils/prompt_utils.py` and should be reused in new writing prompts.
- Source files carry the Apache 2.0 Google LLC license header; keep it on new files. Contributions require review and a Google CLA (`CONTRIBUTING.md`).
