---
name: paper-orchestra-generate
description: Run the PaperOrchestra paper-writing CLI (or helper script) with the correct arguments for LaTeX paper generation, with or without the plotting agent.
---

# Generate a paper with PaperOrchestra

Use this skill to run end-to-end paper generation from prepared raw materials.

## Prerequisites

1. Environment and keys are set (see `paper-orchestra-setup`).
2. A raw-materials directory exists (see `paper-orchestra-raw-materials`).
3. A LaTeX template directory exists under `templates/` (for example `templates/cvpr2025` or `templates/iclr2025`).

## Python CLI (preferred for one-off runs)

```bash
conda activate paper_orchestra
python paper_writing_cli.py \
  --raw_materials_dir /path/to/raw_materials/ \
  --latex_template_dir templates/cvpr2025 \
  --output_dir /path/to/output_folder/ \
  --use_plotting true
```

### Arguments (from `paper_writing_cli.py`)

| Flag | Required | Default | Meaning |
| --- | --- | --- | --- |
| `--raw_materials_dir` | yes | — | Directory with idea + experimental log (and optional `figures/`) |
| `--latex_template_dir` | yes | — | Template folder (must contain `template.tex` and `guidelines.md`) |
| `--output_dir` | no | `./paper_output_<timestamp>` | Output root; raw materials are copied to `<output>/raw_materials` |
| `--idea_filename` | no | `idea_sparse.md` | Idea markdown filename inside raw materials |
| `--experimental_log_filename` | no | `experimental_log.md` | Experimental log filename |
| `--writer_model_name` | no | `gemini-3.1-pro-preview` | LLM for outline, literature, and section writing |
| `--reflection_model_name` | no | `gemini-3.1-pro-preview` | LLM for content refinement |
| `--research_cutoff` | no | current `YYYY-MM` | Literature cutoff as `Year-Month` (example: `2024-11`) |
| `--use_plotting` | no | `false` | `true`/`1`/`yes` enables the plotting agent |
| `--plotting_model_name` | no | `gemini-3.1-pro-preview` | Plotting agent LLM |
| `--image_model_name` | no | `gemini-3-pro-image-preview` | Vision / image model for plotting |
| `--plotting_max_critic_rounds` | no | `3` | Self-correction rounds for plotting |

## Bash helper

`./paper_writing_cli.sh` runs the same CLI via `conda run` with hardcoded `PAPER_ID`, dataset paths under `datasets/`, and `--use_plotting true`. Edit `PAPER_ID` / paths in the script before using it.

## Pipeline stages

Without plotting (`methods/paper_writer.py`):

1. **OutlineAgent** → `outline.json`
2. **HybridLiteratureAgent** → literature outputs, updated `template.tex`, `references.bib`
3. **SectionWritingAgent** → `latex_writeup/raw_draft_paper.tex`
4. **ContentRefinementAgent** → refined PDF copied to `final_paper.pdf`

With `--use_plotting true` (`methods/paper_writer_with_plotting.py`), a **PlottingAgent** generates figures and writes `figures/info.json` before section writing.

## Figures without plotting

If `--use_plotting` is false and `raw_materials/figures/` has no `.pdf`/`.png`/`.jpg`/`.jpeg` files, the CLI prints a warning: compilation may fail unless figures are provided or plotting is enabled.

## Success check

Look for `<output_dir>/final_paper.pdf`. Intermediate artifacts live under `latex_writeup/`, `literature_agent_output/`, and `content_refinement_workdir/`. The writeup retries up to 3 times on failure.
