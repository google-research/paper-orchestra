---
description: Run the PaperOrchestra pipeline to write a research paper from raw materials
---

Run the PaperOrchestra paper-writing pipeline. Parse the arguments from $ARGUMENTS and build a `python paper_writing_cli.py` command.

## Argument parsing

$ARGUMENTS will contain some or all of:
- `--raw_materials_dir <path>` — **required** — directory with `idea_sparse.md` and `experimental_log.md`
- `--latex_template_dir <path>` — **required** — directory with the LaTeX conference template (e.g. `templates/neurips2025`)
- `--backend <gemini|openai|anthropic|claude-code>` — LLM backend (default: `claude-code` when invoked from Claude Code)
- `--output_dir <path>` — where to write the paper (auto-generated timestamp folder if omitted)
- `--use_plotting true` — enable the plotting agent
- any other flags supported by `paper_writing_cli.py`

If `--raw_materials_dir` or `--latex_template_dir` is missing, ask the user to supply them before running.

If `--backend` is not specified, default to `--backend claude-code`.

## Steps

1. Verify that `--raw_materials_dir` exists and contains `idea_sparse.md` and `experimental_log.md`. Warn (but do not stop) if figures are missing.
2. Run the pipeline:

```bash
python paper_writing_cli.py $ARGUMENTS
```

If `--backend` was not in $ARGUMENTS, insert `--backend claude-code` before the other flags.

3. After the run completes, report the output directory and whether a compiled PDF was produced.
