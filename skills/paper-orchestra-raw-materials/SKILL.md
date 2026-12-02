---
name: paper-orchestra-raw-materials
description: Prepare PaperOrchestra raw_materials directories (idea markdown, experimental log, optional figures and info.json) expected by the paper-writing CLI.
---

# Prepare raw materials

Use this skill when creating or fixing inputs for `paper_writing_cli.py`.

## Required layout

```text
raw_materials/
  idea_sparse.md          # default --idea_filename
  experimental_log.md     # default --experimental_log_filename
  figures/                # optional if --use_plotting true; recommended otherwise
    *.png|*.jpg|*.jpeg|*.pdf
    info.json             # captions / filenames for section writing when not auto-generated
```

The CLI copies `raw_materials_dir` into `<output_dir>/raw_materials` before running agents. Agents load the idea and experimental log as markdown text.

## Idea file

Default name: `idea_sparse.md` (override with `--idea_filename`).

Include a clear research problem, hypothesis, method overview, and intended contributions. A structured example lives at `frontend/examples/cvpr_example.json` (field `idea`); the interactive demo can turn that JSON into materials. Dense idea filenames such as `idea_dense.md` are also used in some internal APIs—match whatever you pass to `--idea_filename`.

## Experimental log

Default name: `experimental_log.md`.

Describe datasets, baselines, metrics, ablations, and quantitative results the section writer and plotting agent should cite. Prefer concrete numbers and table-ready comparisons over vague summaries.

## Figures (no plotting)

Place image files under `raw_materials/figures/`. For section writing, provide `figures/info.json` as a JSON list of objects with:

- `name`: filename (include extension when possible: `.png`, `.jpg`, or `.pdf`)
- `caption`: figure caption text

When `--use_plotting true`, the plotting pipeline writes `figures/info.json` for you after generating images.

## Minimal checklist

1. Idea and experimental log files exist and are non-empty.
2. Filenames match CLI flags (defaults above).
3. Either enable `--use_plotting true`, or ship figures + `info.json`.
4. Point `--raw_materials_dir` at this folder (not the parent `papers/<id>/` unless that folder itself contains the two markdown files).

## Dataset path convention (when the dataset is available)

```text
datasets/<venue>/papers/<paper_id>/raw_materials/
```

`paper_writing_cli.sh` uses that layout with `PAPER_ID` set in the script.
