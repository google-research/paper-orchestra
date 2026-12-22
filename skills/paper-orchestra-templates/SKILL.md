---
name: paper-orchestra-templates
description: Use or add PaperOrchestra LaTeX conference templates (template.tex, guidelines.md, bibliography style) under templates/.
---

# LaTeX templates

Use this skill when selecting `--latex_template_dir` or adding a new venue template.

## Bundled templates

| Path | Venue |
| --- | --- |
| `templates/cvpr2025/` | CVPR 2025 |
| `templates/iclr2025/` | ICLR 2025 |

Each template directory must include at least:

- `template.tex` — starting LaTeX manuscript the agents edit
- `guidelines.md` — conference writing / anonymity / length rules fed to agents

Supporting files (styles, `.bst`, `references.bib`, preamble snippets) should stay beside `template.tex` so `shutil.copytree` into the run’s `latex_writeup/` keeps a compilable project.

## Passing a template to the CLI

```bash
python paper_writing_cli.py \
  --raw_materials_dir /path/to/raw_materials \
  --latex_template_dir templates/cvpr2025 \
  --output_dir ./paper_output_demo
```

## Adding a custom template

1. Create `templates/<your_venue>/`.
2. Add `template.tex` and `guidelines.md` tailored to that venue (page limits, blind review, citation style).
3. Copy any required `.sty` / `.bst` / bibliography scaffolding into the same folder.
4. Run once with `--latex_template_dir templates/<your_venue>` and confirm `latex_writeup/` compiles after generation.

Agents assert that both `guidelines.md` and `template.tex` exist inside the copied writeup directory; missing either aborts the run.

## What the pipeline does with the template

- Outline and literature agents read `template.tex` + `guidelines.md`.
- Literature review may rewrite `template.tex` and `references.bib`.
- Section writing and content refinement continue from the updated LaTeX tree and produce `final_paper.pdf` at the output root.
