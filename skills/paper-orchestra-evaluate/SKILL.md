---
name: paper-orchestra-evaluate
description: Use PaperOrchestra autorater Python APIs under autoraters/ for paper quality, literature-review quality, citation F1, and side-by-side comparisons.
---

# Autoraters and evaluation

Use this skill when evaluating generated papers with modules in `autoraters/`. These are **library-style scripts** (functions/classes), not standalone CLIs with `--help`.

## Modules

| File | Entry points (examples) | Role |
| --- | --- | --- |
| `autoraters/agent_review.py` | `perform_review_agentreview`, `get_meta_review` | LLM peer-review style scoring (AgentReview-inspired rubrics) |
| `autoraters/lit_review_quality.py` | `perform_batch_rating`, `perform_batch_rating_folder`, `rate_single_paper` | Literature-review / related-work quality |
| `autoraters/sxs_paper_quality.py` | `perform_sxs_paper_quality_batch`, `rate_sxs_paper_quality` | Side-by-side paper quality |
| `autoraters/sxs_lit_review_quality.py` | `perform_sxs_lit_review_batch`, `rate_sxs_lit_review` | Side-by-side literature-review quality |
| `autoraters/citation_f1.py` | `review_citation_f1_batch`, `get_citation_f1_metrics`, `ReferenceF1V1Evaluator` | Citation overlap / F1 against references |

Prompts live under `autoraters/prompts/`. Several raters call Gemini (or the shared LLM backend) and expect API credentials from `.env`.

## How to run

From the repo root, with `paper_orchestra` activated, import and call the batch helpers. Example pattern:

```python
from autoraters.lit_review_quality import perform_batch_rating_folder
from autoraters.citation_f1 import review_citation_f1_batch

# Inspect function signatures in the modules for exact folder layouts.
# Citation F1 batch expects per-paper dirs containing something like
# latex_writeup/final_paper.pdf (see gen_paper_rel_path default).
review_citation_f1_batch(project_folder="/path/to/outputs")
```

Read the function signatures at the top of each batch helper before wiring paths—layouts differ (single PDF vs project folder of paper IDs vs paired SxS trees).

## Practical tips

- Prefer evaluating successful CLI outputs (`final_paper.pdf`, `latex_writeup/`).
- Side-by-side (`sxs_*`) helpers compare two systems; prepare two comparable trees.
- `citation_f1.py` may update an `info.json` with P0/P1 citation counts when that file already exists.
- Autoraters are research evaluation aids, not a substitute for human peer review.
