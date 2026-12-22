---
name: paper-orchestra
description: Operate, extend, or debug the PaperOrchestra multi-agent paper-writing pipeline
---

# PaperOrchestra skill

## What this project does

PaperOrchestra takes raw research materials (an idea file + experimental log) and produces a submission-ready LaTeX paper through a chain of LLM agents:

1. **OutlineAgent** — builds section structure
2. **HybridLiteratureAgent** — web-searches and synthesises related work
3. **SectionWritingAgent** — writes each section
4. **ContentRefinementAgent** — scores and iteratively improves the draft
5. **PlottingAgent** (optional) — generates figures from code

## Running the pipeline

```bash
python paper_writing_cli.py \
  --backend claude-code \
  --raw_materials_dir datasets/my_paper/ \
  --latex_template_dir templates/neurips2025/
```

Or use the slash command: `/write-paper --raw_materials_dir datasets/my_paper --latex_template_dir templates/neurips2025`

## Backend routing

All LLM calls go through `utils/llm_backend_utils.py`. The backend is chosen by the `--backend` flag or inferred from the model name prefix:

| Prefix | Backend |
|--------|---------|
| `claude-code:*` | Claude Code subprocess |
| `claude-*` | Anthropic API (`ANTHROPIC_API_KEY`) |
| `gpt-*`, `o1-*`, `o3-*` | OpenAI API (`OPENAI_API_KEY`) |
| anything else | Gemini (`GEMINI_API_KEY` or Vertex AI) |

## Content block format

Neutral multi-modal content uses Anthropic API shape (the router converts for each backend):

```python
# Text
{"type": "text", "text": "..."}

# Image
{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "<b64>"}}

# PDF / document
{"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "<b64>"}}
```

## Invariants — never break these

- **Prompts in `methods/prompts/`**: do not reword. Only add `"Respond in JSON only."` where a Claude backend requires it.
- **Semantic Scholar cutoff + title verification** in `literature_review_agent.py` and `scholar_utils.py`: must stay intact.
- **Keep-or-revert score logic** in `content_refinement_agent.py`: must stay intact.
- **Claude Code subprocess**: `Bash`, `Write`, `Edit`, `MultiEdit` are always stripped from `--allowedTools` in `claude_utils.py`.
- **API keys**: never print, log, or commit. `.env` is git-ignored.

## Debugging tips

- Check `utils/llm_backend_utils.py:_backend_for()` if a model is routing to the wrong backend.
- For web-search failures, `call_llm_with_tools(web_search=True)` is the entry point; see `_call_claude_with_web_search()` for the Anthropic multi-turn tool loop.
- For diagram generation failures with non-Gemini backends: `generate_figure_visuals` returns `None` by design — callers handle `None` gracefully.
- Run `python tests/smoke_claude_code.py` for a quick end-to-end check of the Claude Code backend.
- Run `pytest tests/ -v` for the full unit-test suite.
