# PaperOrchestra — Claude Code Guide

PaperOrchestra is a multi-agent framework that turns raw research materials
(an idea file + experimental log) into a submission-ready LaTeX paper.

## Quick start

```bash
# Install dependencies (once)
pip install -r requirements.txt

# Copy and fill in credentials
cp .env.example .env

# Run with the Claude Code backend
python paper_writing_cli.py \
  --backend claude-code \
  --raw_materials_dir datasets/my_paper/ \
  --latex_template_dir templates/neurips2025/

# Or use the slash command inside Claude Code
/write-paper --raw_materials_dir datasets/my_paper --latex_template_dir templates/neurips2025
```

## Backends

| `--backend`   | Model used by default  | Credential required              |
|---------------|------------------------|----------------------------------|
| `gemini`      | gemini-3.1-pro-preview | `GEMINI_API_KEY` or `VERTEX_AI_PROJECT` |
| `openai`      | gpt-4o                 | `OPENAI_API_KEY`                 |
| `anthropic`   | claude-sonnet-5-5      | `ANTHROPIC_API_KEY`              |
| `claude-code` | claude-code:sonnet     | `claude` binary logged in        |

Override any model explicitly:
```bash
--backend anthropic --writer_model_name claude-opus-5-5
```

## Architecture

```
paper_writing_cli.py
  └─ methods/paper_writer.py          (or paper_writer_with_plotting.py)
       ├─ OutlineAgent                 methods/agents/outline_agent.py
       ├─ HybridLiteratureAgent        methods/agents/literature_review_agent.py
       ├─ SectionWritingAgent          methods/agents/section_writing_agent.py
       ├─ ContentRefinementAgent       methods/agents/content_refinement_agent.py
       └─ PlottingAgent (optional)     methods/agents/plotting_agent.py

All LLM calls route through utils/llm_backend_utils.py → utils/claude_utils.py
                                                        → utils/gemini_utils.py
                                                        → utils/openai_utils.py
```

## Key constraints — do not violate

- **Prompts**: Do not reword prompts in `methods/prompts/`. Only add a
  "Respond in JSON only" line where a Claude backend explicitly needs it.
- **Semantic Scholar**: Never weaken or remove the cutoff-date check and
  title-verification logic in `literature_review_agent.py` and `scholar_utils.py`.
- **Keep-or-revert logic**: The score-comparison logic in
  `content_refinement_agent.py` must stay intact.
- **Credentials**: Never print, log, or commit API keys. `.env` is git-ignored.
- **Claude Code subprocess safety**: `Bash`, `Write`, `Edit`, `MultiEdit` are
  always stripped from subprocess `--allowedTools` in `claude_utils.py`.

## Adding a new backend

1. Add a new `call_<backend>_*` module under `utils/`.
2. Extend `_backend_for()` in `utils/llm_backend_utils.py` to recognise its
   model-name prefix.
3. Wire it into `call_llm_with_text_prompt`, `call_llm_with_images`,
   `call_llm_with_contents`, and `call_llm_with_tools`.
4. Add its credential check to `_check_credentials()` in `paper_writing_cli.py`.

## Running tests

```bash
pytest tests/ -v
# Smoke test (requires claude binary + login)
python tests/smoke_claude_code.py
```

## Project layout

```
methods/agents/     Agent implementations
methods/prompts/    System prompts (do not change wording)
utils/              LLM backends + shared helpers
autoraters/         Automated evaluation scripts
templates/          LaTeX conference templates
datasets/           Raw materials (not included in repo)
```
