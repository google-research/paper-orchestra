---
name: paper-orchestra-frontend
description: Launch and operate the PaperOrchestra Streamlit demo (frontend/app.py), including cleanup of background paper_writing_cli processes.
---

# Streamlit demo

Use this skill for the interactive UI described in `frontend/README.md`.

## Launch

From the repository root (not `frontend/`):

```bash
conda activate paper_orchestra
streamlit run frontend/app.py
```

Open the URL Streamlit prints (typically `http://localhost:8501`).

## Behavior

The app starts a background `paper_writing_cli.py` process for generation. Example materials under `frontend/examples/` (for example `cvpr_example.json` and `cvpr_example_figure.png`) illustrate the expected idea / log content shape.

Optional email-at-end demo behavior needs `SMTP_EMAIL` and `SMTP_PASSWORD` in `.env` (see setup skill).

## Stopping unfinished jobs

On Linux, stopping the Streamlit server with Ctrl+C should clean up the child process.

If orphans remain after a disconnect:

```bash
pgrep -f paper_writing_cli.py
pkill -f paper_writing_cli.py
# or: kill <PID>
```

## When to prefer the CLI

Use `paper_writing_cli.py` directly for reproducible batch runs, custom model flags, or headless environments. Prefer the Streamlit app for interactive exploration and demos.
