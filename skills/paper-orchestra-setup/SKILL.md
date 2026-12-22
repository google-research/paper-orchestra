---
name: paper-orchestra-setup
description: Install the PaperOrchestra conda environment, Python dependencies, and required API keys from the project README.
---

# Set up PaperOrchestra

Use this skill when installing the project, configuring `.env`, or diagnosing missing API keys.

## Environment

From the repository root:

```bash
conda create -n paper_orchestra python=3.11
conda activate paper_orchestra
pip install -r requirements.txt
```

The bash helper `paper_writing_cli.sh` expects the conda env name `paper_orchestra`.

## API keys (`.env` in the repo root)

Create a `.env` file. Only keys for the providers you actually use are required.

| Variable | When needed |
| --- | --- |
| `VERTEX_AI_PROJECT` + `VERTEX_AI_LOCATION` | Gemini via Vertex AI (takes precedence over `GEMINI_API_KEY` when both are set) |
| `GEMINI_API_KEY` | Gemini via Google AI Studio / API key |
| `OPENAI_API_KEY` | OpenAI / GPT-style model names (`gpt*`, `o1*`, `o3*`) |
| `SEMANTIC_SCHOLAR_API_KEY` | Literature search via Semantic Scholar (optional but recommended) |
| `SMTP_EMAIL` + `SMTP_PASSWORD` | Optional; only for the Streamlit demo email-at-end feature |

Default writer / reflection / plotting models in `paper_writing_cli.py` are Gemini preview model IDs. If you pass `--writer_model_name` / `--reflection_model_name` containing `gpt`, `o1`, or `o3`, the LLM backend routes to OpenAI instead of Gemini.

## Dataset note

The evaluation / demo paper dataset is **not** shipped in this repository. When released, place it under `datasets/`. You can still run the pipeline on your own `raw_materials` directory without that dataset.

## Verify

```bash
conda activate paper_orchestra
python -c "import google.genai, openai, streamlit; print('ok')"
python paper_writing_cli.py --help
```

Project site: https://yiwen-song.github.io/paper_orchestra/  
Upstream repo: https://github.com/google-research/paper-orchestra
