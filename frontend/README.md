# Paper Orchestra Frontend

This directory contains the Streamlit frontend for Paper Orchestra.

## How to Launch the Demo Locally

1. Ensure you have activated your environment and installed dependencies.
2. Navigate to the project root directory:
   ```bash
   cd paper-orchestra
   conda activate paper_orchestra
   ```
3. Run the Streamlit application:
   ```bash
   streamlit run frontend/app.py
   ```
4. Open the URL provided in the terminal (usually `http://localhost:8501` or similar) in your browser.

Each launch atomically allocates a unique run directory under `../demo_logs/`,
so sessions starting in the same second do not share inputs or outputs.

Choose a writing provider and model in the sidebar, or use the project `.env`
provider setting. Copilot and OpenAI require an explicit model and support the
non-plotting workflow only. The CLI's provider precedence, search behavior,
authentication, data-sharing notes, and verification limits also apply here;
see the [main README](../README.md#selecting-a-writing-provider).
Set `LITERATURE_SEARCH` in the project `.env` or process environment to select
OpenAlex or Semantic Scholar for frontend-launched paper writing.
Configured model requests default to 25 minutes per attempt. Set `LLM_TIMEOUT`
in seconds in the project `.env` or process environment to override it; the CLI
also accepts `--llm_timeout`. Retries may extend the total run beyond 25 minutes.

## Draft status, citation repair, and search reuse

A completed run can produce an **incomplete draft**, not a submission-ready
paper. Inspect the PDF and the run's
`literature_agent_output/unresolved_citations.json` report. Individual citation
misses are logged and visibly marked; authentication, service, and exhausted
rate-limit failures still stop the workflow. The PDF remains named
`final_paper.pdf` even when citations are unresolved.

The demo has no dedicated local-citation manifest upload control. To repair
reported hints, rerun through the CLI with `local_citations.json` and any
optional citation PDFs in your input raw-materials directory. See the
[local repair schema](../README.md#unresolved-citations-and-local-repair).
Supplied metadata/PDFs do not automatically verify every claim.

Successful OpenAlex/Semantic Scholar searches are reused from the gitignored project-local
`.literature_cache/`, including after failed runs. Refresh/clear controls are
CLI-only: `--refresh_literature_cache` / `--clear_literature_cache`. This does
not resume an interrupted model-writing stage.
Gemini Google candidate selection runs again; its Semantic Scholar enrichment
responses can be reused.

Exported refined LaTeX retains the accepted compiled candidate's draft warning
and unresolved list. Preserve the citation report when recompiling or sharing
source.

The CLI backend completed a live Copilot Fusion + OpenAlex CVPR example run
with the 25-minute timeout on 2026-12-09. That run does not constitute a live
test of the Streamlit UI or its process/email lifecycle. See the
[verification snapshot](../README.md#live-verification-snapshot-2026-12-09).

## How to Kill Unfinished Writing Processes

The frontend launches a background process (`paper_writing_cli.py`) to handle the paper generation. 

### Automatic Cleanup
On Linux, the application is configured to automatically kill the background process if the Streamlit server process is stopped. Simply pressing **Ctrl+C** in the terminal where you ran `streamlit run` should clean up the running pipeline.

### Manual Cleanup
If you disconnect from the frontend or the server stops unexpectedly without cleaning up, you may have orphan processes running in the background. You can kill them manually using:

```bash
pkill -f paper_writing_cli.py
```

Or to find the process ID (PID) first:
```bash
pgrep -f paper_writing_cli.py
```
And then kill it:
```bash
kill <PID>
```
