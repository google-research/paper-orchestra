# CLI-backed paper-writing workflow

## 1. Inventory and clarify

Read the research project's `README.md`, `STATUS.md`, and inputs under
`raw_materials/`: `idea.md`, `experimental_log.md`, `methods.md`, `results.md`,
`constraints.md`, and supplied figures with provenance. Preserve all originals.
Inspect relevant data without running experiment code.
Every supplied image needs an exact name and grounded caption in
`raw_materials/figures/info.json`; missing or conflicting metadata blocks launch.

Separate the desired claim from completed evidence. Empty input templates and
unevaluated methods are not experimental results. Record gaps in
`manuscript/claims.md`; do not launch a full results paper when required evidence
is missing. Offer input preparation or an explicitly requested incomplete
interactive draft instead, without pretending the engine ran.

Confirm the trusted venue template, exclusive YYYY-MM literature cutoff,
synthesis provider/model, discovery backend, and research-processing permission.
The original engine retains its prompt assumptions, including AI/ML conference
framing. A different domain is not automatically certified as supported merely
because this skill can scaffold it.

## 2. Locate a trusted, pinned engine

`gh skill install` copies the skill, not the root application or its Python
environment. Use a separate application checkout installed once per machine.
Its `requirements.txt` dependencies and local `pdflatex`/`bibtex` must already
be available. Never repair setup through unapproved installations or login.

Configure these non-secret environment references, using absolute paths:

```bash
export PAPER_ORCHESTRA_HOME="/absolute/path/to/paper-orchestra"
export PAPER_ORCHESTRA_PYTHON="/absolute/path/to/engine-venv/bin/python"
export PAPER_ORCHESTRA_REVISION="<full-published-commit-SHA>"
```

Pin the installed skill and engine to compatible versions; initially use the
same published commit. The helper requires engine HEAD to match the configured
SHA and refuses dirty runtime files. It does not automatically infer the skill's
release or prove compatibility across arbitrary versions.

Run the bundled helper from its installed location:

```bash
python3 "<absolute-skill-dir>/scripts/run_pipeline.py" doctor
```

Equivalent flags are `--engine-dir`, `--python`, and `--revision`. Preflight
imports the installed engine and checks CLI help and TeX availability without
calling models/search. It does not verify credentials, service quotas, all
venue-specific TeX packages, or scientific quality. Surface failures unchanged.

## 3. Authorize the pipeline

Explain which materials and services will be used before requesting approval.
The engine's configured model providers receive research text and relevant
images/PDF context; discovery services receive generated queries. Unlike the
optional standalone search helper, the engine generates those queries during
execution: get approval for the selected discovery service and topic scope,
not a false promise that every query was individually reviewed.

The Copilot backend uses separate SDK sessions and its existing authentication,
not the current conversational context. OpenAI/Gemini and selected search
services retain their own credential requirements. Google discovery requires
Gemini access even with another synthesis provider. The engine loads its own
root environment configuration; a research-directory `.env` is not
automatically loaded. Keep secrets out of skill/project files and command lines.
Do not silently enable a different provider or plotting.

`config.json` declares anticipated service host families. The helper checks the
selected service declarations, but cannot enforce a child process's network
traffic. Review endpoint overrides and engine configuration before permission;
the trusted engine/SDK owns authentication and actual endpoint resolution.

## 4. Generate through the existing CLI

The template directory must contain inspected `template.tex` and `guidelines.md`.
The scaffold's generic `manuscript/main.tex` is for optional interactive editing,
not a substitute for that engine template contract.

```bash
python3 "<absolute-skill-dir>/scripts/run_pipeline.py" write "<research-dir>" \
  --template-dir "<trusted-template-dir>" \
  --provider copilot --model fusion --search openalex --cutoff YYYY-MM \
  --approve-network
```

Select provider/model/search explicitly; supported providers are Copilot,
OpenAI, and Gemini, with the engine's existing discovery backends. Plotting is
disabled by this bridge; supplied figures are preserved. The cutoff means
strictly before the first day of the named month.

The helper reserves `runs/run-<UTC timestamp>/`, or a new `--run-name NAME`.
It rejects existing runs and symlinked research inputs/output directories.
It copies raw materials and appends the original methods/constraints to the
staged idea and supplied results to the staged experimental log, with headings
and original text-input hashes. This ensures those scaffold inputs reach the engine
without changing user-authored originals. Datasets outside `raw_materials/`
are not automatically analyzed or included; supply their traceable results.
For older projects without figures or a figure manifest, only the staged copy
receives an empty `figures/info.json`, as required by the engine's section writer.

The existing writing CLI runs with `--idea_filename idea.md`, the staged
experimental log, and explicit model/search settings. The engine retains its
outline, literature, section-writing, review/refinement, and compilation code
and prompts. This reuses the actual implementation; it does not certify its
scientific quality or correct every pre-existing prompt limitation.

## 5. Inspect and hand off honestly

Each run contains `pipeline_run.json`, `pipeline.log`, staged `raw_materials/`,
and the original engine's outputs, including `final_paper.pdf` on success,
`outline.json`, `latex_writeup/`, and `literature_agent_output/` when produced.
Failures retain the run and earlier artifacts. Logs and extracted research can
be sensitive; do not publish them.

Check the manifest and process result, not just the presence of a PDF. Exit `0`
means a generated draft, `2` means unresolved citations remain, and `1` means
failure. A zero-exit engine without a PDF or malformed citation status is an
error. An old PDF in another run cannot satisfy this run. No status certifies
scientific validity, anonymity, venue compliance, or submission readiness.

Review claim/evidence alignment, numerical fidelity, citations and their actual
support, figures/tables, limitations, and venue rules. Inspect the PDF visually
when possible and record coverage limits. Update the project's `STATUS.md`
with links to actual run outputs, engine revision, blockers, and next actions.
Do not replace an engine failure with a success-shaped native-session draft.

For explicitly requested interactive edits, use the evidence ledger and keep
the edited manuscript distinct from generated artifacts. The standalone
`research_project.py search` and `compile` helpers remain optional utilities;
they are not an alternative implementation of the full writing pipeline.
