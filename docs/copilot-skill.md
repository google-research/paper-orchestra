# CLI-backed Copilot paper-writing skill

The [`paper-orchestra-writing` skill](../skills/paper-orchestra-writing/SKILL.md)
scaffolds a research project, checks a separately installed engine, and invokes the
[existing writing CLI](../paper_writing_cli.py). The application retains its
original agents, prompts, literature synthesis, refinement, and PDF compilation.
The skill does not approximate those stages with a shorter native writing prompt.
This reuses the pipeline; it does not certify its scientific quality or remove
its existing AI/ML conference framing.

For assessing an existing PDF rather than writing a manuscript, use the separate
[paper-orchestra-assessment skill](copilot-assessment-skill.md).

## Install the engine once per machine

Use a trusted application checkout and Python 3.11+ environment. At an approved
full commit SHA, install dependencies using the normal
[project setup](../README.md#installation) and [requirements](../requirements.txt).
Local `pdflatex`, `bibtex`, and the selected venue's TeX packages are required.
Setup commands install software; run them only with your authorization.

Configure absolute paths and an explicit engine pin:

```bash
export PAPER_ORCHESTRA_HOME="/absolute/path/to/paper-orchestra"
export PAPER_ORCHESTRA_PYTHON="/absolute/path/to/engine-venv/bin/python"
export PAPER_ORCHESTRA_REVISION="<full-approved-commit-SHA>"
```

The configured interpreter is used directly, so activating that environment
in the research directory is unnecessary. Keep the executable path inside the
virtualenv rather than replacing it with its resolved system-Python symlink.
Multiple research projects can share this installation.

Authentication follows the application's existing provider/search setup; see
[Copilot setup](../README.md#copilot-setup-and-verification). Copilot generation
uses separate SDK sessions, not the current chat. Other providers retain their
API/Vertex configuration requirements. The engine can load its application-root
`.env`; it does not automatically load a research-directory `.env`. Never put
secret values in the skill, research inputs, or command-line arguments.

Use compatible skill and engine revisions, initially the same published commit.
The helper checks the configured engine HEAD and refuses dirty runtime source.
It does not automatically pin Python dependencies or prove compatibility across
arbitrary skill/engine versions. Updates to either installation need review;
do not update the engine implicitly on every paper run.

## Install the skill into a research project

Install from a local checkout for development, or from a published revision
that contains the skill:

```bash
mkdir my-research-paper
cd my-research-paper
gh skill install /absolute/path/to/paper-orchestra paper-orchestra-writing \
  --from-local --agent github-copilot --scope project
```

This installs under `.agents/skills/paper-orchestra-writing/`, including its scaffold
and helpers. It does **not** install the root application or its dependencies.
After a release contains this skill, a pinned remote installation can use:

```bash
gh skill install vuanhduy/paper-orchestra skills/paper-orchestra-writing \
  --agent github-copilot --scope project --pin <same-published-commit-SHA>
```

That remote command does not install an unpublished local draft. For local
development, the approved engine pin may refer to the current clean runtime
checkout even while the skill itself is uncommitted. Do not describe that as a
published or fully reproducible release.

Open the research directory in VS Code/Copilot and reload skill discovery if
necessary. Ask:

> Use paper-orchestra-writing to scaffold this project and check my engine setup.

Equivalent offline commands:

```bash
python3 .agents/skills/paper-orchestra-writing/scripts/research_project.py init .
python3 .agents/skills/paper-orchestra-writing/scripts/run_pipeline.py doctor
```

Initialization preserves existing data and rejects conflicting scaffold paths.
`doctor` imports trusted engine code and checks the interpreter, revision,
runtime cleanliness, CLI options, and TeX executables. It makes no model/search
request and does not verify authentication, quotas, scientific inputs, or every
venue package. Missing setup fails explicitly; no software is auto-installed.
Engine settings can also be supplied with `--engine-dir`, `--python`, and
`--revision` on either `doctor` or `write`.

## Supply research inputs and generate

Fill `raw_materials/idea.md`, `experimental_log.md`, `methods.md`, `results.md`,
and `constraints.md`. Put figures with provenance in `raw_materials/figures/`
and list their exact names and grounded captions in `figures/info.json` under
`raw_materials/`. Put datasets in `datasets/`. Empty placeholders are not completed research.
Datasets are not automatically analyzed: supply traceable findings/logs.
The scaffold's `manuscript/` is for evidence tracking and optional interactive
editing; it is not the engine's generated manuscript.

Choose a trusted template directory containing `template.tex` and `guidelines.md`.
Approve the model provider, discovery backend, topic scope, and research
processing before running:

```bash
python3 .agents/skills/paper-orchestra-writing/scripts/run_pipeline.py write . \
  --template-dir /absolute/path/to/trusted-template \
  --provider copilot --model fusion --search openalex --cutoff 2026-12 \
  --approve-network
```

The example is not permission to send private research. Model services receive
research text and relevant images/PDF context. Discovery services receive
queries generated by the engine; those queries are not individually reviewed
by the wrapper. Google discovery requires Gemini even with another synthesis
provider. The cutoff is exclusive: strictly before the first day of YYYY-MM.

The helper's service declarations are checked before launch, not enforced as a
subprocess network firewall. The trusted engine/SDK owns authentication and
endpoint resolution. Review endpoint overrides and authorize additional
services explicitly. Do not claim automatic redaction or private/offline
model-assisted generation.

## Run isolation and outputs

Each invocation reserves a fresh `runs/run-<UTC timestamp>/`, or a new
`--run-name NAME`; existing runs and symlinked inputs/output directories are
rejected. Source research is never modified. The staged idea receives supplied
methods/constraints, and the staged experimental log receives supplied results,
with labeled sections and original text-input hashes. Figure metadata is
validated before launching the engine; missing metadata is not permission to
invent captions or ignore supplied images. Figure-free older projects get an
empty figure manifest only in the staged copy.

The helper invokes the existing CLI with explicit `idea.md`/experimental-log
filenames and selected model/search options. Plotting is disabled; supply your
own figures. It does not expose every advanced CLI option or implement a second
agent pipeline. The standalone search/compile helpers remain optional utilities.

Inspect the returned run:

- `pipeline_run.json`: pinned engine, selected options, command, input hashes,
  exit/result status, and `submission_ready: false`.
- `pipeline.log`: private engine diagnostics, potentially containing research.
- `raw_materials/`: staged inputs, not replacements for originals.
- Engine artifacts such as `outline.json`, `latex_writeup/`,
  `literature_agent_output/`, and `final_paper.pdf` when produced.

Exit `0` means generated, `2` means an incomplete draft with unresolved citations,
and `1` means failure; argparse syntax errors also use `2` without a run.
A zero-exit child without a PDF or with malformed citation status still fails.
Later failures retain earlier artifacts. A PDF elsewhere cannot satisfy the
current run. Inspect numerical claims, literature support, source/figures,
anonymity, venue rules, and the actual PDF before relying on it.

Update project `STATUS.md` with actual run paths, review/visual-inspection
coverage, citation and evidence gaps, and next actions. Interactive revisions
remain available on request; keep them separate from engine-generated results.
Neither generation nor compilation certifies scientific validity or submission
readiness.

## Offline validation

```bash
python -m unittest tests.test_copilot_skill tests.test_copilot_skill_pipeline -v
```

Tests use a local fake engine to execute the real subprocess boundary without
provider/search calls. Actual engine preflight and local LaTeX compilation are
checked separately. Offline checks do not establish live service behavior or
the scientific quality of a generated paper.
