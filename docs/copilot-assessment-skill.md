# CLI-backed Copilot assessment skill

The [paper-orchestra-assessment skill](../skills/paper-orchestra-assessment/SKILL.md)
assesses an existing PDF through the [assessment CLI](../paper_assessment_cli.py).
It preserves the application's extraction, prompts, literature discovery,
evidence checks, and extension planning instead of approximating them with
a shorter native-session review. For manuscript generation, use the separate
[writing skill](copilot-skill.md).

## Shared engine, independent skill

Both skills use one trusted engine checkout and Python 3.11+ environment:

```bash
export PAPER_ORCHESTRA_HOME="/absolute/path/to/paper-orchestra"
export PAPER_ORCHESTRA_PYTHON="/absolute/path/to/engine-venv/bin/python"
export PAPER_ORCHESTRA_REVISION="<full-approved-commit-SHA>"
```

Follow the [engine installation/provider setup](copilot-skill.md#install-the-engine-once-per-machine).
Keep the virtualenv executable path rather than resolving its system symlink.
Use compatible skill/engine revisions, initially the same published commit.
The helper verifies the engine HEAD and refuses dirty runtime source; it does
not pin dependencies or prove arbitrary version compatibility.

Unlike writing, assessment needs no LaTeX, experimental log, venue template,
or manuscript scaffold. Its environment needs the normal application
dependencies, including PyMuPDF. Local English Tesseract OCR is optional.
Nothing automatically installs dependencies, logs in, or updates the engine.

## Install

For a local checkout:

```bash
mkdir my-paper-assessment
cd my-paper-assessment
gh skill install /absolute/path/to/paper-orchestra paper-orchestra-assessment \
  --from-local --agent github-copilot --scope project
```

After a published revision contains the skill:

```bash
gh skill install vuanhduy/paper-orchestra skills/paper-orchestra-assessment \
  --agent github-copilot --scope project --pin <same-published-commit-SHA>
```

Installation copies the skill and helper, not the root application or its
environment. It does not depend on installing the writing skill.
Local development can use a pinned clean runtime while the skill is unpublished.
Reload Copilot skill discovery when necessary, then ask:

> Use paper-orchestra-assessment to check my setup and assess this PDF after
> I approve the model/search processing.

The offline setup check is:

```bash
python3 .agents/skills/paper-orchestra-assessment/scripts/run_assessment.py doctor
```

It imports trusted engine code and checks Python/imports, revision, runtime
cleanliness, and CLI options. It does not check live credentials, quotas,
OCR readiness, or scientific quality. Equivalent flags are `--engine-dir`,
`--python`, and `--revision`.

## Assess

```bash
python3 .agents/skills/paper-orchestra-assessment/scripts/run_assessment.py assess . \
  --paper-pdf /research/source/paper.pdf \
  --provider copilot --model fusion --search openalex --cutoff 2026-12 \
  --approve-network
```

Choose and approve actual providers and research processing; examples are not
permission. The cutoff is exclusive, strictly before the first day of YYYY-MM.
Optional flags:

- `--research-context goals.md`: UTF-8 goals/context, at most 32,000 characters.
- `--journal-guidelines policy.md`: equally bounded user-supplied policy evidence.
- `--publication-date YYYY-MM-DD`: confirmed date; otherwise classification is unknown.
- `--ocr auto`: opt-in local English OCR; default `off`.
- `--run-name NAME`: a new simple run directory name.

The engine sends PDF-derived text and optional context/guidance to the model,
and generated topic queries to discovery. The PDF/page images are not uploaded
by this text-first workflow. OCR uses local PyMuPDF/Tesseract, not hosted OCR.
See [OCR installation and coverage limitations](paper-assessment.md#optional-ocr-and-coverage-limits).
Missing OCR support or requested OCR failures remain errors, without remote
fallback or an installation. Google discovery requires Gemini/Semantic Scholar
even with another synthesis provider.

Copilot uses separate SDK sessions, not this conversation. The engine can load
its application-root environment configuration, not automatically a project
`.env`. Keep credentials out of inputs and arguments. Host declarations are
approval checks, not a subprocess firewall or automatic redaction. Review
endpoint overrides and additional services explicitly.

## Runs and handoff

The helper creates `runs/assessment-<UTC timestamp>/` or the new named run:

```text
assessment_run.json        # wrapper options, input hashes, actual result
assessment.log             # private child diagnostics
inputs/                    # copies of only the named inputs
literature_cache/          # run-local cache, when used
assessment/                # original CLI output in its required fresh directory
```

Original PDF/context/guidance files are not changed. Symlinked inputs, project
roots, and run directories are rejected. Existing runs cannot be overwritten
or resumed. Keep source research, extracted text, caches, and logs private;
the helper does not initialize Git or change project ignore rules automatically.

On exit `0`/`2`, inspect all [seven engine artifacts](paper-assessment.md#outputs-and-exit-status).
The helper verifies JSON object shapes, complete/partial stage consistency,
the staged source hash, and citation status. Exit `0` means complete within
the text-first scope, `2` means partial evidence/coverage, and `1` means failure.
Argparse syntax errors can also return `2` without a run.
Failures retain earlier artifacts; inspect both wrapper and engine status.

Review source-page quotations and coverage, OCR, critical numbers/figures,
literature support, and roadmap feasibility. Record visual-inspection gaps
and unknown journal/publication metadata. No status certifies scientific
validity, novelty, publisher permissions, or submission readiness.
Experiments and manuscript generation need separate approval and are not run
by this skill. Advanced model-role/cache controls remain available through
the application CLI rather than being duplicated here.

## Offline validation

```bash
python -m unittest tests.test_copilot_assessment_skill -v
```

Tests execute a real subprocess boundary against a local fake engine, with
complete/partial/failure cases and no live model/search requests. They do not
establish real-paper scientific quality or live-service behavior.
