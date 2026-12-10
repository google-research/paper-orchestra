# CLI-backed assessment workflow

## Inputs and readiness

Use only the selected source PDF and optional UTF-8 research-context and journal
guidance files. Each optional text file is limited to 32,000 characters.
The helper checks the PDF header; the engine performs actual PDF validation.
Encrypted, corrupt, or unreadable documents can still fail extraction.
No writing scaffold, experimental log, venue template, or LaTeX installation
is needed. Inspect existing research/status files without overwriting them.

Use the same trusted engine installation and non-secret settings as the writing
skill: `PAPER_ORCHESTRA_HOME`, `PAPER_ORCHESTRA_PYTHON`, and
`PAPER_ORCHESTRA_REVISION` (full 40-character commit SHA). Initially install
compatible skill/engine revisions from the same published commit. For local
development, a clean runtime checkout can be pinned while the skill is still
unpublished. Neither helper installs dependencies, authenticates, or updates code.
Preflight executes application code and therefore requires a trusted installation.
Keep the virtualenv interpreter path rather than resolving its system symlink.

Run the installed `scripts/run_assessment.py doctor` with these settings or
`--engine-dir`, `--python`, and `--revision`. It checks Python 3.11+, engine
imports (including PDF extraction dependencies), clean pinned runtime source,
and expected assessment CLI options. It does not check live access, quotas,
or OCR installation. Do not run a model-assisted review as a setup fallback.

## Processing and permission

Select provider/model, discovery backend, and exclusive YYYY-MM cutoff explicitly.
Approval covers the named research inputs, selected services, and topic scope,
not arbitrary uploads or individual pre-reviewed queries: the engine generates
queries during execution. Google discovery needs Gemini and Semantic Scholar
even with another synthesis provider. Endpoint overrides need explicit review.
Host declarations are not OS-level enforcement or automatic redaction.

PDF-derived text, optional context, and optional journal guidance go to the model.
The PDF and page images are not uploaded by the text-first assessment workflow.
Original inputs, extracted text, caches, artifacts, and logs can contain private
research; do not publish them. The engine can read application-root environment
configuration; credentials are not copied into the research project.
Copilot generation uses separate SDK sessions, not this conversation.

OCR defaults to `off`. With explicit `--ocr auto`, PyMuPDF uses local English
Tesseract recognition on pages selected by the engine's recovery heuristics.
It requires local English tessdata, sometimes configured by `TESSDATA_PREFIX`.
Preflight does not certify OCR availability. Missing support or requested OCR
failure remains an error; no remote OCR fallback or software installation is
authorized. OCR-derived coverage is flagged and can yield a partial report.

Use a confirmed `--publication-date YYYY-MM-DD` only when supplied; otherwise
historical literature classification remains unknown. Optional
`--journal-guidelines` are user-supplied policy evidence, not independently
verified current rules or a suitability certification.

## Invoke and isolate

```bash
python3 "<absolute-skill-dir>/scripts/run_assessment.py" assess "<research-dir>" \
  --paper-pdf "<source.pdf>" \
  --provider copilot --model fusion --search openalex --cutoff YYYY-MM \
  --approve-network
```

Optional: `--research-context goals.md`, `--journal-guidelines policy.md`,
`--publication-date YYYY-MM-DD`, `--ocr auto`, and `--run-name NAME`.
Relative input paths are relative to the invocation directory. The research
directory is created if needed. Symlinked inputs/project roots/run directories,
existing named runs, and path-like run names are rejected.

The helper reserves `runs/assessment-<UTC timestamp>/` (or the chosen new name)
and copies only the named inputs into `inputs/`, recording their original
paths and SHA-256 hashes. The CLI writes to the still-new `assessment/` child
directory because its own output contract rejects existing directories.
`literature_cache/` is run-local rather than the shared engine's default cache.
The helper does not expose every advanced CLI option or implement a second
assessment pipeline; use the application directly when advanced controls are needed.

## Validate and hand off

The outer run contains `assessment_run.json`, `assessment.log`, `inputs/`,
`literature_cache/` when used, and `assessment/` with the original CLI artifacts:

- `source_pages.json`: source hash, embedded/OCR extraction, warnings, coverage.
- `assessment.json`: grounded observations and reviewed chunks.
- `literature.json`: queries, abstract evidence, provenance, coverage limits.
- `unresolved_citations.json`: individual literature-evidence misses.
- `extension_roadmap.json`: proposed work, success criteria, and dependencies.
- `assessment_report.md`: readable report.
- `run_status.json`: engine configuration and stage results.

Exit `0` means complete within the documented text-first scope; `2` means partial
coverage/evidence; `1` means failure. Argparse errors can also return `2` without
a run. On `0`/`2`, the helper requires all seven artifacts, JSON object shapes,
consistent stage/exit status, the staged PDF's source hash, and citation status.
These are output-contract checks, not an independent scientific schema review.
Later failures retain earlier artifacts and the private log; do not overwrite
or silently resume runs. A report in another run cannot satisfy this run.

Inspect the manifest, CLI status, report, source coverage, citation misses,
and roadmap together. A partial result is not a successful complete assessment.
Record visual-inspection limitations and unknown source/journal metadata.
Source observations are page/chunk-grounded; scientific interpretations,
abstract comparisons, novelty, equations, tables, and experimental validity
still need researcher review. Require separate approval before experiments,
manuscript generation, or acting on publisher requirements.
