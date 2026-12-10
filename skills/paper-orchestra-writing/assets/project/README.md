# Research paper workspace

Use the installed **paper-orchestra-writing** skill in Copilot:

> Review my inputs and engine setup, then run the PaperOrchestra writing CLI
> after I approve the model/search services and research processing.

Fill in the Markdown files under `raw_materials/`. Put datasets in `datasets/`
and figures plus provenance descriptions in `raw_materials/figures/`.
Do not commit confidential data or credentials. Decide what can leave this
directory before approving external literature queries.

- `STATUS.md`: progress, blockers, and next actions.
- `manuscript/`: outline, claims/evidence ledger, review, LaTeX, and bibliography.
- `literature/`: search responses, verified citation map, unresolved hints,
  and locally supplied PDFs.
- `build/`: compiler output only; a PDF does not imply submission readiness.
- `runs/`: fresh CLI generation runs, with private logs and actual engine outputs.

The scaffold is a generic article for optional interactive editing. Default
generation uses a separately installed PaperOrchestra engine and its original
prompts, Python dependencies, configured provider access, and local
`pdflatex`/`bibtex`. Supply a trusted engine template directory containing
`template.tex` and `guidelines.md`.

Configure `PAPER_ORCHESTRA_HOME`, `PAPER_ORCHESTRA_PYTHON`, and the full pinned
`PAPER_ORCHESTRA_REVISION`, then ask the skill to run its `doctor` check.
Copilot-provider generation uses separate SDK sessions. Model inputs and
generated literature queries leave the project through approved services.
The engine's application-root environment configuration is used, not
automatically this project's `.env`. Never paste secrets into project files.
The generated manuscript is in the returned run, not this scaffold's template.
