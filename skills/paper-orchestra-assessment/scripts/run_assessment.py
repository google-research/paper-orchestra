# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Check a pinned engine and launch its existing PDF-assessment CLI."""

import argparse
from datetime import date, datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


SKILL_DIR = Path(__file__).resolve().parents[1]
SERVICE_HOSTS = {
    "copilot": {"github.com", "api.github.com", "*.githubcopilot.com", "copilot-proxy.githubusercontent.com"},
    "openai": {"api.openai.com"},
    "gemini": {"generativelanguage.googleapis.com", "aiplatform.googleapis.com", "*.aiplatform.googleapis.com", "oauth2.googleapis.com"},
    "openalex": {"api.openalex.org", "export.arxiv.org", "arxiv.org"},
    "semantic_scholar": {"api.semanticscholar.org"},
}
ARTIFACTS = (
    "source_pages.json", "assessment.json", "literature.json",
    "unresolved_citations.json", "extension_roadmap.json",
    "assessment_report.md", "run_status.json",
)
STAGES = {"ingestion", "assessment", "literature", "roadmap", "report"}
REQUIRED_OPTIONS = (
    "--paper_pdf", "--output_dir", "--ocr", "--publication_date",
    "--research_context", "--journal_guidelines", "--llm_provider",
    "--llm_model", "--literature_search", "--research_cutoff", "--literature_cache_dir",
)


def security_policy() -> dict:
    policy = json.loads((SKILL_DIR / "config.json").read_text(encoding="utf-8"))["security"]
    if policy["network"]["requireTls"] is not True:
        raise ValueError("Skill policy must require TLS.")
    return policy


def checked_output(command: list[str], cwd: Path) -> str:
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=90)
    if result.returncode:
        missing = re.search(r"ModuleNotFoundError: No module named ('[^'\n]+')", result.stderr)
        detail = f" Missing Python module: {missing[1]}." if missing else ""
        raise ValueError(
            f"Engine preflight failed for {command[0]}.{detail} "
            "Check the trusted checkout and interpreter; no dependencies were installed."
        )
    return result.stdout.strip()


def doctor(engine_dir: str | None, python: str | None, revision: str | None) -> dict:
    security_policy()
    if not engine_dir or not python or not revision:
        raise ValueError(
            "Configure PAPER_ORCHESTRA_HOME, PAPER_ORCHESTRA_PYTHON, and "
            "PAPER_ORCHESTRA_REVISION, or pass --engine-dir, --python, and --revision."
        )
    if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise ValueError("Engine revision must be a full Git commit SHA.")
    engine = Path(engine_dir).expanduser().resolve()
    interpreter = Path(python).expanduser().absolute()
    if not interpreter.is_file() or not os.access(interpreter, os.X_OK):
        raise ValueError("Configured Python interpreter is missing or not executable.")
    for relative in (
        "paper_assessment_cli.py", "requirements.txt", "methods/paper_assessor.py",
        "utils/document_ingestion.py", "utils/workflow_config.py",
    ):
        if not (engine / relative).is_file():
            raise ValueError(f"Engine checkout is missing {relative}.")
    actual = checked_output(["git", "rev-parse", "HEAD"], engine)
    if actual.lower() != revision.lower():
        raise ValueError("Engine HEAD differs from the configured pinned revision.")
    dirty = checked_output([
        "git", "status", "--porcelain", "--untracked-files=normal", "--",
        "paper_assessment_cli.py", "requirements.txt", "methods", "utils",
    ], engine)
    if dirty:
        raise ValueError("Engine runtime files have uncommitted changes; use a clean pinned checkout.")
    checked_output([
        str(interpreter), "-B", "-c",
        "import sys\nif sys.version_info < (3, 11):\n"
        "    raise SystemExit('Python 3.11+ required')\nimport methods.paper_assessor",
    ], engine)
    help_text = checked_output([str(interpreter), "-B", str(engine / "paper_assessment_cli.py"), "--help"], engine)
    if any(option not in help_text for option in REQUIRED_OPTIONS):
        raise ValueError("Engine assessment CLI is incompatible with this skill.")
    return {"engine_dir": str(engine), "python": str(interpreter), "revision": actual}


def file_hash(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def assess(
    project: Path, *, paper_pdf: Path, engine_dir: str | None, python: str | None,
    revision: str | None, provider: str, model: str, search: str, cutoff: str,
    ocr: str = "off", publication_date: str | None = None,
    research_context: Path | None = None, journal_guidelines: Path | None = None,
    approve_network: bool = False, run_name: str | None = None,
) -> tuple[Path, dict]:
    if not approve_network:
        raise ValueError("Assessment sends PDF-derived text to services; explicit --approve-network is required.")
    policy = security_policy()
    services = {provider, search}
    if search == "gemini_google":
        services.remove(search)
        services.update(("gemini", "semantic_scholar"))
    if any(service not in SERVICE_HOSTS for service in services):
        raise ValueError("Unsupported model or search provider.")
    required = set().union(*(SERVICE_HOSTS[service] for service in services))
    if not required <= set(policy["network"]["allowedHosts"]):
        raise ValueError("Selected services are not authorized by the skill configuration.")
    if not model.strip():
        raise ValueError("A model must be selected explicitly.")
    if not re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", cutoff) or cutoff.startswith("0000"):
        raise ValueError("Research cutoff must be YYYY-MM.")
    if ocr not in ("off", "auto"):
        raise ValueError("OCR must be off or auto.")
    if publication_date is not None:
        if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", publication_date):
            raise ValueError("Publication date must be YYYY-MM-DD.")
        date.fromisoformat(publication_date)
    sources = {"paper_pdf": paper_pdf}
    if research_context is not None:
        sources["research_context"] = research_context
    if journal_guidelines is not None:
        sources["journal_guidelines"] = journal_guidelines
    for role, source in sources.items():
        if source.is_symlink() or not source.is_file():
            raise ValueError(f"Supply a local, non-symlink file for {role}.")
        if role != "paper_pdf":
            with source.open(encoding="utf-8") as file:
                if len(file.read(32001)) > 32000:
                    raise ValueError("Each optional context document is limited to 32000 characters.")
    with paper_pdf.open("rb") as file:
        if file.read(5) != b"%PDF-":
            raise ValueError("The supplied source does not have a PDF header.")
    if project.is_symlink():
        raise ValueError("Research directory must not be a symbolic link.")
    project = project.resolve()
    runs = project / "runs"
    if runs.is_symlink() or not runs.resolve().is_relative_to(project):
        raise ValueError("Run output must stay inside the research project.")
    name = run_name or datetime.now(timezone.utc).strftime("assessment-%Y%m%dT%H%M%S%fZ")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,80}", name):
        raise ValueError("Run name must be a simple directory name, not a path.")
    output = runs / name
    if output.exists() or output.is_symlink():
        raise ValueError("Run output already exists; choose a fresh run name.")
    engine = doctor(engine_dir, python, revision)
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running", "submission_ready": False, "engine": engine,
        "provider": provider, "model": model, "search": search, "cutoff": cutoff,
        "ocr": ocr, "publication_date": publication_date, "inputs": {},
        "source_project": str(project),
    }

    def save() -> None:
        (output / "assessment_run.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    save()
    try:
        staged = output / "inputs"
        staged.mkdir()
        for role, source in sources.items():
            destination = staged / ("paper.pdf" if role == "paper_pdf" else role + ".md")
            digest = file_hash(source)
            shutil.copyfile(source, destination)
            if file_hash(destination) != digest:
                raise ValueError("A source changed while staging; inspect inputs and start a fresh run.")
            report["inputs"][role] = {
                "source": str(source.resolve()), "staged": str(destination), "sha256": digest,
            }
        artifacts = output / "assessment"
        command = [
            engine["python"], str(Path(engine["engine_dir"]) / "paper_assessment_cli.py"),
            "--paper_pdf", str(staged / "paper.pdf"), "--output_dir", str(artifacts),
            "--llm_provider", provider, "--llm_model", model,
            "--literature_search", search, "--research_cutoff", cutoff, "--ocr", ocr,
            "--literature_cache_dir", str(output / "literature_cache"),
        ]
        if publication_date is not None:
            command.extend(("--publication_date", publication_date))
        for role in ("research_context", "journal_guidelines"):
            if role in sources:
                command.extend(("--" + role, str(staged / (role + ".md"))))
        report["command"] = command
        report["artifacts_dir"] = str(artifacts)
        save()
        with (output / "assessment.log").open("w", encoding="utf-8") as log:
            child = subprocess.run(command, cwd=project, stdout=log, stderr=subprocess.STDOUT)
        report["exit_code"] = child.returncode
        if child.returncode not in (0, 2):
            raise ValueError(f"Assessment CLI exited {child.returncode}; see {output / 'assessment.log'}.")
        payloads = {}
        for filename in ARTIFACTS:
            path = artifacts / filename
            text = path.read_text(encoding="utf-8")
            if not text.strip():
                raise ValueError(f"Assessment CLI produced an empty {filename}.")
            if filename.endswith(".json"):
                payloads[filename] = json.loads(text)
                if not isinstance(payloads[filename], dict):
                    raise ValueError(f"Assessment CLI produced malformed {filename}.")
        status = payloads["run_status.json"]
        expected = "complete" if child.returncode == 0 else "partial"
        stages = status.get("stages")
        if (
            status.get("status") != expected or not isinstance(stages, dict)
            or set(stages) != STAGES or any(value not in ("complete", "partial") for value in stages.values())
            or (expected == "partial") != ("partial" in stages.values())
        ):
            raise ValueError("Assessment CLI exit and stage status disagree.")
        document = payloads["source_pages.json"]
        if document.get("sha256") != report["inputs"]["paper_pdf"]["sha256"]:
            raise ValueError("Assessment source hash does not match the staged PDF.")
        issues = payloads["unresolved_citations.json"].get("unresolved_citations")
        if not isinstance(issues, list) or (issues and expected == "complete"):
            raise ValueError("Assessment CLI produced inconsistent unresolved-citation status.")
        report.update(status=expected, unresolved_citation_count=len(issues))
        save()
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        report.update(status="failed", error_type=type(error).__name__)
        save()
        raise
    except KeyboardInterrupt:
        report["status"] = "interrupted"
        save()
        raise
    return output, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("doctor", "assess"):
        command = commands.add_parser(name)
        command.add_argument("--engine-dir", default=os.environ.get("PAPER_ORCHESTRA_HOME"))
        command.add_argument("--python", default=os.environ.get("PAPER_ORCHESTRA_PYTHON"))
        command.add_argument("--revision", default=os.environ.get("PAPER_ORCHESTRA_REVISION"))
        if name == "assess":
            command.add_argument("project", type=Path)
            command.add_argument("--paper-pdf", type=Path, required=True)
            command.add_argument("--provider", choices=("copilot", "openai", "gemini"), required=True)
            command.add_argument("--model", required=True)
            command.add_argument("--search", choices=("openalex", "semantic_scholar", "gemini_google"), required=True)
            command.add_argument("--cutoff", required=True)
            command.add_argument("--ocr", choices=("off", "auto"), default="off")
            command.add_argument("--publication-date")
            command.add_argument("--research-context", type=Path)
            command.add_argument("--journal-guidelines", type=Path)
            command.add_argument("--run-name")
            command.add_argument("--approve-network", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "doctor":
            print(json.dumps(doctor(args.engine_dir, args.python, args.revision), indent=2))
            return 0
        output, report = assess(
            args.project, paper_pdf=args.paper_pdf, engine_dir=args.engine_dir,
            python=args.python, revision=args.revision, provider=args.provider,
            model=args.model, search=args.search, cutoff=args.cutoff, ocr=args.ocr,
            publication_date=args.publication_date, research_context=args.research_context,
            journal_guidelines=args.journal_guidelines, approve_network=args.approve_network,
            run_name=args.run_name,
        )
        print(f"{report['status']}: {output}")
        return 2 if report["status"] == "partial" else 0
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
