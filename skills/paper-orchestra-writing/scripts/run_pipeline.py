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

"""Check a pinned PaperOrchestra installation and launch its existing writing CLI."""

import argparse
from datetime import datetime, timezone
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
REQUIRED_OPTIONS = (
    "--raw_materials_dir", "--output_dir", "--latex_template_dir",
    "--idea_filename", "--llm_provider", "--llm_model", "--literature_search",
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
        "paper_writing_cli.py", "requirements.txt", "methods/paper_writer.py",
        "utils/workflow_config.py",
    ):
        if not (engine / relative).is_file():
            raise ValueError(f"Engine checkout is missing {relative}.")
    actual = checked_output(["git", "rev-parse", "HEAD"], engine)
    if actual.lower() != revision.lower():
        raise ValueError("Engine HEAD differs from the configured pinned revision.")
    dirty = checked_output([
        "git", "status", "--porcelain", "--untracked-files=normal", "--",
        "paper_writing_cli.py", "requirements.txt", "methods", "utils",
    ], engine)
    if dirty:
        raise ValueError("Engine runtime files have uncommitted changes; use a clean pinned checkout.")
    checked_output([
        str(interpreter), "-B", "-c",
        "import sys\nif sys.version_info < (3, 11):\n"
        "    raise SystemExit('Python 3.11+ required')\nimport methods.paper_writer",
    ], engine)
    help_text = checked_output([str(interpreter), "-B", str(engine / "paper_writing_cli.py"), "--help"], engine)
    if any(option not in help_text for option in REQUIRED_OPTIONS):
        raise ValueError("Engine CLI is incompatible with this skill.")
    missing = [tool for tool in ("pdflatex", "bibtex") if not shutil.which(tool)]
    if missing:
        raise ValueError("Missing local compilation tools: " + ", ".join(missing))
    return {"engine_dir": str(engine), "python": str(interpreter), "revision": actual}


def write_paper(
    project: Path, *, engine_dir: str | None, python: str | None, revision: str | None,
    template_dir: Path, provider: str, model: str, search: str, cutoff: str,
    approve_network: bool = False, run_name: str | None = None,
) -> tuple[Path, dict]:
    if not approve_network:
        raise ValueError("Writing sends research to model/search services; explicit --approve-network is required.")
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
    name = run_name or datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%S%fZ")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,80}", name):
        raise ValueError("Run name must be a simple directory name, not a path.")
    if project.is_symlink():
        raise ValueError("Research directory must not be a symbolic link.")
    project = project.resolve()
    materials = project / "raw_materials"
    if not materials.is_dir() or materials.is_symlink() or any(
        path.is_symlink() for path in materials.rglob("*")
    ):
        raise ValueError("Research inputs must be local files without symbolic links.")
    for filename in ("idea.md", "experimental_log.md"):
        if not (materials / filename).is_file() or not (materials / filename).read_text(encoding="utf-8").strip():
            raise ValueError(f"Supply a nonempty raw_materials/{filename}.")
    figures = materials / "figures"
    if figures.exists() and not figures.is_dir():
        raise ValueError("raw_materials/figures must be a directory.")
    image_names = {
        path.relative_to(figures).as_posix() for path in figures.rglob("*")
        if path.is_file() and path.suffix.lower() in (".pdf", ".png", ".jpg", ".jpeg", ".gif", ".webp")
    }
    manifest = figures / "info.json"
    figure_records = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else []
    if not isinstance(figure_records, list):
        raise ValueError("Figure info.json must contain a list of name/caption objects.")
    described = set()
    for record in figure_records:
        if not isinstance(record, dict) or any(
            not isinstance(record.get(key), str) or not record[key].strip()
            for key in ("name", "caption")
        ):
            raise ValueError("Each figure needs a nonempty name and evidence-grounded caption.")
        name_in_manifest = record["name"]
        if not Path(name_in_manifest).suffix:
            name_in_manifest += ".png"
        if name_in_manifest not in image_names or name_in_manifest in described:
            raise ValueError("Figure metadata must identify unique, supplied image files.")
        described.add(name_in_manifest)
    if image_names != described:
        raise ValueError("Describe every supplied figure in raw_materials/figures/info.json before generation.")
    template = template_dir.resolve()
    if not all((template / name).is_file() for name in ("template.tex", "guidelines.md")):
        raise ValueError("Trusted template directory needs template.tex and guidelines.md.")
    runs = project / "runs"
    if runs.is_symlink() or not runs.resolve().is_relative_to(project):
        raise ValueError("Run output must stay inside the research project.")
    output = runs / name
    if output.exists() or output.is_symlink():
        raise ValueError("Run output already exists; choose a fresh run name.")
    engine = doctor(engine_dir, python, revision)
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running", "submission_ready": False, "engine": engine,
        "provider": provider, "model": model, "search": search, "cutoff": cutoff,
        "source_project": str(project), "input_sha256": {},
    }

    def save() -> None:
        (output / "pipeline_run.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    save()
    try:
        staged = output / "raw_materials"
        shutil.copytree(materials, staged)
        if not manifest.exists():
            (staged / "figures").mkdir(exist_ok=True)
            (staged / "figures/info.json").write_text("[]\n", encoding="utf-8")
        for target, extras in (
            ("idea.md", ("methods.md", "constraints.md")),
            ("experimental_log.md", ("results.md",)),
        ):
            content = (materials / target).read_text(encoding="utf-8")
            for filename in (target, *extras):
                source = materials / filename
                if source.is_file():
                    text = source.read_text(encoding="utf-8")
                    report["input_sha256"][filename] = hashlib.sha256(source.read_bytes()).hexdigest()
                    if filename != target:
                        content += f"\n\n# Supplied {filename}\n\n{text}"
            (staged / target).write_text(content, encoding="utf-8")
        command = [
            engine["python"], str(Path(engine["engine_dir"]) / "paper_writing_cli.py"),
            "--raw_materials_dir", str(staged), "--output_dir", str(output),
            "--latex_template_dir", str(template), "--idea_filename", "idea.md",
            "--experimental_log_filename", "experimental_log.md",
            "--llm_provider", provider, "--llm_model", model,
            "--literature_search", search, "--research_cutoff", cutoff, "--use_plotting", "false",
        ]
        report["command"] = command
        save()
        with (output / "pipeline.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(command, cwd=project, stdout=log, stderr=subprocess.STDOUT)
        report["exit_code"] = result.returncode
        if result.returncode:
            raise ValueError(f"Writing CLI exited {result.returncode}; see {output / 'pipeline.log'}.")
        pdf = output / "final_paper.pdf"
        with pdf.open("rb") as file:
            if file.read(5) != b"%PDF-":
                raise ValueError("Writing CLI did not produce a valid PDF header.")
        citations = output / "literature_agent_output" / "unresolved_citations.json"
        issues = []
        if citations.exists():
            payload = json.loads(citations.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or not isinstance(payload.get("unresolved_citations"), list):
                raise ValueError("Writing CLI produced malformed unresolved-citation status.")
            issues = payload["unresolved_citations"]
        report["unresolved_citation_count"] = len(issues)
        report["status"] = "incomplete_draft" if issues else "generated"
        report["pdf"] = str(pdf)
        save()
    except (OSError, ValueError) as error:
        report["status"] = "failed"
        report["error_type"] = type(error).__name__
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
    for name in ("doctor", "write"):
        command = commands.add_parser(name)
        command.add_argument("--engine-dir", default=os.environ.get("PAPER_ORCHESTRA_HOME"))
        command.add_argument("--python", default=os.environ.get("PAPER_ORCHESTRA_PYTHON"))
        command.add_argument("--revision", default=os.environ.get("PAPER_ORCHESTRA_REVISION"))
        if name == "write":
            command.add_argument("project", type=Path)
            command.add_argument("--template-dir", type=Path, required=True)
            command.add_argument("--provider", choices=("copilot", "openai", "gemini"), required=True)
            command.add_argument("--model", required=True)
            command.add_argument("--search", choices=("openalex", "semantic_scholar", "gemini_google"), required=True)
            command.add_argument("--cutoff", required=True)
            command.add_argument("--run-name")
            command.add_argument("--approve-network", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "doctor":
            print(json.dumps(doctor(args.engine_dir, args.python, args.revision), indent=2))
            return 0
        output, report = write_paper(
            args.project, engine_dir=args.engine_dir, python=args.python, revision=args.revision,
            template_dir=args.template_dir, provider=args.provider, model=args.model,
            search=args.search, cutoff=args.cutoff,
            approve_network=args.approve_network, run_name=args.run_name,
        )
        print(f"{report['status']}: {output}")
        return 2 if report["status"] == "incomplete_draft" else 0
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
