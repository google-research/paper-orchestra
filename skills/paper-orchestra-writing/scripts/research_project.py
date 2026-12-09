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

"""Portable project helpers; no dependency on the PaperOrchestra application."""

import argparse
import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request


SKILL_DIR = Path(__file__).resolve().parents[1]


def initialize(root: Path) -> list[str]:
    if root.is_symlink():
        raise ValueError("Research directory must not be a symbolic link.")
    root = root.resolve()
    assets = SKILL_DIR / "assets" / "project"
    files = sorted(path for path in assets.rglob("*") if path.is_file())
    if not files:
        raise ValueError("Skill scaffold assets are missing.")
    relative_files = [path.relative_to(assets) for path in files]
    directories = {Path("datasets"), Path("literature/pdfs"), Path("build")}
    directories.update(parent for path in relative_files for parent in path.parents if parent != Path("."))
    conflicts = []
    for relative in [*relative_files, *directories]:
        target = root / relative
        if (
            target.is_symlink() or not target.resolve().is_relative_to(root)
            or (relative in relative_files and target.exists())
            or (relative in directories and target.exists() and not target.is_dir())
        ):
            conflicts.append(str(relative))
    if root.exists() and not root.is_dir():
        conflicts.append(str(root))
    if conflicts:
        raise ValueError("Scaffold conflicts; no files replaced: " + ", ".join(sorted(set(conflicts))))
    root.mkdir(parents=True, exist_ok=True)
    for relative in sorted(directories):
        (root / relative).mkdir(parents=True, exist_ok=True)
    for source, relative in zip(files, relative_files):
        with (root / relative).open("xb") as destination:
            destination.write(source.read_bytes())
    return [str(path) for path in relative_files]


def cutoff_date(value: str) -> datetime.date:
    if not re.fullmatch(r"\d{4}-\d{2}", value):
        raise ValueError("Cutoff must be YYYY-MM.")
    year, month = map(int, value.split("-"))
    first = datetime.date(year, month, 1)
    if first == datetime.date.min:
        raise ValueError("Cutoff must leave at least one preceding day.")
    return first - datetime.timedelta(days=1)


def abstract_text(inverted: dict | None) -> str | None:
    if inverted is None:
        return None
    if not isinstance(inverted, dict):
        raise ValueError("Malformed OpenAlex abstract index.")
    positions = {}
    for word, offsets in inverted.items():
        if not isinstance(word, str) or not isinstance(offsets, list):
            raise ValueError("Malformed OpenAlex abstract index.")
        for offset in offsets:
            if type(offset) is not int or offset < 0 or offset in positions:
                raise ValueError("Malformed OpenAlex abstract positions.")
            positions[offset] = word
    return " ".join(positions[index] for index in sorted(positions)) or None


class RejectRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Search redirects are not authorized by the skill configuration.")


def search(query: str, cutoff: str, limit: int) -> dict:
    if not query.strip() or not 1 <= limit <= 50:
        raise ValueError("Provide a nonempty query and a limit between 1 and 50.")
    boundary = cutoff_date(cutoff)
    config = json.loads((SKILL_DIR / "config.json").read_text(encoding="utf-8"))
    network = config["security"]["network"]
    if network.get("requireTls") is not True or "api.openalex.org" not in network["allowedHosts"]:
        raise ValueError("Skill configuration does not authorize HTTPS OpenAlex searches.")
    params = {
        "search": query, "filter": f"to_publication_date:{boundary.isoformat()}",
        "per-page": str(limit),
    }
    key = os.environ.get("OPENALEX_API_KEY")
    if key:
        if "OPENALEX_API_KEY" not in config["security"]["authentication"]["secretEnvironmentVariables"]:
            raise ValueError("Skill configuration does not authorize the search credential.")
        params["api_key"] = key
    request = urllib.request.Request(
        "https://api.openalex.org/works?" + urllib.parse.urlencode(params),
        headers={"User-Agent": "PaperOrchestra-Skill/1.0", "Accept": "application/json"},
    )
    try:
        with urllib.request.build_opener(RejectRedirects()).open(request, timeout=30) as response:
            data = json.load(response)
    except urllib.error.HTTPError as error:
        raise ValueError(f"OpenAlex request failed (HTTP {error.code}); check authentication, quota, and service status.") from None
    except (urllib.error.URLError, TimeoutError):
        raise ValueError("OpenAlex network request failed; no successful search was recorded.") from None
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise ValueError("Malformed OpenAlex response: results must be a list.")
    candidates = []
    for record in data["results"]:
        if not isinstance(record, dict):
            raise ValueError("Malformed OpenAlex paper record.")
        title, identifier = record.get("title"), record.get("id")
        if not isinstance(title, str) or not title.strip() or not isinstance(identifier, str):
            raise ValueError("Malformed OpenAlex paper identity.")
        raw_date = record.get("publication_date")
        if not isinstance(raw_date, str):
            raise ValueError("OpenAlex paper is missing an exact publication date.")
        published = datetime.date.fromisoformat(raw_date)
        if published > boundary:
            continue
        authorships = record.get("authorships")
        if not isinstance(authorships, list):
            raise ValueError("Malformed OpenAlex authorships.")
        authors = []
        for entry in authorships:
            author = entry.get("author") if isinstance(entry, dict) else None
            name = author.get("display_name") if isinstance(author, dict) else None
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Malformed OpenAlex author identity.")
            authors.append(name)
        candidates.append({
            "id": identifier, "title": title, "authors": authors,
            "publication_date": raw_date, "year": published.year,
            "doi": record.get("doi"),
            "abstract": abstract_text(record.get("abstract_inverted_index")),
            "verification": "candidate-only; identity and claim support require review",
        })
    return {
        "service": "OpenAlex", "query": query, "cutoff": cutoff,
        "retrieved_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "candidates": candidates,
    }


def compile_project(root: Path) -> Path:
    root = root.resolve()
    source = root / "manuscript" / "main.tex"
    build = root / "build"
    if not source.is_file() or source.is_symlink() or not source.resolve().is_relative_to(root):
        raise ValueError("Project needs a local manuscript/main.tex.")
    if build.is_symlink() or not build.resolve().is_relative_to(root):
        raise ValueError("Build directory must stay inside the research project.")
    build.mkdir(exist_ok=True)
    report = build / "compilation.json"
    if any(path.is_symlink() for path in build.iterdir()):
        raise ValueError("Build output must not contain symbolic links.")
    report.write_text(json.dumps({"status": "checking", "submission_ready": False}) + "\n")
    try:
        missing = [tool for tool in ("pdflatex", "bibtex") if not shutil.which(tool)]
        if missing:
            raise ValueError("Missing local compilation tools: " + ", ".join(missing))
        for name in ("main.pdf", "main.aux", "main.bbl", "main.blg", "main.log", "main.out"):
            (build / name).unlink(missing_ok=True)
        latex = [
            "pdflatex", "-no-shell-escape", "-interaction=nonstopmode",
            "-halt-on-error", "-file-line-error", f"-output-directory={build}", source.name,
        ]
        env = os.environ.copy()
        for variable in ("BIBINPUTS", "BSTINPUTS"):
            env[variable] = str(source.parent) + os.pathsep + env.get(variable, "") + os.pathsep
        commands = [(latex, source.parent)]
        for index, (command, cwd) in enumerate(commands):
            result = subprocess.run(
                command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, timeout=180, check=False,
            )
            (build / f"pass-{index + 1}.txt").write_text(result.stdout, encoding="utf-8")
            if result.returncode:
                raise ValueError(f"{command[0]} failed; see build/pass-{index + 1}.txt.")
            if index == 0:
                aux = (build / "main.aux").read_text(encoding="utf-8")
                if r"\citation{" in aux:
                    commands.append((["bibtex", "main"], build))
                commands.extend([(latex, source.parent), (latex, source.parent)])
        log = (build / "main.log").read_text(encoding="utf-8", errors="replace")
        if re.search(r"(?:Citation|Reference) .+ undefined|There were undefined (?:references|citations)", log):
            raise ValueError("Undefined citations/references remain; inspect build/main.log.")
        pdf = build / "main.pdf"
        if not pdf.is_file():
            raise ValueError("LaTeX reported success but produced no PDF.")
    except (ValueError, OSError, subprocess.TimeoutExpired) as error:
        report.write_text(json.dumps({"status": "failed", "submission_ready": False}) + "\n")
        if isinstance(error, subprocess.TimeoutExpired):
            raise ValueError("Compilation timed out; inspect build logs.") from None
        raise
    report.write_text(json.dumps({
        "status": "compiled", "submission_ready": False,
        "pdf": str(pdf), "note": "Evidence, venue, and human review remain separate.",
    }, indent=2) + "\n")
    return pdf


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("init", "compile"):
        commands.add_parser(name).add_argument("project", type=Path)
    lookup = commands.add_parser("search")
    lookup.add_argument("--query", required=True)
    lookup.add_argument("--cutoff", required=True)
    lookup.add_argument("--limit", type=int, default=10)
    lookup.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "init":
            print(json.dumps({"created": initialize(args.project)}, indent=2))
        elif args.command == "compile":
            print(compile_project(args.project))
        else:
            if args.output.exists() or args.output.is_symlink():
                raise ValueError("Search output already exists; choose a new filename.")
            results = search(args.query, args.cutoff, args.limit)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as handle:
                json.dump(results, handle, indent=2)
                handle.write("\n")
            print(f"Recorded {len(results['candidates'])} candidates in {args.output}")
    except (ValueError, OSError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
