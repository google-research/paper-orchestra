# SPDX-License-Identifier: Apache-2.0
"""PaperOrchestra Studio, a loopback-only UI for the existing research pipeline."""

from pathlib import Path
from datetime import datetime, timezone
import os, re, sys, json, base64, secrets, subprocess, threading, uuid, zipfile, io, signal
from starlette.applications import Starlette
from starlette.responses import HTMLResponse, JSONResponse, FileResponse, Response
from starlette.routing import Route
from starlette.staticfiles import StaticFiles
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "studio_runs"
STATIC = ROOT / "studio"
MODEL = "gemini-3.1-pro-preview"
MODELS = (MODEL, "gemini-3-flash-preview")
TOKEN = secrets.token_urlsafe(32)
LOCK = threading.RLock()
PROCESSES = {}
STEPS = ["Planning", "Literature review", "Writing", "Refinement and compilation"]
MAX_BODY = 40 * 1024 * 1024


def stamp():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(p, v):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(v, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)


def run_path(id):
    if not re.fullmatch(r"[0-9a-f]{32}", id):
        raise ValueError("Run not found.")
    p = RUNS / id
    if not (p / "meta.json").is_file():
        raise ValueError("Run not found.")
    return p


def read_meta(p):
    with LOCK:
        return json.loads((p / "meta.json").read_text(encoding="utf-8"))


def log_text(p):
    f = p / "execution.log"
    if not f.exists():
        return ""
    with f.open("rb") as stream:
        stream.seek(max(0, f.stat().st_size - 1024 * 1024))
        return stream.read().decode("utf-8", errors="replace")


def summarize(p, full=False):
    m = read_meta(p)
    text = log_text(p)
    # Observed metrics, never interpolate progress.
    usage = []
    f = p / "execution.log"
    if f.exists():
        with f.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                match = re.search(r"Studio usage: input=(\d+) output=(\d+)", line)
                if match:
                    usage.append(match.groups())
    inp = sum(int(x[0]) for x in usage)
    out = sum(int(x[1]) for x in usage)
    stages = [
        (p / "outline.json").is_file(),
        (p / "literature_agent_output" / "citation_map.json").is_file(),
        (p / "latex_writeup" / "raw_draft_paper.tex").is_file(),
        (p / "final_paper.pdf").is_file(),
    ]
    if m["status"] == "running" and m["id"] not in PROCESSES:
        m["status"] = "interrupted"
    active = next((i for i, s in enumerate(stages) if not s), 3)
    pdf = (
        "final"
        if stages[3]
        else "draft"
        if (p / "content_refinement_workdir" / "initial_draft.pdf").is_file()
        else None
    )
    refs = None
    try:
        refs = len(
            json.loads(
                (p / "literature_agent_output" / "citation_map.json").read_text(
                    encoding="utf-8"
                )
            )
        )
    except (OSError, ValueError):
        pass
    m.update(
        {
            "stages": stages,
            "active_step": active,
            "input_tokens": inp,
            "output_tokens": out,
            "calls": len(usage),
            "references": refs,
            "pdf": pdf,
            "has_tex": (
                p / "content_refinement_workdir" / "final_refined_paper.tex"
            ).is_file(),
        }
    )
    if full:
        m["logs"] = text[-50000:]
    return m


def error(msg, code=400):
    return JSONResponse({"error": str(msg)}, status_code=code)


def check(request):
    return request.headers.get("x-studio-token") == TOKEN and request.headers.get(
        "origin", "http://127.0.0.1:8511"
    ) in ("http://127.0.0.1:8511", "http://localhost:8511")


async def home(request):
    return HTMLResponse(
        (STATIC / "index.html")
        .read_text(encoding="utf-8")
        .replace("__STUDIO_TOKEN__", TOKEN),
        headers={
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; frame-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
        },
    )


async def health(request):
    return JSONResponse({"status": "ok", "model": MODEL})


async def list_runs(request):
    if not check(request):
        return error("Local access required.", 403)
    rows = []
    for p in RUNS.iterdir() if RUNS.exists() else []:
        if (p / "meta.json").is_file():
            try:
                rows.append(summarize(p))
            except (OSError, ValueError, KeyError):
                pass
    return JSONResponse(sorted(rows, key=lambda x: x["created"], reverse=True))


def watch(p, proc, log):
    rc = proc.wait()
    log.close()
    with LOCK:
        m = read_meta(p)
        if m["status"] != "cancelled":
            m["status"] = (
                "finished"
                if rc == 0 and (p / "final_paper.pdf").is_file()
                else "failed"
            )
        m["ended"] = stamp()
        m["returncode"] = rc
        atomic_json(p / "meta.json", m)
        PROCESSES.pop(m["id"], None)


def validate(data):
    if not isinstance(data, dict):
        raise ValueError("Invalid input.")
    title = str(data.get("title", "")).strip()[:160] or "Untitled manuscript"
    idea = str(data.get("idea", "")).strip()
    exp = str(data.get("experimental", "")).strip()
    if len(idea) < 20 or len(exp) < 20:
        raise ValueError(
            "Provide the research idea and results (at least 20 characters each)."
        )
    if max(len(idea), len(exp)) > 250000:
        raise ValueError("Maximum 250,000 characters per field.")
    if data.get("consent") is not True:
        raise ValueError("Confirm model and search API usage.")
    template = data.get("template")
    if template not in ("cvpr2025", "iclr2025"):
        raise ValueError("Invalid template.")
    model = data.get("model", MODEL)
    if model not in MODELS:
        raise ValueError("Unsupported writer model.")
    plotting = data.get("plotting") is True
    figures = []
    names = set()
    total = 0
    for fig in data.get("figures", []):
        if len(figures) >= 10:
            raise ValueError("Maximum of 10 figures.")
        name = str(fig.get("name", ""))
        caption = str(fig.get("caption", "")).strip()
        if (
            Path(name).stem.upper()
            in {
                "CON",
                "PRN",
                "AUX",
                "NUL",
                *[f"COM{i}" for i in range(1, 10)],
                *[f"LPT{i}" for i in range(1, 10)],
            }
            or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,120}", name)
            or Path(name).suffix.lower() not in (".png", ".jpg", ".jpeg", ".pdf")
            or ".." in name
            or name.lower() in names
        ):
            raise ValueError("Invalid or duplicate figure filename: " + name)
        if not caption or len(caption) > 2000:
            raise ValueError("Provide a caption for each figure.")
        raw = base64.b64decode(fig.get("data", ""), validate=True)
        total += len(raw)
        if not raw or len(raw) > 10 * 1024 * 1024 or total > 25 * 1024 * 1024:
            raise ValueError("At most 10 MB per figure, 25 MB total.")
        ext = Path(name).suffix.lower()
        if (
            ext == ".pdf"
            and not raw.startswith(b"%PDF-")
            or ext == ".png"
            and not raw.startswith(b"\x89PNG\r\n\x1a\n")
            or ext in (".jpg", ".jpeg")
            and not raw.startswith(b"\xff\xd8")
        ):
            raise ValueError("File does not match its declared format.")
        figures.append((name, caption, raw))
        names.add(name.lower())
    return title, idea, exp, template, model, plotting, figures


async def start(request):
    if not check(request):
        return error("Local access required.", 403)
    try:
        length = int(request.headers.get("content-length", "0"))
        if length <= 0 or length > MAX_BODY:
            return error("Invalid or oversized request.", 413)
        title, idea, exp, template, model, plotting, figures = validate(
            await request.json()
        )
    except (ValueError, TypeError, AttributeError):
        return error("Invalid input. Check the required fields and file limits.")
    with LOCK:
        if any(x.poll() is None for x in PROCESSES.values()):
            return error("A run is already active. Wait or cancel it first.", 409)
        id = uuid.uuid4().hex
        p = RUNS / id
        raw = p / "raw_materials"
        folder = raw / "figures"
        folder.mkdir(parents=True, exist_ok=False)
        (raw / "idea_sparse.md").write_text(idea, encoding="utf-8")
        (raw / "experimental_log.md").write_text(exp, encoding="utf-8")
        for name, caption, value in figures:
            (folder / name).write_bytes(value)
        atomic_json(
            folder / "info.json",
            [{"name": name, "caption": caption} for name, caption, _ in figures],
        )
        meta = {
            "id": id,
            "title": title,
            "created": stamp(),
            "status": "running",
            "template": template,
            "model": model,
            "plotting": plotting,
            "figures": len(figures),
        }
        atomic_json(p / "meta.json", meta)
        cmd = [
            sys.executable,
            "-u",
            str(ROOT / "paper_writing_cli.py"),
            "--raw_materials_dir",
            str(raw),
            "--output_dir",
            str(p),
            "--latex_template_dir",
            str(ROOT / "templates" / template),
            "--writer_model_name",
            model,
            "--reflection_model_name",
            model,
            "--use_plotting",
            "true" if plotting else "false",
            "--plotting_model_name",
            model,
        ]
        env = {
            **os.environ,
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
            "PAPER_ORCHESTRA_STUDIO_USAGE": "1",
        }
        log = (p / "execution.log").open("wb")
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=ROOT,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                start_new_session=os.name != "nt",
            )
        except OSError:
            log.close()
            meta["status"] = "failed"
            atomic_json(p / "meta.json", meta)
            return error("The pipeline could not start.")
        PROCESSES[id] = proc
        threading.Thread(target=watch, args=(p, proc, log), daemon=True).start()
    return JSONResponse(summarize(p), status_code=201)


async def detail(request):
    if not check(request):
        return error("Local access required.", 403)
    try:
        return JSONResponse(summarize(run_path(request.path_params["id"]), True))
    except ValueError:
        return error("Run not found.", 404)


async def cancel(request):
    if not check(request):
        return error("Local access required.", 403)
    try:
        p = run_path(request.path_params["id"])
    except ValueError:
        return error("Run not found.", 404)
    with LOCK:
        id = p.name
        proc = PROCESSES.get(id)
        if not proc or proc.poll() is not None:
            return error("No active run.", 409)
        if os.name == "nt":
            result = subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                timeout=15,
            )
            if result.returncode and proc.poll() is None:
                return error("Unable to cancel the active process.", 500)
        else:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        m = read_meta(p)
        m["status"] = "cancelled"
        atomic_json(p / "meta.json", m)
    return JSONResponse(summarize(p))


async def artifact(request):
    # Downloads & inline PDF require the unguessable per-session token in the query,
    # so direct browser navigation works without custom fetch headers.
    if request.query_params.get("token") != TOKEN:
        return error("Local access required.", 403)
    try:
        p = run_path(request.path_params["id"])
    except ValueError:
        return error("Run not found.", 404)
    kind = request.path_params["kind"]
    if kind in ("final", "draft", "tex"):
        f = {
            "final": p / "final_paper.pdf",
            "draft": p / "content_refinement_workdir" / "initial_draft.pdf",
            "tex": p / "content_refinement_workdir" / "final_refined_paper.tex",
        }[kind]
        if not f.is_file():
            return error("Artifact not available yet.", 404)
        return FileResponse(
            f,
            media_type="application/pdf" if kind != "tex" else "text/plain",
            filename="manuscript.pdf" if kind != "tex" else "main.tex",
            content_disposition_type="inline" if kind != "tex" else "attachment",
            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
        )
    if kind == "zip":
        f = p / "content_refinement_workdir" / "final_refined_paper.tex"
        if not f.is_file() or not (p / "final_paper.pdf").is_file():
            return error("Final manuscript not available yet.", 404)
        b = io.BytesIO()
        with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(f, "main.tex")
            tree = p / "latex_writeup"
            for x in tree.rglob("*"):
                if (
                    x.is_file()
                    and not x.is_symlink()
                    and x.suffix.lower()
                    in (
                        ".sty",
                        ".bst",
                        ".bib",
                        ".tex",
                        ".cls",
                        ".png",
                        ".jpg",
                        ".jpeg",
                        ".pdf",
                    )
                    and x.name not in ("template.tex", "raw_draft_paper.tex")
                    and x.resolve().is_relative_to(tree.resolve())
                ):
                    z.write(x, str(x.relative_to(tree)))
        return Response(
            b.getvalue(),
            media_type="application/zip",
            headers={
                "Content-Disposition": 'attachment; filename="manuscript-latex.zip"',
                "Cache-Control": "no-store",
            },
        )
    return error("File not found.", 404)


app = Starlette(
    routes=[
        Route("/", home),
        Route("/health", health),
        Route("/api/runs", list_runs),
        Route("/api/runs", start, methods=["POST"]),
        Route("/api/runs/{id}", detail),
        Route("/api/runs/{id}/cancel", cancel, methods=["POST"]),
        Route("/api/runs/{id}/artifact/{kind}", artifact),
    ],
    middleware=[
        Middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    ],
)
app.mount("/assets", StaticFiles(directory=STATIC), name="assets")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8511, log_level="warning", access_log=False)
