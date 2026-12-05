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

"""Run LLM-generated matplotlib code outside the main process.

The plotting agent asks an LLM for matplotlib code and renders it. That code is
untrusted: it is shaped by the raw materials and by model output. Running it
with ``exec`` in the pipeline process would give it the process's memory
(API clients, loaded secrets), its environment variables and its working
directory, and a crash or infinite loop would take the pipeline down with it.

``run_plot_code`` instead runs the code in a separate, isolated Python process:

* ``python -E -P`` (``PYTHON*`` env vars are ignored and the working directory
  is not prepended to ``sys.path``; ``-P`` needs Python 3.11+);
* a minimal environment, so API keys and other secrets are not inherited;
* a fresh temporary working directory that is deleted afterwards;
* a wall-clock timeout (the whole process group is killed on expiry);
* on POSIX, CPU-time, address-space and file-size limits set inside the child.

This is process isolation, not a security sandbox: the child can still read
files your user can read and open network connections. For stronger isolation,
set ``PAPER_ORCHESTRA_PLOT_SANDBOX_PREFIX`` to a command that wraps the child,
for example::

    PAPER_ORCHESTRA_PLOT_SANDBOX_PREFIX="bwrap --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp --unshare-all --die-with-parent --bind {workdir} {workdir} --chdir {workdir}"

``{workdir}`` in the prefix is replaced with the temporary working directory.
"""

import base64
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
from typing import Optional

DEFAULT_TIMEOUT_S = int(os.environ.get("PAPER_ORCHESTRA_PLOT_TIMEOUT", "120"))
DEFAULT_MEMORY_MB = int(os.environ.get("PAPER_ORCHESTRA_PLOT_MEMORY_MB", "4096"))
SANDBOX_PREFIX_ENV = "PAPER_ORCHESTRA_PLOT_SANDBOX_PREFIX"
_PYTHON_FLAGS = ("-E", "-P") if sys.version_info >= (3, 11) else ("-E",)

# Environment variables passed through to the child. Everything else (API keys,
# cloud credentials, SMTP passwords, ...) is dropped.
_ENV_PASSTHROUGH = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "SYSTEMROOT")

_RUNNER_SOURCE = r'''
import sys

def _apply_limits(cpu_s, mem_mb, fsize_mb):
    try:
        import resource
    except ImportError:  # Windows
        return
    for limit, value in (
        (resource.RLIMIT_CPU, cpu_s),
        (resource.RLIMIT_AS, mem_mb * 1024 * 1024),
        (resource.RLIMIT_FSIZE, fsize_mb * 1024 * 1024),
    ):
        try:
            soft, hard = resource.getrlimit(limit)
            if hard != resource.RLIM_INFINITY:
                value = min(value, hard)
            resource.setrlimit(limit, (value, hard))
        except (ValueError, OSError):
            pass

def main():
    code_path, out_path = sys.argv[1], sys.argv[2]
    cpu_s, mem_mb = int(sys.argv[3]), int(sys.argv[4])
    _apply_limits(cpu_s, mem_mb, fsize_mb=256)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(code_path, "r", encoding="utf-8") as f:
        source = f.read()
    exec(compile(source, "plot_code.py", "exec"), {"__name__": "__main__"})

    if not plt.get_fignums():
        sys.stderr.write("plot code produced no matplotlib figure\n")
        sys.exit(3)
    plt.savefig(out_path, format="jpeg", bbox_inches="tight", dpi=300)

main()
'''


def extract_python_code(code_text: str) -> str:
    """Return the body of the first ```python fenced block, or the whole text."""
    match = re.search(r"```python(.*?)```", code_text, re.DOTALL)
    return match.group(1).strip() if match else code_text.strip()


def _child_env(workdir: str) -> dict:
    env = {k: os.environ[k] for k in _ENV_PASSTHROUGH if k in os.environ}
    env.update(
        {
            "HOME": workdir,
            "TMPDIR": workdir,
            "MPLCONFIGDIR": workdir,
            "MPLBACKEND": "Agg",
        }
    )
    return env


def _kill_process_group(proc: subprocess.Popen) -> None:
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except (ProcessLookupError, PermissionError, OSError):
        pass


def run_plot_code(
    code_text: str,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    memory_mb: int = DEFAULT_MEMORY_MB,
) -> Optional[str]:
    """Render LLM-generated matplotlib code in an isolated subprocess.

    Returns the figure as a base64-encoded JPEG, or None if the code failed,
    timed out, or produced no figure.
    """
    code = extract_python_code(code_text)
    workdir = tempfile.mkdtemp(prefix="po_plot_")
    try:
        code_path = os.path.join(workdir, "plot_code.py")
        runner_path = os.path.join(workdir, "_runner.py")
        out_path = os.path.join(workdir, "figure.jpg")
        with open(code_path, "w", encoding="utf-8") as f:
            f.write(code)
        with open(runner_path, "w", encoding="utf-8") as f:
            f.write(_RUNNER_SOURCE)

        cmd = [
            sys.executable,
            *_PYTHON_FLAGS,
            runner_path,
            code_path,
            out_path,
            str(timeout_s),
            str(memory_mb),
        ]
        prefix = os.environ.get(SANDBOX_PREFIX_ENV, "").strip()
        if prefix:
            cmd = shlex.split(prefix.replace("{workdir}", workdir)) + cmd

        proc = subprocess.Popen(
            cmd,
            cwd=workdir,
            env=_child_env(workdir),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=(os.name == "posix"),
        )
        try:
            _, stderr = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            _kill_process_group(proc)
            proc.communicate()
            print(f"Error executing plot code: timed out after {timeout_s}s")
            return None

        if proc.returncode != 0:
            tail = (stderr or "").strip().splitlines()[-5:]
            print(
                f"Error executing plot code (exit {proc.returncode}): "
                + (" | ".join(tail) if tail else "no output")
            )
            return None
        if not os.path.exists(out_path):
            print("Error executing plot code: no image was produced")
            return None

        with open(out_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    except Exception as e:
        print(f"Error executing plot code: {e}")
        return None
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
