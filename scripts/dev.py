"""Start the native control plane and worker. Run from the repository root."""

import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "python/omni-worker"
EXE = ".exe" if os.name == "nt" else ""


@contextmanager
def services(env):
    binary = Path(env.get("OMNI_BIN", ROOT / "target/debug" / ("omni-server" + EXE)))
    python = WORKER / ".venv" / ("Scripts/python.exe" if EXE else "bin/python")
    children = []
    try:
        children.append(subprocess.Popen([binary.resolve()], cwd=ROOT, env=env))
        children.append(
            subprocess.Popen(
                [python, "-c", "from omni_worker.app import main; main()"],
                cwd=WORKER,
                env=env,
            )
        )
        yield children
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=8)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


if __name__ == "__main__":
    os.chdir(ROOT)
    npm = "npm.cmd" if EXE else "npm"
    for command in (
        ["uv", "sync", "--directory", str(WORKER), "--locked", "--python", "3.12"],
        [npm, "--prefix", "web", "ci"],
        [npm, "--prefix", "web", "run", "build"],
        ["cargo", "build", "--locked", "--workspace"],
    ):
        subprocess.run(command, check=True)
    try:
        with services(os.environ.copy()) as processes:
            while all(p.poll() is None for p in processes):
                time.sleep(1)
            sys.exit("A service exited")
    except KeyboardInterrupt:
        pass
