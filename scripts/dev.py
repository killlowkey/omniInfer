"""Cross-platform launcher and workflow runner for OmniInfer.

Run via `make` / `make run` / `make dev` or directly with `python scripts/dev.py [cmd]`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "python/omni-worker"
WEB = ROOT / "web"
EXE = ".exe" if os.name == "nt" else ""
NPM = "npm.cmd" if os.name == "nt" else "npm"


def _normalize_loopback_url(url: str) -> str:
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    if host in ("0.0.0.0", "::", ""):
        netloc = f"127.0.0.1:{parsed.port}" if parsed.port else "127.0.0.1"
        return urlunsplit(
            (parsed.scheme or "http", netloc, parsed.path, parsed.query, parsed.fragment)
        )
    return url


def _terminate_child(child: subprocess.Popen[bytes]) -> None:
    if child.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(child.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        try:
            child.wait(timeout=8)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
        return
    child.terminate()
    try:
        child.wait(timeout=8)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()


def _prepare_env(base: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base is None else base)
    env.setdefault("OMNI_ALLOW_PLUGIN_EDIT", "1")
    env.setdefault("OMNI_ALLOW_PRIVATE_URLS", "1")
    env.setdefault("OMNI_LOG_DIR", str(ROOT / "logs"))
    if os.name == "nt" and not env.get("RUSTUP_TOOLCHAIN"):
        try:
            out = subprocess.check_output(
                ["rustup", "toolchain", "list"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
            for line in out.splitlines():
                name = line.split()[0].strip()
                if name.startswith("stable-x86_64-pc-windows-msvc"):
                    env["RUSTUP_TOOLCHAIN"] = "stable-x86_64-pc-windows-msvc"
                    break
        except (OSError, subprocess.SubprocessError):
            pass
    return env


def _run(cmd: list[str], cwd: Path = ROOT, env: dict[str, str] | None = None) -> None:
    label = " ".join(cmd)
    print(f"→ {label}", flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def _web_needs_build() -> bool:
    dist_index = WEB / "dist/index.html"
    if not dist_index.is_file():
        return True
    dist_mtime = dist_index.stat().st_mtime
    watch_paths = [
        WEB / "index.html",
        WEB / "package.json",
        WEB / "vite.config.ts",
        WEB / "tsconfig.json",
    ]
    for folder in (WEB / "src", WEB / "public"):
        if folder.is_dir():
            watch_paths.extend(p for p in folder.rglob("*") if p.is_file())
    return any(p.is_file() and p.stat().st_mtime > dist_mtime for p in watch_paths)


def _worker_python() -> Path:
    return WORKER / ".venv" / ("Scripts/python.exe" if EXE else "bin/python")


def ensure_setup(env: dict[str, str], force: bool = False) -> None:
    if force or not _worker_python().is_file():
        _run(
            ["uv", "sync", "--directory", str(WORKER), "--locked", "--python", "3.12"],
            env=env,
        )
    if force or not (WEB / "node_modules").is_dir():
        _run([NPM, "--prefix", "web", "ci"], env=env)


def ensure_build(
    env: dict[str, str], force_web: bool = False, release: bool = False
) -> None:
    if force_web or _web_needs_build():
        _run([NPM, "--prefix", "web", "run", "build"], env=env)
    cmd = ["cargo", "build", "--locked", "--workspace"]
    if release:
        cmd.append("--release")
    _run(cmd, env=env)


@contextmanager
def services(env: dict[str, str], with_vite: bool = False):
    binary = Path(env.get("OMNI_BIN", ROOT / "target/debug" / ("omni-server" + EXE)))
    python = _worker_python()
    children: list[subprocess.Popen[bytes]] = []
    try:
        children.append(subprocess.Popen([str(binary.resolve())], cwd=ROOT, env=env))
        children.append(
            subprocess.Popen(
                [str(python), "-c", "from omni_worker.app import main; main()"],
                cwd=WORKER,
                env=env,
            )
        )
        if with_vite:
            children.append(
                subprocess.Popen(
                    [
                        NPM,
                        "--prefix",
                        "web",
                        "run",
                        "dev",
                        "--",
                        "--host",
                        "127.0.0.1",
                        "--port",
                        "5173",
                    ],
                    cwd=ROOT,
                    env=env,
                )
            )
        yield children
    finally:
        for child in children:
            _terminate_child(child)


def _wait_ready(
    server_url: str,
    admin_user: str,
    admin_password: str,
    processes: list[subprocess.Popen[bytes]],
    timeout: float = 30.0,
) -> tuple[bool, bool]:
    probe_url = _normalize_loopback_url(server_url).rstrip("/")
    deadline = time.monotonic() + timeout
    server_ok = False
    worker_ok = False
    session_cookie = ""
    while time.monotonic() < deadline:
        if any(p.poll() is not None for p in processes):
            break
        if not server_ok:
            try:
                with urlopen(f"{probe_url}/health", timeout=2) as r:
                    if r.status == 200:
                        server_ok = True
            except (URLError, OSError):
                pass
        if server_ok and not session_cookie:
            try:
                login_req = Request(
                    f"{probe_url}/api/v1/auth/login",
                    data=json.dumps({"username": admin_user, "password": admin_password}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(login_req, timeout=2) as r:
                    sc = r.headers.get("Set-Cookie") or ""
                    if "omni_session=" in sc:
                        session_cookie = sc.split(";", 1)[0]
            except (URLError, OSError, ValueError):
                pass
        if server_ok and session_cookie and not worker_ok:
            try:
                req = Request(
                    f"{probe_url}/api/v1/nodes",
                    headers={"Cookie": session_cookie},
                )
                with urlopen(req, timeout=2) as r:
                    nodes = json.load(r)
                    if isinstance(nodes, list) and len(nodes) > 0:
                        worker_ok = True
                        break
            except (URLError, OSError, ValueError):
                pass
        time.sleep(0.35)
    return server_ok, worker_ok


def _print_banner(
    server_url: str,
    worker_url: str,
    admin_user: str,
    admin_password: str,
    log_dir: str,
    with_vite: bool,
    worker_ok: bool,
) -> None:
    line = "─" * 58
    print(f"\n{line}", flush=True)
    print("  OmniInfer 本地环境已就绪", flush=True)
    print(f"{line}", flush=True)
    if with_vite:
        print("  前端热更新 (Vite) : http://127.0.0.1:5173", flush=True)
    print(f"  控制面控制台      : {server_url}", flush=True)
    print(
        f"  Worker 推理节点   : {worker_url} ({'已上线' if worker_ok else '等待心跳'})",
        flush=True,
    )
    print(f"  OpenAPI 文档      : {server_url}/openapi.json", flush=True)
    print(f"  管理员登录账号    : {admin_user} / {admin_password}", flush=True)
    if log_dir:
        print(f"  系统日志目录      : {log_dir}", flush=True)
    print(f"{line}", flush=True)
    print("  按 Ctrl+C 优雅停止全部服务\n", flush=True)


def cmd_help() -> None:
    print(
        """OmniInfer 常用 Make 命令：

  make / make run   一键按需准备依赖、构建并启动控制面 (:8080) 与 Worker (:8090)
  make dev          热更新开发模式（控制面 + Worker + Vite HMR :5173）
  make setup        强制同步前端 (npm ci) 与 Python Worker (uv sync) 依赖
  make build        重新构建前端生产产物与 Rust Workspace
  make check        运行 Rust / Python / TypeScript 全部规范检查与单元测试
  make smoke        运行全链路离线端到端冒烟测试
  make clean        清理前端构建产物与本地临时 SQLite 开发数据库
"""
    )


def cmd_run(with_vite: bool = False) -> None:
    env = _prepare_env()
    os.chdir(ROOT)
    ensure_setup(env, force=False)
    ensure_build(env, force_web=False)

    bind = env.get("OMNI_BIND", "127.0.0.1:8080")
    raw_server_url = env.get("OMNI_SERVER_URL") or f"http://{bind}"
    server_url = _normalize_loopback_url(raw_server_url).rstrip("/")
    env["OMNI_SERVER_URL"] = server_url

    worker_bind = env.get("OMNI_WORKER_BIND")
    if worker_bind and ":" in worker_bind:
        default_worker_url = _normalize_loopback_url(f"http://{worker_bind}").rstrip("/")
    else:
        default_worker_url = _normalize_loopback_url(
            f"http://{env.get('OMNI_WORKER_HOST', '127.0.0.1')}:{env.get('OMNI_WORKER_PORT', '8090')}"
        ).rstrip("/")
    worker_url = env.get("OMNI_WORKER_URL", default_worker_url).rstrip("/")
    env.setdefault("OMNI_WORKER_URL", worker_url)
    admin_user = env.get("OMNI_ADMIN_USER", "admin")
    admin_password = env.get("OMNI_ADMIN_PASSWORD", "admin123")

    try:
        with services(env, with_vite=with_vite) as processes:
            server_ok, worker_ok = _wait_ready(server_url, admin_user, admin_password, processes)
            if server_ok:
                _print_banner(
                    server_url,
                    worker_url,
                    admin_user,
                    admin_password,
                    env.get("OMNI_LOG_DIR", ""),
                    with_vite,
                    worker_ok,
                )
            while all(p.poll() is None for p in processes):
                time.sleep(0.8)
            sys.exit("服务进程意外退出，请检查上方日志")
    except KeyboardInterrupt:
        print("\n正在停止 OmniInfer 服务...", flush=True)


def cmd_check() -> None:
    env = _prepare_env()
    os.chdir(ROOT)
    ensure_setup(env, force=False)
    _run(["cargo", "fmt", "--all", "--", "--check"], env=env)
    _run(
        [
            "cargo",
            "clippy",
            "--locked",
            "--workspace",
            "--all-targets",
            "--",
            "-D",
            "warnings",
        ],
        env=env,
    )
    _run(["cargo", "test", "--locked", "--workspace"], env=env)
    _run(["uv", "run", "--directory", str(WORKER), "ruff", "check", "."], env=env)
    _run(
        ["uv", "run", "--directory", str(WORKER), "ruff", "format", "--check", "."],
        env=env,
    )
    _run(["uv", "run", "--directory", str(WORKER), "mypy", "src"], env=env)
    _run(["uv", "run", "--directory", str(WORKER), "pytest", "-v"], env=env)
    _run([NPM, "--prefix", "web", "run", "typecheck"], env=env)
    _run([NPM, "--prefix", "web", "run", "build"], env=env)
    print("\n✓ 全部全栈检查与测试已通过", flush=True)


def cmd_smoke() -> None:
    env = _prepare_env()
    os.chdir(ROOT)
    ensure_setup(env, force=False)
    ensure_build(env, force_web=False)
    _run([sys.executable, str(ROOT / "scripts/smoke.py")], env=env)


def cmd_clean() -> None:
    targets = [
        WEB / "dist",
        ROOT / "omni.sqlite",
        ROOT / "omni.sqlite-wal",
        ROOT / "omni.sqlite-shm",
    ]
    for path in targets:
        if path.is_dir():
            shutil.rmtree(path)
            print(f"已删除目录: {path.relative_to(ROOT)}")
        elif path.is_file():
            path.unlink()
            print(f"已删除文件: {path.relative_to(ROOT)}")
    print("清理完成。")


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else "run"
    if action == "help":
        cmd_help()
    elif action == "setup":
        ensure_setup(_prepare_env(), force=True)
    elif action == "build":
        env = _prepare_env()
        ensure_setup(env, force=False)
        ensure_build(env, force_web=True)
    elif action == "dev":
        cmd_run(with_vite=True)
    elif action == "run":
        cmd_run(with_vite=False)
    elif action == "check":
        cmd_check()
    elif action == "smoke":
        cmd_smoke()
    elif action == "clean":
        cmd_clean()
    else:
        sys.exit(f"未知命令: {action}（运行 `make help` 查看可用命令）")
