"""One-command launcher for the AICUXORA live 3D backend and frontend demo."""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.sumo_setup import ensure_sumo_tools_on_path, get_binary, import_traci  # noqa: E402


def _npm_executable() -> str:
    if os.name == "nt":
        found = shutil.which("npm.cmd") or shutil.which("npm")
    else:
        found = shutil.which("npm")
    if not found:
        raise RuntimeError("npm not found on PATH. Install Node.js 20+.")
    return found


def _node_major_version() -> int:
    node = shutil.which("node")
    if not node:
        raise RuntimeError("node not found on PATH. Install Node.js 20+.")
    res = subprocess.run([node, "-v"], capture_output=True, text=True, check=True)
    raw = res.stdout.strip().lstrip("v")
    return int(raw.split(".", 1)[0])


def check_dependencies(install_frontend_if_missing: bool = False) -> None:
    if sys.version_info < (3, 10) or sys.version_info >= (3, 13):
        raise RuntimeError(
            f"Python 3.10–3.12 required; running {sys.version_info.major}.{sys.version_info.minor}."
        )

    ensure_sumo_tools_on_path()
    get_binary("sumo")
    _, backend = import_traci()

    for mod in ("fastapi", "uvicorn", "websockets", "torch", "numpy", "matplotlib", "httpx"):
        __import__(mod)

    node_major = _node_major_version()
    if node_major < 20:
        raise RuntimeError(f"Node 20+ required; found v{node_major}.")
    npm_bin = _npm_executable()

    for req_path in (
        ROOT / "sumo_net" / "grid_2x3.net.xml",
        ROOT / "sumo_net" / "tls_phases.json",
        ROOT / "checkpoints" / "mappo_best.pt",
        ROOT / "results" / "replay" / "comparison.json.gz",
    ):
        if not req_path.exists():
            raise FileNotFoundError(f"Required demo artifact missing: {req_path}")

    frontend_dir = ROOT / "frontend"
    if not (frontend_dir / "node_modules").exists():
        if install_frontend_if_missing:
            print("Installing frontend npm dependencies...")
            subprocess.run([npm_bin, "install"], cwd=frontend_dir, check=True)
        else:
            raise FileNotFoundError(
                f"frontend/node_modules missing. Run 'cd frontend && npm install'."
            )

    print(
        f"[CHECK OK] Python {sys.version_info.major}.{sys.version_info.minor}, "
        f"Node v{node_major}, TraCI={backend}, network/checkpoint/replay/frontend ready."
    )


def _wait_http_ok(url: str, proc: subprocess.Popen, timeout_sec: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Process exited prematurely (code={proc.returncode}) for {url}.")
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.3)
    raise TimeoutError(f"Timed out waiting for {url}.")


def _stop_process(proc: subprocess.Popen | None, name: str) -> None:
    if proc is None:
        return
    if os.name == "nt":
        # Stop the full Windows process tree (e.g., cmd.exe -> npm -> vite or uvicorn -> sumo).
        if proc.poll() is None:
            try:
                proc.send_signal(signal.CTRL_BREAK_EVENT)
                proc.wait(timeout=4)
            except Exception:
                pass
        subprocess.run(
            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
            capture_output=True,
            check=False,
        )
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
    elif proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGINT)
            proc.wait(timeout=6)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=4)
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    proc.kill()
    print(f"Stopped {name} (pid={proc.pid}).")


def _install_stop_handlers(stop_flag: list[bool]) -> dict[int, object]:
    previous: dict[int, object] = {}

    def _on_signal(_signum: int, _frame: object) -> None:
        stop_flag[0] = True

    for sig_name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                previous[sig] = signal.getsignal(sig)
                signal.signal(sig, _on_signal)
            except (ValueError, OSError):
                pass
    return previous


def _restore_stop_handlers(previous: dict[int, object]) -> None:
    for sig, handler in previous.items():
        try:
            signal.signal(sig, handler)
        except (ValueError, OSError):
            pass


def launch_demo(
    backend_port: int = 8000,
    frontend_port: int = 5173,
    open_browser: bool = True,
    use_v2: bool = False,
) -> None:
    check_dependencies(install_frontend_if_missing=True)
    npm_bin = _npm_executable()
    frontend_dir = ROOT / "frontend"

    be_env = os.environ.copy()
    be_env["AICUXORA_FRONTEND_URL"] = f"http://127.0.0.1:{frontend_port}"
    if use_v2:
        be_env["AICUXORA_V2"] = "1"
    popen_kwargs: dict = {"cwd": ROOT, "env": be_env}
    fe_env = os.environ.copy()
    fe_env["VITE_BACKEND_URL"] = f"http://127.0.0.1:{backend_port}"
    fe_kwargs: dict = {"cwd": frontend_dir, "env": fe_env}
    if os.name == "nt":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        fe_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True
        fe_kwargs["start_new_session"] = True

    backend_proc: subprocess.Popen | None = None
    frontend_proc: subprocess.Popen | None = None
    stop_flag = [False]
    prev_handlers = _install_stop_handlers(stop_flag)

    try:
        print(f"Starting FastAPI backend on http://127.0.0.1:{backend_port} ...")
        backend_proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "backend.server:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(backend_port),
                "--log-level",
                "warning",
            ],
            **popen_kwargs,
        )
        _wait_http_ok(f"http://127.0.0.1:{backend_port}/health", backend_proc)

        print(f"Starting Vite frontend on http://127.0.0.1:{frontend_port} ...")
        frontend_proc = subprocess.Popen(
            [
                npm_bin,
                "run",
                "dev",
                "--",
                "--host",
                "127.0.0.1",
                "--port",
                str(frontend_port),
                "--strictPort",
            ],
            **fe_kwargs,
        )
        demo_url = f"http://127.0.0.1:{frontend_port}/"
        _wait_http_ok(demo_url, frontend_proc)

        print(f"AICUXORA demo live at {demo_url} (Ctrl+C to stop).")
        if open_browser:
            webbrowser.open(demo_url)

        while not stop_flag[0]:
            if backend_proc.poll() is not None:
                raise RuntimeError(f"Backend exited unexpectedly (code={backend_proc.returncode}).")
            if frontend_proc.poll() is not None:
                raise RuntimeError(f"Frontend exited unexpectedly (code={frontend_proc.returncode}).")
            time.sleep(0.3)
        print("\nShutting down demo...")
    except KeyboardInterrupt:
        print("\nShutting down demo...")
    finally:
        _stop_process(frontend_proc, "frontend")
        _stop_process(backend_proc, "backend")
        _restore_stop_handlers(prev_handlers)


def main() -> None:
    parser = argparse.ArgumentParser(description="AICUXORA one-command live 3D demo launcher.")
    parser.add_argument("--check", action="store_true", help="Verify all demo dependencies and exit.")
    parser.add_argument("--port", type=int, default=8000, help="Backend port (default: 8000).")
    parser.add_argument("--frontend-port", type=int, default=5173, help="Frontend port (default: 5173).")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser.")
    parser.add_argument("--v2", action="store_true", help="Launch v2 24-state + pedestrian live engine.")
    args = parser.parse_args()

    if args.check:
        check_dependencies(install_frontend_if_missing=False)
        return
    launch_demo(
        backend_port=args.port,
        frontend_port=args.frontend_port,
        open_browser=not args.no_browser,
        use_v2=bool(args.v2),
    )


if __name__ == "__main__":
    main()
