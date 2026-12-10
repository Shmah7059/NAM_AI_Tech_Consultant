"""Cross-platform local orchestration runner backing Makefile targets and direct PowerShell usage."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import IO

REPO_ROOT = Path(__file__).resolve().parents[1]
TASK1_DIR = REPO_ROOT / "task1-knowledge-brain"
TASK2_DIR = REPO_ROOT / "task2-inbox-agent"
TASK3_DIR = REPO_ROOT / "task3-scope-of-work"
DATA_DIR = REPO_ROOT / "data"
LOGS_DIR = DATA_DIR / "logs"
PIDS_FILE = DATA_DIR / "local_pids.json"


def _ensure_line_buffered_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)


def _venv_bin(task_dir: Path, exe: str) -> str:
    if os.name == "nt":
        candidate = task_dir / ".venv" / "Scripts" / f"{exe}.exe"
    else:
        candidate = task_dir / ".venv" / "bin" / exe
    if not candidate.exists():
        raise FileNotFoundError(
            f"Missing {candidate}. Create the virtualenv and run pip install -e '.[dev]' first."
        )
    return str(candidate)


def _npm_exe() -> str:
    found = shutil.which("npm.cmd" if os.name == "nt" else "npm") or shutil.which("npm")
    if not found:
        raise FileNotFoundError("npm executable not found in PATH.")
    return found


def _load_env_defaults() -> dict[str, str]:
    env = dict(os.environ)
    env_file = REPO_ROOT / ".env"
    if env_file.exists():
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            env.setdefault(key.strip(), val.strip())

    env.setdefault("MODEL_FAST", "claude-haiku-5-5")
    env.setdefault("MODEL_BALANCED", "claude-sonnet-5-5")
    env.setdefault("MODEL_STRONG", "claude-opus-5-5")
    env.setdefault("TASK1_BASE_URL", "http://127.0.0.1:8001")
    env.setdefault("TASK1_API_KEY", "dev-task1-api-key")
    env.setdefault("USD_INR", "85.0")
    env.setdefault("MAX_SPEND_INR", "500.0")
    env.setdefault("CRAWL_CONTACT_EMAIL", "you@example.com")
    env.setdefault("DATA_DIR", str(DATA_DIR))
    env.setdefault("PRICING_PATH", str(REPO_ROOT / "pricing.json"))
    env.setdefault("PROMPTS_DIR", str(REPO_ROOT / "prompts"))
    env.setdefault("SCHEMAS_DIR", str(REPO_ROOT / "contracts" / "schemas"))
    env.setdefault("OPENAPI_PATH", str(REPO_ROOT / "contracts" / "task1.openapi.yaml"))
    return env


def _run_step(label: str, cmd: list[str], cwd: Path, env: dict[str, str]) -> int:
    print(f"\n=== {label} ===")
    print("CMD:", " ".join(cmd), f"(cwd={cwd})")
    proc = subprocess.run(cmd, cwd=str(cwd), env=env, check=False)
    print(f"EXIT: {proc.returncode}")
    return proc.returncode


def cmd_lint(env: dict[str, str]) -> int:
    steps = [
        ("Task 1 Ruff", [_venv_bin(TASK1_DIR, "ruff"), "check", "."], TASK1_DIR),
        ("Task 1 Mypy Strict", [_venv_bin(TASK1_DIR, "mypy"), "app", "mock", "tests"], TASK1_DIR),
        ("Task 2 TypeScript Check", [_npm_exe(), "run", "typecheck"], TASK2_DIR),
        ("Task 2 ESLint", [_npm_exe(), "run", "lint"], TASK2_DIR),
        ("Task 3 Ruff", [_venv_bin(TASK3_DIR, "ruff"), "check", "."], TASK3_DIR),
        ("Task 3 Mypy Strict", [_venv_bin(TASK3_DIR, "mypy"), "app", "tests"], TASK3_DIR),
    ]
    for label, cmd, cwd in steps:
        rc = _run_step(label, cmd, cwd, env)
        if rc != 0:
            return rc
    return 0


def cmd_test(env: dict[str, str]) -> int:
    steps = [
        ("Task 1 Pytest", [_venv_bin(TASK1_DIR, "pytest"), "-v"], TASK1_DIR),
        ("Task 2 Vitest", [_npm_exe(), "test"], TASK2_DIR),
        ("Task 3 Pytest", [_venv_bin(TASK3_DIR, "pytest"), "-v"], TASK3_DIR),
    ]
    for label, cmd, cwd in steps:
        rc = _run_step(label, cmd, cwd, env)
        if rc != 0:
            return rc
    return 0


def cmd_eval(env: dict[str, str]) -> int:
    """Run fixture-backed EvalResult schema smoke checks across all three tasks (0 live LLM calls)."""
    out_dir = DATA_DIR / "eval_smoke_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    schema_path = REPO_ROOT / "contracts" / "schemas" / "eval_result.schema.json"

    py1_script = "\n".join(
        [
            "import asyncio",
            "from pathlib import Path",
            "from app.plumbing.eval_runner import EvalCase, EvalResult, run_eval_suite",
            "async def ev(c: EvalCase) -> EvalResult:",
            "    return EvalResult(case_id=c.case_id, task='task1', model='claude-haiku-5-5', prompt_version='foundation_smoke@v1', passed=True, score=1.0, cost_inr=0.0, latency_ms=1.0, notes='fixture')",
            f"s = asyncio.run(run_eval_suite(cases_path=Path(r'{TASK1_DIR / 'tests' / 'fixtures' / 'eval_smoke.jsonl'}'), output_path=Path(r'{out_dir / 'task1_smoke.jsonl'}'), schema_path=Path(r'{schema_path}'), evaluator=ev))",
            "print('Task 1 Eval:', s.model_dump())",
        ]
    )
    py3_script = "\n".join(
        [
            "import asyncio",
            "from pathlib import Path",
            "from app.plumbing.eval_runner import EvalCase, EvalResult, run_eval_suite",
            "async def ev(c: EvalCase) -> EvalResult:",
            "    return EvalResult(case_id=c.case_id, task='task3', model='claude-opus-5-5', prompt_version='foundation_smoke@v1', passed=True, score=1.0, cost_inr=0.0, latency_ms=1.0, notes='fixture')",
            f"s = asyncio.run(run_eval_suite(cases_path=Path(r'{TASK3_DIR / 'tests' / 'fixtures' / 'eval_smoke.jsonl'}'), output_path=Path(r'{out_dir / 'task3_smoke.jsonl'}'), schema_path=Path(r'{schema_path}'), evaluator=ev))",
            "print('Task 3 Eval:', s.model_dump())",
        ]
    )
    ts_script = (
        "import { runEvalSuite } from './dist/src/plumbing/evalRunner.js';"
        f"const s = await runEvalSuite({{ casesPath: {json.dumps(str(TASK2_DIR / 'tests' / 'fixtures' / 'eval_smoke.jsonl'))}, "
        f"outputPath: {json.dumps(str(out_dir / 'task2_smoke.jsonl'))}, "
        f"schemaPath: {json.dumps(str(schema_path))}, "
        "evaluator: async (c) => ({ case_id: c.case_id, task: 'task2', model: 'claude-haiku-5-5', "
        "prompt_version: 'foundation_smoke@v1', passed: true, score: 1.0, cost_inr: 0.0, latency_ms: 1.0, notes: 'fixture' }) });"
        "console.log('Task 2 Eval:', s);"
    )

    steps = [
        ("Task 1 Eval Smoke", [_venv_bin(TASK1_DIR, "python"), "-c", py1_script], TASK1_DIR),
        ("Task 2 Build", [_npm_exe(), "run", "build"], TASK2_DIR),
        ("Task 2 Eval Smoke", ["node", "--no-warnings", "--input-type=module", "-e", ts_script], TASK2_DIR),
        ("Task 3 Eval Smoke", [_venv_bin(TASK3_DIR, "python"), "-c", py3_script], TASK3_DIR),
    ]
    for label, cmd, cwd in steps:
        rc = _run_step(label, cmd, cwd, env)
        if rc != 0:
            return rc
    return 0


def cmd_seed(env: dict[str, str]) -> int:
    """Initialize local runtime data directories and SQLite telemetry schemas."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    py_init = (
        "import asyncio; from pathlib import Path; "
        "from app.plumbing.llm_logger import LLMCallLogger; "
        f"asyncio.run(LLMCallLogger(Path(r'{DATA_DIR / 'llm_calls.sqlite'}')).init_schema()); "
        "print('Initialized llm_calls.sqlite')"
    )
    rc = _run_step(
        "Initialize Foundation Data Store",
        [_venv_bin(TASK1_DIR, "python"), "-c", py_init],
        TASK1_DIR,
        env,
    )
    if rc == 0:
        print("Foundation seed complete (full KB/email/transcript fixture seeding runs in Prompt 10).")
    return rc


def _wait_for_http(url: str, timeout_s: float = 20.0) -> tuple[int, str]:
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                return int(resp.status), resp.read().decode("utf-8")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = str(exc)
            time.sleep(0.25)
    raise TimeoutError(f"Timed out waiting for {url}: {last_err}")


def _terminate_procs(
    procs: list[tuple[str, subprocess.Popen[bytes], Path]],
    log_handles: list[IO[bytes]],
) -> None:
    # Terminate directly without blocking on external OS helpers; close child log FDs afterwards.
    for name, proc, _ in procs:
        if proc.poll() is None:
            proc.terminate()
    for name, proc, _ in procs:
        if proc.poll() is None:
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3.0)
        print(f"Stopped {name} (pid={proc.pid}, returncode={proc.returncode})")
    for handle in log_handles:
        handle.close()


def _service_specs(env: dict[str, str]) -> list[tuple[str, list[str], Path, list[str]]]:
    node_exe = shutil.which("node") or "node"
    dist_entry = TASK2_DIR / "dist" / "src" / "index.js"
    if not dist_entry.exists():
        rc = _run_step("Task 2 Build", [_npm_exe(), "run", "build"], TASK2_DIR, env)
        if rc != 0:
            raise RuntimeError("Failed to build task2-inbox-agent before startup")
    return [
        (
            "task1",
            [
                _venv_bin(TASK1_DIR, "uvicorn"),
                "app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                "8001",
            ],
            TASK1_DIR,
            ["http://127.0.0.1:8001/health", "http://127.0.0.1:8001/v1/health"],
        ),
        (
            "task2",
            [node_exe, "--no-warnings", str(dist_entry)],
            TASK2_DIR,
            ["http://127.0.0.1:8002/health"],
        ),
        (
            "task3",
            [
                _venv_bin(TASK3_DIR, "uvicorn"),
                "app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                "8003",
            ],
            TASK3_DIR,
            ["http://127.0.0.1:8003/health"],
        ),
    ]


def cmd_up_local(env: dict[str, str], *, verify_health: bool, detach: bool) -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    # Build Task 2 upfront when running locally so node executes a single direct process.
    rc = _run_step("Task 2 Build", [_npm_exe(), "run", "build"], TASK2_DIR, env)
    if rc != 0:
        return rc

    specs = _service_specs(env)
    procs: list[tuple[str, subprocess.Popen[bytes], Path]] = []
    log_handles: list[IO[bytes]] = []
    pid_map: dict[str, int] = {}

    try:
        for name, cmd, cwd, _ in specs:
            log_path = LOGS_DIR / f"{name}.log"
            log_handle = log_path.open("wb")
            log_handles.append(log_handle)
            proc = subprocess.Popen(
                cmd,
                cwd=str(cwd),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
            )
            procs.append((name, proc, log_path))
            pid_map[name] = proc.pid
            print(f"Started {name} (pid={proc.pid}, log={log_path})")

        PIDS_FILE.write_text(json.dumps(pid_map, indent=2), encoding="utf-8")

        for name, _, _, urls in specs:
            for url in urls:
                status, body = _wait_for_http(url, timeout_s=25.0)
                print(f"HEALTH OK [{name}] {url} -> HTTP {status}: {body}")

        if verify_health:
            print("All 3 services passed /health checks; stopping local processes cleanly.")
            return 0
        if detach:
            print(f"Detached services running. PIDs saved to {PIDS_FILE}. Stop with 'down'.")
            return 0

        print("All 3 services running. Press Ctrl+C to stop.")
        while True:
            for name, proc, log_path in procs:
                if proc.poll() is not None:
                    print(f"Service {name} (pid={proc.pid}) exited with code {proc.returncode}")
                    print(log_path.read_text(encoding="utf-8", errors="replace"))
                    return proc.returncode or 1
            time.sleep(0.5)
    except Exception as exc:
        print(f"Startup failure: {exc}")
        for name, proc, log_path in procs:
            print(f"--- {name} (pid={proc.pid}, rc={proc.poll()}) ---")
            if log_path.exists():
                print(log_path.read_text(encoding="utf-8", errors="replace"))
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted; shutting down local services...")
        return 0
    finally:
        if not detach:
            _terminate_procs(procs, log_handles)
            PIDS_FILE.unlink(missing_ok=True)
        else:
            for handle in log_handles:
                handle.close()


def cmd_mock_kb(env: dict[str, str], *, verify_health: bool) -> int:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / "mock-kb.log"
    log_handle = log_path.open("wb")
    cmd = [
        _venv_bin(TASK1_DIR, "uvicorn"),
        "mock.server:app",
        "--host",
        "127.0.0.1",
        "--port",
        "8011",
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(TASK1_DIR),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
    )
    try:
        for url in ("http://127.0.0.1:8011/health", "http://127.0.0.1:8011/v1/health"):
            status, body = _wait_for_http(url, timeout_s=20.0)
            print(f"MOCK HEALTH OK {url} -> HTTP {status}: {body}")
        if verify_health:
            return 0
        print("Mock KB server running on http://127.0.0.1:8011. Press Ctrl+C to stop.")
        return proc.wait()
    except Exception as exc:
        print(f"Mock KB startup failure: {exc}")
        if log_path.exists():
            print(log_path.read_text(encoding="utf-8", errors="replace"))
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        if verify_health or proc.poll() is None:
            _terminate_procs([("mock-kb", proc, log_path)], [log_handle])
        else:
            log_handle.close()


def cmd_down() -> int:
    if not PIDS_FILE.exists():
        print("No local PIDs file found.")
        return 0
    pid_map = json.loads(PIDS_FILE.read_text(encoding="utf-8"))
    for name, pid in pid_map.items():
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/PID", str(pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=3.0,
                    check=False,
                )
            else:
                os.kill(int(pid), signal.SIGTERM)
            print(f"Stopped {name} (pid={pid})")
        except (OSError, subprocess.TimeoutExpired):
            pass
    PIDS_FILE.unlink(missing_ok=True)
    return 0


def main() -> int:
    _ensure_line_buffered_stdout()
    parser = argparse.ArgumentParser(description="AI Tech Consultant local runner")
    sub = parser.add_subparsers(dest="command", required=True)

    up_p = sub.add_parser("up-local", help="Start all three services locally")
    up_p.add_argument(
        "--verify-health",
        action="store_true",
        help="Start services, probe all /health endpoints, and shut down cleanly.",
    )
    up_p.add_argument(
        "--detach",
        action="store_true",
        help="Leave services running in background and write data/local_pids.json.",
    )

    mock_p = sub.add_parser("mock-kb", help="Start Task 1 mock server on port 8011")
    mock_p.add_argument(
        "--verify-health",
        action="store_true",
        help="Start mock server, probe /health and /v1/health, and shut down cleanly.",
    )

    for cmd_name in ("down", "test", "eval", "lint", "seed"):
        sub.add_parser(cmd_name)

    args = parser.parse_args()
    env = _load_env_defaults()

    if args.command == "lint":
        return cmd_lint(env)
    if args.command == "test":
        return cmd_test(env)
    if args.command == "eval":
        return cmd_eval(env)
    if args.command == "seed":
        return cmd_seed(env)
    if args.command == "up-local":
        return cmd_up_local(env, verify_health=args.verify_health, detach=args.detach)
    if args.command == "mock-kb":
        return cmd_mock_kb(env, verify_health=args.verify_health)
    if args.command == "down":
        return cmd_down()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
