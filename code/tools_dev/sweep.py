"""Serve each model with vLLM in turn and run its conditions on every question file.

Finished questions are skipped (run_experiment.py resumes), so re-running only fills gaps.

Usage (from the `code/` directory, on the GPU machine):
    python tools_dev/sweep.py --out-dir /content/drive/MyDrive/EECE5668/results
    python tools_dev/sweep.py --out-dir ... --only Qwen/Qwen2.5-7B-Instruct
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import requests

CODE_DIR = Path(__file__).resolve().parents[1]
QUESTION_FILES = [CODE_DIR / "questions" / "questions_v1.jsonl", CODE_DIR / "questions" / "questions_v2.jsonl"]
SWEEP = [
    ("Qwen/Qwen2.5-7B-Instruct", ["C1", "C1T", "C2R", "C3"]),
    ("Qwen/Qwen2.5-14B-Instruct", ["C0E", "C1", "C1T", "C2R", "C3"]),
    ("Qwen/Qwen2.5-3B-Instruct", ["C0E", "C1", "C2R"]),
    ("Qwen/Qwen2.5-1.5B-Instruct", ["C0E", "C1", "C2R"]),
    ("Qwen/Qwen2.5-32B-Instruct", ["C0E", "C1", "C2R", "C3"]),  # ~64 GB in bf16
]
PORT = 8000


def serve(model: str, log_dir: Path, max_len: int = 16384) -> subprocess.Popen:
    subprocess.run(["pkill", "-f", "vllm serve"])
    log = open(log_dir / f"vllm_{model.split('/')[-1]}.log", "w")
    proc = subprocess.Popen(
        ["vllm", "serve", model, "--enable-auto-tool-choice", "--tool-call-parser", "hermes",
         "--max-model-len", str(max_len), "--gpu-memory-utilization", "0.90", "--port", str(PORT)],
        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    for i in range(360):
        try:
            if requests.get(f"http://localhost:{PORT}/v1/models", timeout=2).ok:
                print(f"{model}: ready after {i * 5}s", flush=True)
                return proc
        except requests.RequestException:
            pass
        if proc.poll() is not None:
            raise RuntimeError(f"{model}: server exited; see {log.name}")
        time.sleep(5)
    proc.terminate()
    raise RuntimeError(f"{model}: not ready after 30 min")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--log-dir", default=None, help="vLLM logs (default: <out-dir>/../logs)")
    parser.add_argument("--only", nargs="*", default=None, help="Run only these models")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    log_dir = Path(args.log_dir) if args.log_dir else Path(args.out_dir).parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    for model, conds in SWEEP:
        if args.only and model not in args.only:
            continue
        try:
            proc = serve(model, log_dir)
        except RuntimeError as exc:  # one model failing to load must not stop the rest
            print(f"SKIPPED {exc}", flush=True)
            continue
        try:
            for qfile in QUESTION_FILES:
                subprocess.run([sys.executable, str(CODE_DIR / "run_experiment.py"), "--model", model,
                                "--conditions", *conds, "--questions", str(qfile), "--out-dir", args.out_dir,
                                "--workers", str(args.workers)], cwd=CODE_DIR)
        finally:
            proc.terminate()
            proc.wait()
    print("Sweep finished.", flush=True)


if __name__ == "__main__":
    main()
