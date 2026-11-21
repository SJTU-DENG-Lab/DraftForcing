#!/usr/bin/env python3
"""Supervise disjoint GPU workers; keep Raven's group setup inside torchrun.

Separate torchrun worlds deliberately avoid mixing prompt sharding with H3's
world-wide broadcasts or FSDP collectives. Each world has its own FileStore.
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

from resource_diagnostics import memory_snapshot, oom_evidence
from memory_preflight import check_h3_memory


def gpu_groups(value: str, per_worker: int) -> list[list[str]]:
    ids = value.replace(",", " ").split()
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("GPU_IDS must be nonempty and contain no duplicate GPU IDs")
    if per_worker < 1 or len(ids) % per_worker:
        raise ValueError(f"{len(ids)} GPUs cannot be divided into groups of {per_worker}")
    return [ids[start:start + per_worker] for start in range(0, len(ids), per_worker)]


def torchrun_command(script: str, arguments: list[str], world: int,
                     rendezvous: Path, master_addr: str, log_dir: Path | None = None) -> list[str]:
    command = [sys.executable, "-u", "-m", "torch.distributed.run",
            "--nnodes=1", f"--nproc-per-node={world}", f"--local-addr={master_addr}",
            "--rdzv-backend=c10d", f"--rdzv-endpoint={rendezvous}",
            "--rdzv-conf=store_type=file"]
    if log_dir is not None:
        # Official torchrun keeps each rank's stdout, stderr and error.json on disk.
        command.extend([f"--log-dir={log_dir}", "--tee=3"])
    return [*command, script, *arguments]


def child_env(ids: list[str], worker: int, workers: int) -> dict[str, str]:
    env = os.environ.copy()
    # A launcher invoked inside an old torchrun allocation must not inherit its ranks/store.
    for key in list(env):
        if key in {"RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "GROUP_RANK",
                   "ROLE_RANK", "ROLE_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"} or key.startswith("TORCHELASTIC_"):
            env.pop(key, None)
    env.update(CUDA_VISIBLE_DEVICES=",".join(ids), PYTHONUNBUFFERED="1", PYTHONFAULTHANDLER="1",
               H3_WORKER_RANK=str(worker), H3_WORKER_WORLD_SIZE=str(workers))
    return env


def stop_processes(processes: list[subprocess.Popen]) -> None:
    # Kill the entire process group, not just torchrun (otherwise GPU children survive).
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for process in processes:
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + 5
        while any(process.poll() is None for process in processes) and time.monotonic() < deadline:
            time.sleep(0.05)
        if sig == signal.SIGTERM:
            # Always send SIGKILL to remaining descendants, even if their parent exited.
            continue


def supervise(commands: list[tuple[list[str], dict[str, str], Path]]) -> None:
    processes: list[subprocess.Popen] = []
    threads: list[threading.Thread] = []
    lock = threading.Lock()
    tails = [deque(maxlen=120) for _ in commands]
    failed: list[tuple[int, int]] = []
    before = memory_snapshot()
    at_failure = None
    codes_before_cleanup = []
    log_dir = commands[0][2].parent if commands else Path.cwd()
    resource_file = log_dir / "resources.jsonl"
    run_id = uuid.uuid4().hex

    def save_resource(phase: str, snapshot: dict) -> None:
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            with resource_file.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"time": time.time(), "run_id": run_id,
                                         "phase": phase, **snapshot}) + "\n")
                handle.flush()
        except OSError as error:
            print(f"[diagnostic] cannot save memory evidence: {error}", flush=True)

    def relay(process: subprocess.Popen, log: Path, worker: int) -> None:
        with log.open("w", encoding="utf-8") as handle:
            for line in process.stdout:
                handle.write(line)
                handle.flush()
                with lock:
                    tails[worker].append(line)
                    print(f"[worker {worker}] {line}", end="", flush=True)
        process.stdout.close()

    try:
        save_resource("start", before)
        available = before.get("host", {}).get("MemAvailable")
        if available is not None:
            print(f"[resource] {len(commands)} worker groups; host MemAvailable={available / 2**30:.1f} GiB; log={resource_file}", flush=True)
        # 8-way simultaneous CUDA/UVM init can deadlock in nvidia_uvm
        # (uvm_gpu_retain_by_uuid / rwsem). Stagger launches so each process
        # finishes GPU registration before the next starts. Override with
        # H3_WORKER_STAGGER_SEC=0 to restore the old parallel start.
        stagger = float(os.environ.get("H3_WORKER_STAGGER_SEC", "45"))
        for worker, (command, env, log) in enumerate(commands):
            log.parent.mkdir(parents=True, exist_ok=True)
            print(f"[launch] worker {worker}/{len(commands)} GPU={env['CUDA_VISIBLE_DEVICES']} log={log}", flush=True)
            process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, start_new_session=True)
            processes.append(process)
            thread = threading.Thread(target=relay, args=(process, log, worker), daemon=True)
            thread.start()
            threads.append(thread)
            if stagger > 0 and worker + 1 < len(commands):
                print(f"[launch] stagger {stagger:.0f}s before next worker (avoid CUDA/UVM init deadlock)", flush=True)
                time.sleep(stagger)
        last_sample = time.monotonic()
        while True:
            codes = [process.poll() for process in processes]
            failed = [(index, code) for index, code in enumerate(codes) if code not in (None, 0)]
            if failed:
                codes_before_cleanup = codes
                at_failure = memory_snapshot()
                save_resource("first_failure_before_cleanup", at_failure)
                print(f"[launcher] first observed failure: {failed}. Peers will now receive SIGTERM; their later SIGTERM logs are cleanup, not initial failures.", flush=True)
                # Drain the failed worker's output before constructing its error;
                # process exit can be observed before the relay finishes logging.
                for worker, _code in failed:
                    threads[worker].join(timeout=2)
                break
            if all(code == 0 for code in codes):
                break
            if time.monotonic() - last_sample >= 10:
                save_resource("running", memory_snapshot())
                last_sample = time.monotonic()
            time.sleep(0.1)
    finally:
        stop_processes(processes)
        for thread in threads:
            thread.join(timeout=10)
    if failed:
        details = []
        evidence = oom_evidence(before, at_failure)
        report = {"run_id": run_id, "first_observed_failures": failed,
                  "returncodes_before_cleanup": codes_before_cleanup,
                  "memory_before": before, "memory_at_failure": at_failure,
                  "oom_evidence": evidence, "workers": []}
        for worker, code in failed:
            _command, env, log = commands[worker]
            directory = env.get("H3_WORKER_DIAGNOSTICS_DIR")
            errors = []
            if directory:
                root = Path(directory)
                for path in sorted(root.glob("rank_*_exception.txt")):
                    errors.append(f"{path}:\n{path.read_text(errors='replace')}")
                # Covers Python errors recorded by elastic even when console output is incomplete.
                if not errors:
                    for path in sorted(root.rglob("error.json")):
                        errors.append(f"{path}:\n{path.read_text(errors='replace')}")
            report["workers"].append({"worker": worker, "pid": processes[worker].pid,
                                      "exitcode": code, "gpu_ids": env["CUDA_VISIBLE_DEVICES"],
                                      "log": str(log), "diagnostics": directory})
            details.append(
                f"worker {worker} exited with code {code}; GPU={env['CUDA_VISIBLE_DEVICES']}\n"
                f"Full log: {log}\n"
                + (f"Per-rank diagnostics: {directory}\n" if directory else "")
                + ("\n".join(errors) + "\n" if errors else
                   "No Python exception file was found. Process signals/system kills do not necessarily produce a Python traceback.\n")
                + f"--- last {len(tails[worker])} log lines ---\n"
                + "".join(tails[worker]).rstrip()
            )
        summary_file = log_dir / "failure.json"
        try:
            summary_file.write_text(json.dumps(report, indent=2) + "\n")
        except OSError as error:
            print(f"[diagnostic] cannot save failure report: {error}", flush=True)
        memory_note = ("Observed cgroup OOM evidence:\n" + "\n".join(evidence)) if evidence else (
            "No new readable cgroup OOM counter was observed; this does NOT rule out host OOM or external termination."
        )
        raise RuntimeError(f"worker failed; peers stopped. Failure report: {summary_file}\n{memory_note}\n" + "\n\n".join(details))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("h3", "ddp", "wan"), required=True)
    parser.add_argument("--gpu-ids", required=True)
    parser.add_argument("--gpus-per-worker", type=int, default=1)
    parser.add_argument("--master-addr", default="127.0.0.1")
    parser.add_argument("--log-dir", required=True)
    parser.add_argument("script")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    ids = gpu_groups(args.gpu_ids, 1)
    per_worker = len(ids) if args.mode == "ddp" else (1 if args.mode == "wan" else args.gpus_per_worker)
    groups = gpu_groups(args.gpu_ids, per_worker)
    if args.mode == "h3":
        check_h3_memory(args.arguments, len(groups), per_worker)
    log_dir = Path(args.log_dir).resolve()
    script = str(Path(args.script).resolve())
    entry = str(Path(__file__).with_name("worker_entry.py"))
    diagnostic_root = log_dir / "diagnostics" / uuid.uuid4().hex
    with tempfile.TemporaryDirectory(prefix="h3_wan_rdzv_") as directory:
        commands = []
        for worker, group in enumerate(groups):
            env = child_env(group, worker, len(groups))
            diagnostic_dir = diagnostic_root / f"worker_{worker:03d}"
            diagnostic_dir.mkdir(parents=True, exist_ok=True)
            env["H3_WORKER_DIAGNOSTICS_DIR"] = str(diagnostic_dir)
            arguments = [script, *args.arguments]
            if args.mode == "wan":
                arguments += ["--rank", str(worker), "--world-size", str(len(groups))]
                env["TORCHELASTIC_ERROR_FILE"] = str(diagnostic_dir / "error.json")
                command = [sys.executable, "-u", entry, *arguments]
            else:
                command = torchrun_command(entry, arguments, len(group),
                                           Path(directory) / f"worker_{worker}", args.master_addr,
                                           diagnostic_dir / "elastic")
            commands.append((command, env, log_dir / f"worker_{worker:03d}.log"))
        supervise(commands)


def interrupt(_signum, _frame) -> None:
    raise KeyboardInterrupt()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt)
    main()
