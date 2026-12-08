#!/usr/bin/env python3
"""Poll origin/main for jobs addressed to this machine.

A T4 has no inbound port, so this process discovers work by pulling main.
Only a pending job whose machine_id matches GATESTEER_MACHINE_ID is taken.
This process never pushes to main. Running and finished shards are committed
only on results/<machine_id>, using a separate worktree.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
JOBS_DIR = SCRIPT_DIR / "data" / "jobs" / "pending"
COLLECTOR = SCRIPT_DIR / "collector.py"
POLL_SECONDS = 30


def git_env():
    env = os.environ.copy()
    env.setdefault("GIT_AUTHOR_NAME", "gatesteer-agent")
    env.setdefault("GIT_AUTHOR_EMAIL", "gatesteer-agent@localhost")
    env.setdefault("GIT_COMMITTER_NAME", env["GIT_AUTHOR_NAME"])
    env.setdefault("GIT_COMMITTER_EMAIL", env["GIT_AUTHOR_EMAIL"])
    return env


def run(args, cwd=None, check=True):
    print("[agent]", " ".join(args), flush=True)
    completed = subprocess.run(
        args,
        cwd=str(cwd or REPO_ROOT),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=git_env(),
    )
    if completed.stdout:
        print(completed.stdout.rstrip(), flush=True)
    if check and completed.returncode != 0:
        raise RuntimeError("command failed (%s): %s" % (completed.returncode, " ".join(args)))
    return completed


def git_sha():
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True
    ).strip()


def pull_main():
    completed = run(["git", "pull", "--ff-only", "origin", "main"], check=False)
    if completed.returncode == 0:
        return
    run(["git", "pull", "--rebase", "--autostash", "origin", "main"])


def read_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("job file is not an object: %s" % path)
    return data


def safe_token(raw, max_len):
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", str(raw).strip()).strip("-._")
    return (cleaned or "unknown")[:max_len]


def shard_relative(machine_id, job_id):
    return "exp_dashboard/data/shards/%s/%s.json" % (
        safe_token(machine_id, 40),
        safe_token(job_id, 96),
    )


def resolve_job(machine_id, worktree, job_id):
    token = safe_token(job_id, 96)
    path = JOBS_DIR / ("%s.json" % token)
    if not path.is_file():
        print("[agent] job file not found: %s" % token, flush=True)
        return None
    try:
        job = read_json(path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print("[agent] skip unreadable job %s: %s" % (path.name, exc), flush=True)
        return None
    if job.get("machine_id") != machine_id or job.get("status") != "pending":
        print("[agent] skip %s; machine or status does not match" % token, flush=True)
        return None
    actual_id = job.get("job_id") or path.stem
    job["job_id"] = actual_id
    if (worktree / shard_relative(machine_id, actual_id)).is_file():
        print("[agent] skip %s; shard already on results branch" % actual_id, flush=True)
        return None
    return path, job


def find_job(machine_id, worktree):
    if not JOBS_DIR.is_dir():
        return None
    for path in sorted(JOBS_DIR.glob("*.json")):
        try:
            job = read_json(path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print("[agent] skip unreadable job %s: %s" % (path.name, exc), flush=True)
            continue
        if job.get("machine_id") != machine_id or job.get("status") != "pending":
            continue
        job_id = job.get("job_id") or path.stem
        if (worktree / shard_relative(machine_id, job_id)).is_file():
            print("[agent] skip %s; shard already on results branch" % job_id, flush=True)
            continue
        return path
    return None


def execute_command(job):
    command = job.get("command") or ""
    log_dir = SCRIPT_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / ("%s.log" % job.get("job_id", "job"))
    if not command.strip():
        log_path.write_text("no command\n", encoding="utf-8")
        return 0, log_path
    print("[agent] run:", command, flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    process = subprocess.Popen(
        command,
        cwd=str(REPO_ROOT),
        shell=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
        env=env,
    )
    with open(log_path, "w", encoding="utf-8") as handle:
        for line in process.stdout:
            handle.write(line)
            handle.flush()
            print(line, end="", flush=True)
    return process.wait(), log_path


def write_shard(job, machine_id, status, log_path=None, exit_code=None):
    job_id = job.get("job_id") or "job"
    args = [
        sys.executable,
        str(COLLECTOR),
        "--mode",
        "shard",
        "--machine-id",
        machine_id,
        "--instance-id",
        str(job_id),
        "--stage",
        str(job.get("stage") or "ping"),
        "--task-key",
        str(job.get("task_key") or job_id or "ping"),
        "--status",
        status,
        "--command",
        str(job.get("command") or ""),
        "--notes",
        "job_id=%s kind=%s" % (job_id, job.get("kind", "")),
    ]
    if exit_code is not None:
        args.extend(["--exit-code", str(exit_code)])
    if log_path is not None:
        args.extend(["--log-file", str(log_path)])
    if job.get("model"):
        args.extend(["--model", str(job["model"])])
    if job.get("layer") not in (None, ""):
        args.extend(["--layer", str(job["layer"])])
    if job.get("dataset"):
        args.extend(["--domain", str(job["dataset"])])
    if job.get("method"):
        args.extend(["--method", str(job["method"])])
    run(args)
    shard_path = REPO_ROOT / shard_relative(machine_id, job_id)
    if not shard_path.is_file():
        raise RuntimeError("collector did not write shard for %s" % job_id)
    return shard_path


def ensure_results_worktree(machine_id):
    branch = "results/%s" % machine_id
    worktree = Path("/tmp") / ("gatesteer-results-%s" % machine_id)
    if (worktree / ".git").exists():
        fetched = run(["git", "-C", str(worktree), "fetch", "origin", branch], check=False)
        run(["git", "-C", str(worktree), "checkout", branch], check=False)
        if fetched.returncode == 0:
            run(["git", "-C", str(worktree), "merge", "--ff-only", "FETCH_HEAD"], check=False)
        return worktree, branch
    if worktree.exists():
        shutil.rmtree(worktree)
    fetched = run(
        ["git", "fetch", "origin", "refs/heads/%s:refs/remotes/origin/%s" % (branch, branch)],
        check=False,
    )
    if fetched.returncode == 0:
        run(["git", "worktree", "add", "-B", branch, str(worktree), "origin/%s" % branch])
    else:
        run(["git", "worktree", "add", "-b", branch, str(worktree), "HEAD"])
    return worktree, branch


def publish_shard(shard_path, machine_id, message):
    worktree, branch = ensure_results_worktree(machine_id)
    relative = shard_path.relative_to(REPO_ROOT)
    destination = worktree / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(shard_path, destination)
    rel = relative.as_posix()
    run(["git", "-C", str(worktree), "add", "--", rel])
    diff = run(["git", "-C", str(worktree), "diff", "--cached", "--quiet", "--", rel], check=False)
    if diff.returncode == 0:
        print("[agent] no staged change for", rel, flush=True)
        return
    run(["git", "-C", str(worktree), "commit", "-m", message, "--", rel])
    run(["git", "-C", str(worktree), "push", "origin", "HEAD:%s" % branch])
    print("[agent] published %s on %s" % (rel, branch), flush=True)


def process_one(machine_id, job_id=""):
    pull_main()
    worktree, _branch = ensure_results_worktree(machine_id)
    if job_id:
        found = resolve_job(machine_id, worktree, job_id)
        if found is None:
            return False
        path, job = found
        job_id = job["job_id"]
    else:
        path = find_job(machine_id, worktree)
        if path is None:
            print("[agent] no pending job for %s" % machine_id, flush=True)
            return False
        job = read_json(path)
        if job.get("machine_id") != machine_id or job.get("status") != "pending":
            print("[agent] job disappeared before claim: %s" % path.name, flush=True)
            return False
        job_id = job.get("job_id") or path.stem
        job["job_id"] = job_id
    print("[agent] claimed %s" % job_id, flush=True)
    running_path = write_shard(job, machine_id, "running")
    publish_shard(running_path, machine_id, "running(%s): %s" % (machine_id, job_id))
    exit_code, log_path = execute_command(job)
    status = "completed" if exit_code == 0 else "failed"
    shard_path = write_shard(job, machine_id, status, log_path=log_path, exit_code=exit_code)
    publish_shard(shard_path, machine_id, "result(%s): %s" % (machine_id, job_id))
    return True


def main():
    parser = argparse.ArgumentParser(description="Claim this machine's GateSteer jobs from origin/main")
    parser.add_argument("--once", action="store_true", help="Pull once, run at most one job, then exit")
    parser.add_argument("--job-id", default="", help="Run this pending job only, without taking another")
    parser.add_argument("--machine", default=os.environ.get("GATESTEER_MACHINE_ID", ""))
    parser.add_argument("--interval", type=int, default=POLL_SECONDS)
    args = parser.parse_args()
    machine_id = args.machine.strip()
    job_id = args.job_id.strip()
    if not machine_id:
        print("Set GATESTEER_MACHINE_ID or pass --machine", file=sys.stderr)
        return 2
    print("[agent] machine=%s once=%s job_id=%s" % (machine_id, args.once, job_id), flush=True)
    while True:
        try:
            process_one(machine_id, job_id)
        except Exception as exc:
            print("[agent] error: %s" % exc, file=sys.stderr, flush=True)
            if args.once:
                return 1
        if args.once:
            return 0
        time.sleep(max(5, args.interval))


if __name__ == "__main__":
    sys.exit(main())
