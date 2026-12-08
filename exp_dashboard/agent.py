#!/usr/bin/env python3
"""Poll origin/main for jobs addressed to this machine.

A T4 has no inbound port, so this process discovers work by pulling main.
Only a pending job whose machine_id matches GATESTEER_MACHINE_ID is claimed.
The claim is pushed to main. The result shard is committed only on
results/<machine_id>, using a separate worktree so main never contains it.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
JOBS_DIR = SCRIPT_DIR / "data" / "jobs" / "pending"
COLLECTOR = SCRIPT_DIR / "collector.py"
POLL_SECONDS = 30


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


def commit_and_push_main(path, message):
    relative = path.relative_to(REPO_ROOT).as_posix()
    run(["git", "add", "--", relative])
    diff = run(["git", "diff", "--cached", "--quiet", "--", relative], check=False)
    if diff.returncode == 0:
        print("[agent] no staged change for", relative, flush=True)
        return
    run(["git", "commit", "-m", message, "--", relative])
    for attempt in range(3):
        pushed = run(["git", "push", "origin", "HEAD:main"], check=False)
        if pushed.returncode == 0:
            return
        run(["git", "pull", "--rebase", "--autostash", "origin", "main"])
    raise RuntimeError("failed to push %s to main" % relative)


def claim_job(path, machine_id):
    job = read_json(path)
    if job.get("machine_id") != machine_id or job.get("status") != "pending":
        return None
    job["status"] = "running"
    job["claimed_at"] = utc_now()
    job["claimed_by"] = machine_id
    write_json(path, job)
    commit_and_push_main(path, "claim(%s): %s" % (machine_id, job.get("job_id", path.stem)))
    return job


def find_job(machine_id):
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
    completed = subprocess.run(
        command,
        cwd=str(REPO_ROOT),
        shell=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    log_path.write_text(completed.stdout or "", encoding="utf-8")
    if completed.stdout:
        print(completed.stdout.rstrip(), flush=True)
    return completed.returncode, log_path


def write_shard(job, machine_id, exit_code, log_path):
    status = "completed" if exit_code == 0 else "failed"
    instance_id = "%s_%s" % (job.get("job_id", "job"), uuid.uuid4().hex[:6])
    args = [
        sys.executable,
        str(COLLECTOR),
        "--mode",
        "shard",
        "--machine-id",
        machine_id,
        "--instance-id",
        instance_id,
        "--stage",
        str(job.get("stage") or "ping"),
        "--task-key",
        str(job.get("task_key") or job.get("job_id") or "ping"),
        "--status",
        status,
        "--exit-code",
        str(exit_code),
        "--command",
        str(job.get("command") or ""),
        "--log-file",
        str(log_path),
        "--notes",
        "job_id=%s kind=%s" % (job.get("job_id", ""), job.get("kind", "")),
    ]
    if job.get("model"):
        args.extend(["--model", str(job["model"])])
    if job.get("layer") not in (None, ""):
        args.extend(["--layer", str(job["layer"])])
    if job.get("dataset"):
        args.extend(["--domain", str(job["dataset"])])
    if job.get("method"):
        args.extend(["--method", str(job["method"])])
    run(args)
    shard_dir = SCRIPT_DIR / "data" / "shards" / machine_id
    matches = sorted(shard_dir.glob("*.json"), key=lambda item: item.stat().st_mtime)
    if not matches:
        raise RuntimeError("collector did not write shard for %s" % instance_id)
    return matches[-1]


def ensure_results_worktree(machine_id):
    branch = "results/%s" % machine_id
    worktree = Path("/tmp") / ("gatesteer-results-%s" % machine_id)
    if (worktree / ".git").exists():
        run(["git", "-C", str(worktree), "fetch", "origin", branch], check=False)
        run(["git", "-C", str(worktree), "checkout", branch], check=False)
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


def publish_shard(shard_path, machine_id, job_id):
    worktree, branch = ensure_results_worktree(machine_id)
    relative = shard_path.relative_to(REPO_ROOT)
    destination = worktree / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(shard_path, destination)
    rel = relative.as_posix()
    run(["git", "-C", str(worktree), "add", "--", rel])
    run(["git", "-C", str(worktree), "commit", "-m", "result(%s): %s" % (machine_id, job_id), "--", rel])
    run(["git", "-C", str(worktree), "push", "origin", "HEAD:%s" % branch])
    print("[agent] published %s on %s" % (rel, branch), flush=True)


def finish_job(path, job, status):
    job["status"] = status
    job["finished_at"] = utc_now()
    write_json(path, job)
    commit_and_push_main(path, "%s(%s): %s" % (status, job.get("claimed_by", ""), job.get("job_id", path.stem)))


def process_one(machine_id):
    pull_main()
    path = find_job(machine_id)
    if path is None:
        print("[agent] no pending job for %s" % machine_id, flush=True)
        return False
    job = claim_job(path, machine_id)
    if job is None:
        print("[agent] job disappeared before claim: %s" % path.name, flush=True)
        return False
    print("[agent] claimed %s" % job.get("job_id"), flush=True)
    exit_code, log_path = execute_command(job)
    shard_path = write_shard(job, machine_id, exit_code, log_path)
    publish_shard(shard_path, machine_id, job.get("job_id", path.stem))
    finish_job(path, job, "completed" if exit_code == 0 else "failed")
    return True


def main():
    parser = argparse.ArgumentParser(description="Claim this machine's GateSteer jobs from origin/main")
    parser.add_argument("--once", action="store_true", help="Pull once, run at most one job, then exit")
    parser.add_argument("--machine", default=os.environ.get("GATESTEER_MACHINE_ID", ""))
    parser.add_argument("--interval", type=int, default=POLL_SECONDS)
    args = parser.parse_args()
    machine_id = args.machine.strip()
    if not machine_id:
        print("Set GATESTEER_MACHINE_ID or pass --machine", file=sys.stderr)
        return 2
    print("[agent] machine=%s once=%s" % (machine_id, args.once), flush=True)
    while True:
        try:
            process_one(machine_id)
        except Exception as exc:
            print("[agent] error: %s" % exc, file=sys.stderr, flush=True)
            if args.once:
                return 1
        if args.once:
            return 0
        time.sleep(max(5, args.interval))


if __name__ == "__main__":
    sys.exit(main())
