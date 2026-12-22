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


def normalize_eval_dirs(raw):
    if not isinstance(raw, (list, tuple)):
        return []
    cleaned = []
    seen = set()
    for item in raw:
        if not isinstance(item, str):
            continue
        path = item.strip().rstrip("/")
        if not path:
            continue
        if (
            path.startswith("/")
            or "\\" in path
            or ":" in path
            or any(ch in path for ch in ("\n", "\r", "\0"))
            or any(part in ("", ".", "..") for part in path.split("/"))
        ):
            continue
        if path not in seen:
            seen.add(path)
            cleaned.append(path)
    return cleaned


def command_env(job, base_env=None, archive_dirs=None):
    env = dict(os.environ if base_env is None else base_env)
    env["PYTHONUNBUFFERED"] = "1"
    for field, env_name in (
        ("generate_response", "GATESTEER_GENERATE_RESPONSE"),
        ("evaluate", "GATESTEER_EVALUATE"),
    ):
        value = job.get(field) if isinstance(job, dict) else None
        if value not in (None, ""):
            text = "true" if value is True else ("false" if value is False else str(value).strip().lower())
            if text:
                env[env_name] = text
    for field, env_name in (
        ("model", "GATESTEER_MODEL"),
        ("layer", "GATESTEER_LAYER"),
        ("dataset", "GATESTEER_DATASET"),
        ("method", "GATESTEER_METHOD"),
        ("multiplier", "GATESTEER_MULTIPLIER"),
    ):
        value = job.get(field) if isinstance(job, dict) else None
        if value not in (None, ""):
            text = str(value).strip()
            if text:
                env[env_name] = text
    for field, env_name in (
        ("train_hparam", "GATESTEER_TRAIN_HPARAM"),
        ("apply_hparam", "GATESTEER_APPLY_HPARAM"),
    ):
        value = str((job.get(field) if isinstance(job, dict) else "") or "").strip()
        if re.fullmatch(r"exp_dashboard/data/jobs/configs/[A-Za-z0-9._-]+/(generate|apply)_(vanilla|prompt|caa|reps|gate_steer)\.yaml", value):
            env[env_name] = value
    if archive_dirs:
        env["GATESTEER_EVAL_DIRS"] = ":".join(Path(path).resolve().as_posix() for path in archive_dirs)
    else:
        eval_dirs = normalize_eval_dirs(job.get("eval_dirs") if isinstance(job, dict) else None)
        if eval_dirs:
            env["GATESTEER_EVAL_DIRS"] = ":".join(eval_dirs)
    return env


def execute_command(job, archive_dirs=None):
    command = job.get("command") or ""
    log_dir = SCRIPT_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / ("%s.log" % job.get("job_id", "job"))
    if not command.strip():
        log_path.write_text("no command\n", encoding="utf-8")
        return 0, log_path
    print("[agent] run:", command, flush=True)
    env = command_env(job, archive_dirs=archive_dirs)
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


TASK_OUTPUT_PREFIX = "exp_dashboard/data/task_outputs"
GENERATION_ROOTS = ("examples/generation", "generation")
TEST_GENERATION_NAMES = (
    "all_generation_results.json",
    "all_generation_results_generation.json",
    "all_generation_results_test.json",
)


def job_flag(job, field, default):
    value = job.get(field) if isinstance(job, dict) else None
    if value in (None, ""):
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() not in ("0", "false", "no")


def is_eval_only(job):
    return not job_flag(job, "generate_response", True) and job_flag(job, "evaluate", False)


def has_test_generation(directory):
    return any((directory / name).is_file() for name in TEST_GENERATION_NAMES)


def archived_eval_dirs(worktree, job):
    """Absolute archive directories for an eval-only job. None when the job still generates text."""
    if not is_eval_only(job):
        return None
    target = str((job.get("target_job_id") if isinstance(job, dict) else "") or "").strip()
    rel_dirs = normalize_eval_dirs(job.get("eval_dirs") if isinstance(job, dict) else None)
    if not target or not rel_dirs:
        raise ValueError("单独评分没有当前任务的归档目录，未使用 main 上的公共生成目录")
    root = (worktree / TASK_OUTPUT_PREFIX / safe_token(target, 96)).resolve()
    found = []
    for rel in rel_dirs:
        src = (root / rel).resolve()
        if src != root and root not in src.parents:
            raise ValueError("归档目录越界：%s" % rel)
        if not has_test_generation(src):
            raise ValueError("当前任务 %s 的归档里没有测试集生成文件：%s" % (target, rel))
        found.append(src)
    return found


def archive_snapshot(archive_dirs):
    found = {}
    for directory in archive_dirs or []:
        if not Path(directory).is_dir():
            continue
        for path in Path(directory).iterdir():
            if path.is_file() and generation_file_wanted(path):
                stat = path.stat()
                found[path.resolve()] = (stat.st_size, stat.st_mtime_ns)
    return found


def changed_archive_files(archive_dirs, before):
    changed = []
    for directory in archive_dirs or []:
        if not Path(directory).is_dir():
            continue
        for path in sorted(Path(directory).iterdir()):
            if not path.is_file() or not generation_file_wanted(path):
                continue
            stat = path.stat()
            if before.get(path.resolve()) != (stat.st_size, stat.st_mtime_ns):
                changed.append(path)
    return changed


def record_eval_failure(job, message):
    log_dir = SCRIPT_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / ("%s.log" % job.get("job_id", "job"))
    log_path.write_text(message + "\n", encoding="utf-8")
    print("[agent] %s" % message, flush=True)
    return 1, log_path


def is_evaluation_summary(name):
    return name.startswith("all_evaluation_results_") and name.endswith(".json") and "detial" not in name and "detail" not in name


def generation_file_wanted(path):
    if path.suffix != ".json" or ".ipynb_checkpoints" in path.parts:
        return False
    name = path.name
    if is_evaluation_summary(name):
        return True
    if name == "all_generation_results.json" or name.startswith("all_generation_results_"):
        return True
    if name.startswith("tmp_generation_results_"):
        return True
    return "scores" in name


def trust_region_index():
    root = REPO_ROOT / "examples" / "vectors"
    found = {}
    if not root.is_dir():
        return found
    for path in root.rglob("trust_region_layer_*.pt"):
        if not path.is_file() or ".ipynb_checkpoints" in path.parts:
            continue
        relative = path.relative_to(REPO_ROOT).as_posix()
        stat = path.stat()
        found[relative] = (stat.st_size, stat.st_mtime_ns)
    return found


def archive_trust_region(worktree, machine_id, job_id, before, after):
    changed = [relative for relative in sorted(after) if before.get(relative) != after[relative]]
    if not changed:
        print("[agent] no trust region file to archive for", job_id, flush=True)
        return
    token = safe_token(job_id, 96)
    base = worktree / TASK_OUTPUT_PREFIX / token
    repo_root = REPO_ROOT.resolve()
    copied = 0
    for relative in changed:
        source = (REPO_ROOT / relative).resolve()
        if source != repo_root and repo_root not in source.parents:
            continue
        if not source.is_file() or source.suffix != ".pt" or not source.name.startswith("trust_region_layer_"):
            continue
        destination = base / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        copied += 1
    if not copied:
        return
    run(["git", "-C", str(worktree), "add", "-f", "--", "%s/%s" % (TASK_OUTPUT_PREFIX, token)])
    diff = run(
        ["git", "-C", str(worktree), "diff", "--cached", "--quiet", "--", TASK_OUTPUT_PREFIX],
        check=False,
    )
    if diff.returncode == 0:
        return
    run(
        [
            "git", "-C", str(worktree), "commit", "-m",
            "archive(%s): %s" % (machine_id, job_id), "--", TASK_OUTPUT_PREFIX,
        ]
    )
    run(["git", "-C", str(worktree), "push", "origin", "HEAD:results/%s" % machine_id])
    print("[agent] archived trust region for", job_id, flush=True)


def generation_index():
    found = {}
    for root_name in GENERATION_ROOTS:
        root = REPO_ROOT / root_name
        if not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(str(root)):
            dirnames[:] = [item for item in dirnames if item != ".ipynb_checkpoints"]
            for name in filenames:
                path = Path(dirpath) / name
                if not generation_file_wanted(path):
                    continue
                relative = path.relative_to(REPO_ROOT).as_posix()
                if not relative or relative.startswith("/") or ".." in Path(relative).parts:
                    continue
                stat = path.stat()
                found[relative] = (stat.st_size, stat.st_mtime_ns)
    return found


def outputs_already_archived(worktree):
    listed = run(
        ["git", "-C", str(worktree), "ls-tree", "-d", "--name-only", "HEAD", TASK_OUTPUT_PREFIX],
        check=False,
    )
    return listed.returncode == 0 and TASK_OUTPUT_PREFIX in listed.stdout.split()


def stage_task_outputs(worktree, label, relatives):
    token = safe_token(label, 96)
    copied = 0
    base = worktree / TASK_OUTPUT_PREFIX / token
    repo_root = REPO_ROOT.resolve()
    for relative in relatives:
        source = (REPO_ROOT / relative).resolve()
        if source != repo_root and repo_root not in source.parents:
            continue
        if not source.is_file() or not generation_file_wanted(source):
            continue
        destination = base / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        copied += 1
    if not copied:
        return ""
    run(["git", "-C", str(worktree), "add", "-f", "--", "%s/%s" % (TASK_OUTPUT_PREFIX, token)])
    return token


def stage_inplace_scores(worktree, job_id, target_job_id, changed_files):
    if not changed_files:
        return ""
    target = str(target_job_id or "").strip()
    target_token = safe_token(target, 96) if target else ""
    job_token = safe_token(str(job_id), 96)
    target_root = (worktree / TASK_OUTPUT_PREFIX / target_token).resolve() if target_token else None
    to_add = []
    for path in changed_files:
        resolved = Path(path).resolve()
        to_add.append(resolved.relative_to(worktree.resolve()).as_posix())
        if (
            target_root
            and job_token != target_token
            and is_evaluation_summary(resolved.name)
            and (resolved == target_root or target_root in resolved.parents)
        ):
            dest = worktree / TASK_OUTPUT_PREFIX / job_token / resolved.relative_to(target_root)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(resolved, dest)
            to_add.append(dest.relative_to(worktree.resolve()).as_posix())
    if not to_add:
        return ""
    run(["git", "-C", str(worktree), "add", "-f", "--", *to_add])
    return "inplace"


def archive_generations(worktree, branch, machine_id, job_id, before, after, target_job_id="", inplace_files=None):
    labels = []
    if not outputs_already_archived(worktree) and before:
        existing = stage_task_outputs(
            worktree,
            "existing-%s" % time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()),
            sorted(before),
        )
        if existing:
            labels.append(existing)
    changed = [relative for relative in sorted(after) if before.get(relative) != after[relative]]
    current = stage_task_outputs(worktree, job_id, changed)
    if current:
        labels.append(current)
    target = str(target_job_id or "").strip()
    if target and target != str(job_id):
        eval_changed = [relative for relative in changed if is_evaluation_summary(Path(relative).name)]
        synced = stage_task_outputs(worktree, target, eval_changed)
        if synced:
            labels.append(synced)
    if stage_inplace_scores(worktree, job_id, target, inplace_files):
        labels.append("inplace")
    if not labels:
        print("[agent] no generation files to archive for", job_id, flush=True)
        return
    diff = run(
        ["git", "-C", str(worktree), "diff", "--cached", "--quiet", "--", TASK_OUTPUT_PREFIX],
        check=False,
    )
    if diff.returncode == 0:
        return
    run(
        [
            "git", "-C", str(worktree), "commit", "-m",
            "archive(%s): %s" % (machine_id, job_id), "--", TASK_OUTPUT_PREFIX,
        ]
    )
    run(["git", "-C", str(worktree), "push", "origin", "HEAD:%s" % branch])
    print("[agent] archived %s on %s" % (", ".join(labels), branch), flush=True)


def write_shard(job, machine_id, status, log_path=None, exit_code=None, archive_note=""):
    job_id = job.get("job_id") or "job"
    note_parts = ["job_id=%s" % job_id, "kind=%s" % job.get("kind", "")]
    for field in ("generate_response", "evaluate", "target_job_id", "eval_model", "eval_base_url"):
        value = job.get(field)
        if value not in (None, ""):
            text = "true" if value is True else ("false" if value is False else str(value).strip())
            if text:
                note_parts.append("%s=%s" % (field, text))
    if archive_note:
        note_parts.append(archive_note)
    notes = " ".join(note_parts)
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
        notes,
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
    if job.get("multiplier") not in (None, ""):
        args.extend(["--multiplier", str(job["multiplier"])])
    if job.get("train_hparam"):
        args.extend(["--train-hparam", str(job["train_hparam"])])
    if job.get("apply_hparam"):
        args.extend(["--apply-hparam", str(job["apply_hparam"])])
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


def interrupt_other_running(worktree, machine_id, job_id):
    shard_dir = worktree / "exp_dashboard/data/shards" / safe_token(machine_id, 40)
    if not shard_dir.is_dir():
        return []
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    changed = []
    for path in sorted(shard_dir.glob("*.json")):
        try:
            data = read_json(path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print("[agent] skip unreadable shard %s: %s" % (path.name, exc), flush=True)
            continue
        if data.get("status") != "running":
            continue
        instance = str(data.get("instance_id") or path.stem)
        if instance == str(job_id):
            continue
        data["status"] = "interrupted"
        data["updated_at"] = now
        note = "interrupted_by=%s" % job_id
        notes = str(data.get("notes") or "")
        if note not in notes.split():
            data["notes"] = (notes + " " + note).strip()
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        changed.append(path.relative_to(worktree).as_posix())
    if not changed:
        return []
    run(["git", "-C", str(worktree), "add", "--"] + changed)
    diff = run(
        ["git", "-C", str(worktree), "diff", "--cached", "--quiet", "--"] + changed,
        check=False,
    )
    if diff.returncode == 0:
        return []
    run(
        [
            "git", "-C", str(worktree), "commit", "-m",
            "interrupt(%s): %s" % (machine_id, job_id), "--",
        ] + changed
    )
    run(["git", "-C", str(worktree), "push", "origin", "HEAD:results/%s" % machine_id])
    print("[agent] interrupted %s" % ", ".join(changed), flush=True)
    return changed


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
    interrupt_other_running(worktree, machine_id, job_id)
    running_path = write_shard(job, machine_id, "running")
    publish_shard(running_path, machine_id, "running(%s): %s" % (machine_id, job_id))
    archive_dirs = None
    archive_before = {}
    archive_note = ""
    try:
        archive_dirs = archived_eval_dirs(worktree, job)
    except ValueError as exc:
        exit_code, log_path = record_eval_failure(job, str(exc))
    else:
        if archive_dirs:
            archive_before = archive_snapshot(archive_dirs)
        before = generation_index()
        trust_before = trust_region_index()
        exit_code, log_path = execute_command(job, archive_dirs)
        try:
            archive_generations(
                worktree,
                "results/%s" % machine_id,
                machine_id,
                job_id,
                before,
                generation_index(),
                target_job_id=str(job.get("target_job_id") or "").strip(),
                inplace_files=changed_archive_files(archive_dirs, archive_before) if archive_dirs else None,
            )
            if "precompute_trust_region.py" in str(job.get("command") or ""):
                archive_trust_region(worktree, machine_id, job_id, trust_before, trust_region_index())
        except Exception as exc:
            archive_note = "未归档: %s" % exc
            print("[agent] archive failed: %s" % exc, file=sys.stderr, flush=True)
    status = "completed" if exit_code == 0 else "failed"
    shard_path = write_shard(
        job,
        machine_id,
        status,
        log_path=log_path,
        exit_code=exit_code,
        archive_note=archive_note,
    )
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
