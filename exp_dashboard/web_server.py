#!/usr/bin/env python3
"""Local web service for dispatching jobs and viewing every machine's results.

The page talks only to this process. Git fetch, commit, and push stay here.
"""

import json
import os
import shutil
import subprocess
import tempfile
import uuid
import webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
JOBS_DIR = SCRIPT_DIR / "data" / "jobs" / "pending"
BUNDLE_PATH = SCRIPT_DIR / "data" / "merged" / "dashboard_bundle.json"
INDEX_PATH = SCRIPT_DIR / "index.html"
HOST = "127.0.0.1"
PORT = 8765


def utc_stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def run_git(args, check=True):
    completed = subprocess.run(
        ["git", *args],
        cwd=str(REPO_ROOT),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if check and completed.returncode != 0:
        raise RuntimeError(completed.stdout.strip() or "git %s failed" % " ".join(args))
    return completed


def defaults():
    return {
        "job_id": "ping_develop-41-t4_%s_%s" % (utc_stamp(), uuid.uuid4().hex[:6]),
        "machine_id": "develop-41-t4",
        "kind": "ping",
        "command": "echo gatesteer-ping",
        "model": "gemma-2-2b-it",
        "layer": 20,
        "dataset": "SteerEval/personality",
        "method": "caa",
        "stage": "ping",
        "task_key": "ping",
        "status": "pending",
    }


def publish_job(payload):
    job = defaults()
    for key in ("machine_id", "kind", "command", "model", "layer", "dataset", "method", "stage", "task_key", "job_id"):
        if payload.get(key) not in (None, ""):
            job[key] = payload[key]
    job["status"] = "pending"
    job["created_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    safe_id = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in str(job["job_id"]))[:96]
    job["job_id"] = safe_id or defaults()["job_id"]
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    path = JOBS_DIR / ("%s.json" % job["job_id"])
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(job, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    relative = path.relative_to(REPO_ROOT).as_posix()
    run_git(["add", "--", relative])
    run_git(["commit", "-m", "dispatch(%s): %s" % (job["machine_id"], job["job_id"]), "--", relative])
    last_error = ""
    for _attempt in range(3):
        pushed = run_git(["push", "origin", "HEAD:main"], check=False)
        if pushed.returncode == 0:
            return job
        last_error = pushed.stdout.strip()
        run_git(["pull", "--rebase", "--autostash", "origin", "main"])
    raise RuntimeError(last_error or "failed to push job to main")


def result_refs():
    fetched = run_git(
        ["fetch", "origin", "+refs/heads/results/*:refs/remotes/origin/results/*"],
        check=False,
    )
    if fetched.returncode != 0 and "couldn't find remote ref" not in fetched.stdout:
        raise RuntimeError(fetched.stdout.strip() or "git fetch results failed")
    listed = run_git(
        ["for-each-ref", "--format=%(refname)", "refs/remotes/origin/results"],
        check=False,
    )
    refs = [line.strip() for line in listed.stdout.splitlines() if line.strip()]
    return refs


def extract_shards(destination):
    prefix = "exp_dashboard/data/shards/"
    count = 0
    for ref in result_refs():
        listed = run_git(["ls-tree", "-r", "--name-only", ref, prefix], check=False)
        if listed.returncode != 0:
            continue
        for name in listed.stdout.splitlines():
            name = name.strip()
            if not name.endswith(".json") or not name.startswith(prefix):
                continue
            shown = subprocess.run(
                ["git", "show", "%s:%s" % (ref, name)],
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            if shown.returncode != 0:
                continue
            target = destination / name[len(prefix):]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(shown.stdout)
            count += 1
    return count


def refresh_results():
    temporary = Path(tempfile.mkdtemp(prefix="gatesteer-shards-"))
    try:
        count = extract_shards(temporary)
        subprocess.run(
            [
                "python3",
                str(SCRIPT_DIR / "collector.py"),
                "--build-dashboard",
                "--shards-dir",
                str(temporary),
            ],
            cwd=str(REPO_ROOT),
            check=True,
            text=True,
        )
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    return count


def load_results():
    if not BUNDLE_PATH.is_file():
        return {"summary": {"total_shards": 0, "machine_count": 0}, "machines": [], "shards": []}
    with open(BUNDLE_PATH, "r", encoding="utf-8") as handle:
        return json.load(handle)


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, content_type):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _json(self, code, payload):
        self._send(code, json.dumps(payload, ensure_ascii=False), "application/json; charset=utf-8")

    def do_GET(self):
        path = urlparse(self.path).path
        try:
            if path in ("/", "/index.html"):
                self._send(200, INDEX_PATH.read_text(encoding="utf-8"), "text/html; charset=utf-8")
            elif path == "/api/defaults":
                self._json(200, defaults())
            elif path == "/api/results":
                self._json(200, load_results())
            else:
                self._json(404, {"error": "not found"})
        except Exception as exc:
            self._json(500, {"error": str(exc)})

    def do_POST(self):
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            payload = {}
        try:
            if path == "/api/jobs":
                job = publish_job(payload if isinstance(payload, dict) else {})
                self._json(200, {"ok": True, "job": job})
            elif path == "/api/results/refresh":
                count = refresh_results()
                self._json(200, {"ok": True, "shard_count": count, "results": load_results()})
            else:
                self._json(404, {"error": "not found"})
        except Exception as exc:
            self._json(500, {"error": str(exc)})

    def log_message(self, fmt, *args):
        print("[web]", fmt % args, flush=True)


def main():
    os.chdir(REPO_ROOT)
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    url = "http://%s:%s/" % (HOST, PORT)
    print("GateSteer web service:", url, flush=True)
    webbrowser.open(url)
    server.serve_forever()


if __name__ == "__main__":
    main()
