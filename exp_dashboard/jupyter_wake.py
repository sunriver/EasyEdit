#!/usr/bin/env python3
"""Open a Jupyter terminal and start this machine's agent after a job is on main.

The token stays in machines.local.json and is never written to the repository.
"""

import base64
import json
import os
import re
import shlex
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.cookiejar import CookieJar
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = SCRIPT_DIR / "machines.local.json"
EVAL_ENV_KEY = "eval_env"
ALLOWED_EXTRA_ENV_KEYS = ("API_KEY", "BASE_URL", "EVAL_MODEL")
DEFAULT_EVAL_MODEL = "deepseek-flash"
MACHINE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
JOB_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,96}$")
REPO_PATH_RE = re.compile(r"^/[A-Za-z0-9._/-]{1,240}$")
READ_SECONDS = 45
WAKE_READ_SECONDS = 120
PROBE_READ_SECONDS = 20
STOP_READ_SECONDS = 25
ANALYSIS_READ_SECONDS = 90
GENERATION_PATH_RE = re.compile(
    r"^generation/([^/]+)/.+/([^/]+)/layer_([^/]+)_(?:multip_([^/]+)|gate)/all_generation_results_(.+)\.json$"
)
PROCESS_PATTERNS = (
    "[e]xp_dashboard/agent.py",
    "[r]un_steer_eval",
    "[s]teer_eval.sh",
    "[s]teer_eval.py",
)
PROCESS_NEEDLES = (
    "exp_dashboard/agent.py",
    "run_steer_eval",
    "steer_eval.sh",
    "steer_eval.py",
)
DEFAULT_TERMINAL = "1"
BACKUP_ROOT = SCRIPT_DIR / "result_backups"
WAKE_BUSY_SECONDS = 45
TERMINAL_LOCK = threading.Lock()
RECENT_WAKE = {}


def load_machines():
    if not CONFIG_PATH.is_file():
        return {}
    with open(CONFIG_PATH, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("machines.local.json must be an object")
    return data


def load_eval_env():
    try:
        data = load_machines()
    except (OSError, ValueError, json.JSONDecodeError):
        data = {}
    raw = data.get(EVAL_ENV_KEY)
    if not isinstance(raw, dict):
        raw = {}
    return {
        "API_KEY": str(raw.get("API_KEY") or "").strip(),
        "BASE_URL": str(raw.get("BASE_URL") or "").strip(),
        "EVAL_MODEL": str(raw.get("EVAL_MODEL") or DEFAULT_EVAL_MODEL).strip() or DEFAULT_EVAL_MODEL,
        "CURSOR_API_KEY": str(raw.get("CURSOR_API_KEY") or "").strip(),
    }


def save_eval_env(updates):
    try:
        data = load_machines()
    except (OSError, ValueError, json.JSONDecodeError):
        data = {}
    current = load_eval_env()
    changed = False
    if isinstance(updates, dict):
        for key in ALLOWED_EXTRA_ENV_KEYS:
            value = updates.get(key)
            if value is None:
                continue
            cleaned = str(value).strip()
            if not cleaned:
                continue
            if current.get(key) != cleaned:
                current[key] = cleaned
                changed = True
    if changed:
        data[EVAL_ENV_KEY] = current
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(CONFIG_PATH, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    return current


def load_cursor_api_key():
    return load_eval_env().get("CURSOR_API_KEY") or ""


def save_cursor_api_key(value):
    cleaned = str(value or "").strip()
    if not cleaned:
        return load_cursor_api_key()
    current = load_eval_env()
    if current.get("CURSOR_API_KEY") == cleaned:
        return cleaned
    try:
        data = load_machines()
    except (OSError, ValueError, json.JSONDecodeError):
        data = {}
    current["CURSOR_API_KEY"] = cleaned
    data[EVAL_ENV_KEY] = current
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_PATH, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return cleaned


def _sanitize_extra_env(extra_env):
    if not isinstance(extra_env, dict):
        return {}
    cleaned = {}
    for key in ALLOWED_EXTRA_ENV_KEYS:
        value = str(extra_env.get(key) or "").strip()
        if value:
            cleaned[key] = value
    return cleaned


def wake_machine(machine_id, job_id, extra_env=None):
    job_id = str(job_id or "").strip()
    if not JOB_ID_RE.match(job_id):
        return {"ok": False, "error": "任务编号包含不安全字符，未连接 Jupyter"}
    config, error = _prepare(machine_id)
    if error:
        return error
    safe_env = _sanitize_extra_env(extra_env)
    secrets = [config["token"], safe_env.get("API_KEY", "")]
    try:
        with TERMINAL_LOCK:
            result = _wake(
                config["base"],
                config["token"],
                config["repo_path"],
                machine_id,
                config["terminal"],
                config["conda_sh"],
                config["conda_env"],
                job_id,
                extra_env=safe_env,
            )
        if result.get("ok"):
            RECENT_WAKE[machine_id] = {"at": time.time(), "job_id": job_id}
        return result
    except Exception as exc:
        return {"ok": False, "error": _redact(str(exc), secrets)}


def parse_generation_path(path):
    normalized = str(path or "").replace("\\", "/").lstrip("./")
    index = normalized.find("generation/")
    if index > 0:
        normalized = normalized[index:]
    match = GENERATION_PATH_RE.match(normalized)
    if not match:
        return {"model": "", "method": "", "layer": "", "multiplier": "", "exp": ""}
    return {
        "model": match.group(1),
        "method": match.group(2),
        "layer": match.group(3),
        "multiplier": match.group(4) if match.group(4) is not None else "gate",
        "exp": match.group(5),
    }


def summarize_generations(machine_id):
    config, error = _prepare(machine_id)
    if error:
        payload = dict(error)
        payload["machine_id"] = machine_id
        payload["files"] = []
        return payload
    try:
        with TERMINAL_LOCK:
            busy = _busy_snapshot(machine_id)
            if busy:
                return {
                    "ok": False,
                    "machine_id": machine_id,
                    "files": [],
                    "error": "远程任务仍在运行，未读取生成结果",
                    "terminal": config["terminal"],
                }
            return _summarize(config, machine_id)
    except Exception as exc:
        return {
            "ok": False,
            "machine_id": machine_id,
            "files": [],
            "error": _redact(str(exc), config["token"]),
        }


def probe_machine(machine_id):
    config, error = _prepare(machine_id)
    if error:
        return error
    try:
        with TERMINAL_LOCK:
            busy = _busy_snapshot(machine_id)
            if busy:
                return _busy_probe_result(machine_id, busy, config["terminal"])
            return _probe(config, stop=False)
    except Exception as exc:
        return {"ok": False, "error": _redact(str(exc), config["token"])}


def stop_machine(machine_id):
    config, error = _prepare(machine_id)
    if error:
        return error
    try:
        with TERMINAL_LOCK:
            result = _probe(config, stop=True)
        if result.get("ok") and not result.get("running"):
            RECENT_WAKE.pop(machine_id, None)
        return result
    except Exception as exc:
        return {"ok": False, "error": _redact(str(exc), config["token"])}


def choose_terminal_name(names, preferred=""):
    preferred = DEFAULT_TERMINAL
    listed = [str(name) for name in names if str(name)]
    if preferred in listed or not listed:
        return preferred
    return preferred


def _job_terminal_name(opener, base, token, xsrf, names, preferred=""):
    listed = [str(item) for item in names if str(item)]
    if DEFAULT_TERMINAL in listed:
        return DEFAULT_TERMINAL
    if listed:
        raise RuntimeError("Jupyter 没有终端 1，未改用其他终端")
    created = _create_terminal(opener, base, token, xsrf)
    if created != DEFAULT_TERMINAL:
        raise RuntimeError("新建终端不是 1，未改用其他终端")
    return DEFAULT_TERMINAL


def _terminal_sort_key(name):
    if str(name).isdigit():
        return (0, int(name))
    return (1, str(name))


def _prepare(machine_id):
    try:
        machines = load_machines()
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return None, {"ok": False, "error": "无法读取本机 Jupyter 配置：%s" % exc}
    config = machines.get(machine_id)
    if not isinstance(config, dict):
        return None, {"ok": False, "error": "没有这台机器的 Jupyter 配置，未连接 Jupyter"}
    token = str(config.get("token") or "").strip()
    base = str(config.get("jupyter_base") or "").strip().rstrip("/")
    repo_path = str(config.get("repo_path") or "").strip()
    if not base.startswith("http://") and not base.startswith("https://"):
        return None, {"ok": False, "error": "jupyter_base 必须是 http 或 https 地址"}
    if not MACHINE_ID_RE.match(str(machine_id)) or not REPO_PATH_RE.match(repo_path):
        return None, {"ok": False, "error": "机器编号或仓库路径包含不安全字符，未连接 Jupyter"}
    terminal = DEFAULT_TERMINAL
    if not MACHINE_ID_RE.match(terminal):
        return None, {"ok": False, "error": "终端名称包含不安全字符，未连接 Jupyter"}
    conda_sh = str(config.get("conda_sh") or "").strip()
    conda_env = str(config.get("conda_env") or "").strip()
    if bool(conda_sh) != bool(conda_env):
        return None, {"ok": False, "error": "conda_sh 和 conda_env 需要同时配置，未连接 Jupyter"}
    if conda_sh and not REPO_PATH_RE.match(conda_sh):
        return None, {"ok": False, "error": "conda_sh 包含不安全字符，未连接 Jupyter"}
    if conda_env and not MACHINE_ID_RE.match(conda_env):
        return None, {"ok": False, "error": "conda_env 包含不安全字符，未连接 Jupyter"}
    return {
        "token": token,
        "base": base,
        "repo_path": repo_path,
        "terminal": terminal,
        "conda_sh": conda_sh,
        "conda_env": conda_env,
    }, None


def _wake(base, token, repo_path, machine_id, terminal="", conda_sh="", conda_env="", job_id="", extra_env=None):
    opener, jar, xsrf, names = _jupyter_session(base, token)
    name = _job_terminal_name(opener, base, token, xsrf, names, DEFAULT_TERMINAL)
    safe_env = _sanitize_extra_env(extra_env)
    secrets = [token, safe_env.get("API_KEY", "")]
    output = _send_terminal_command(
        base,
        token,
        name,
        _xsrf_value(jar),
        jar,
        _agent_command(repo_path, machine_id, conda_sh, conda_env, job_id, extra_env=safe_env),
        until=_wake_until(job_id),
        read_seconds=WAKE_READ_SECONDS,
    )
    redacted_output = _redact(output, secrets)
    compact = _redact(" ".join(redacted_output.split()), secrets)
    if compact:
        print("[wake] " + compact[-500:], flush=True)
    tail = _wake_tail(redacted_output)
    if _claim_seen(redacted_output, job_id):
        return {"ok": True, "detail": "远程已领取 %s，终端 %s" % (job_id, name), "terminal": name}
    if "gatesteer-pull-failed" in redacted_output:
        return {"ok": False, "error": "远程拉取 main 失败，未领取" + (("：" + tail) if tail else ""), "terminal": name}
    if ("job file not found: %s" % job_id) in redacted_output:
        return {"ok": False, "error": "远程没有看到这次任务文件，未领取" + (("：" + tail) if tail else ""), "terminal": name}
    if "no pending job" in redacted_output:
        return {"ok": False, "error": "远程没有待领取任务，未领取" + (("：" + tail) if tail else ""), "terminal": name}
    if _conda_failed(redacted_output):
        return {"ok": False, "error": tail or "conda 环境激活失败", "terminal": name}
    if "[agent] error" in redacted_output or "command failed" in redacted_output:
        return {"ok": False, "error": tail or "远程 agent 执行失败", "terminal": name}
    if "agent-already-running" in redacted_output:
        return {
            "ok": False,
            "error": "远程已有 agent 在运行，但没有领到这次任务" + (("：" + tail) if tail else ""),
            "terminal": name,
        }
    return {
        "ok": False,
        "error": "远程在 120 秒内没有领到这次任务" + (("：" + tail) if tail else ""),
        "terminal": name,
    }


def _probe(config, stop):
    opener, jar, xsrf, names = _jupyter_session(config["base"], config["token"])
    name = _job_terminal_name(opener, config["base"], config["token"], xsrf, names, config["terminal"])
    nonce = os.urandom(6).hex()
    command = _stop_command(nonce) if stop else _status_command(nonce)
    output = _send_terminal_command(
        config["base"],
        config["token"],
        name,
        _xsrf_value(jar),
        jar,
        command,
        until="gatesteer-end-" + nonce,
        read_seconds=STOP_READ_SECONDS if stop else ANALYSIS_READ_SECONDS,
        columns=400 if stop else 2000,
        interrupt=stop,
    )
    compact = " ".join(output.split())
    label = "stop" if stop else "probe"
    if compact:
        print("[%s] " % label + compact[-500:], flush=True)
    parsed = _interpret_probe(output, nonce, name)
    if stop and parsed.get("ok") and parsed.get("running"):
        parsed = dict(parsed)
        parsed["ok"] = False
        parsed["error"] = "终止后进程仍在运行，未下发"
    elif stop and parsed.get("ok") and not parsed.get("running"):
        parsed = dict(parsed)
        parsed["detail"] = "当前任务已停止"
    return parsed


def _jupyter_session(base, token):
    jar = CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    page = _request(opener, base + "/lab", token, method="GET")
    if page.status >= 400:
        raise RuntimeError("打开 Jupyter 页面失败，HTTP %s" % page.status)
    xsrf = _xsrf_value(jar)
    if not xsrf:
        raise RuntimeError("Jupyter 没有返回 _xsrf")
    listed = _request(opener, base + "/api/terminals", token, method="GET")
    if listed.status >= 400:
        raise RuntimeError("读取 Jupyter 终端列表失败，HTTP %s" % listed.status)
    return opener, jar, xsrf, _terminal_names(listed.body)


def _create_terminal(opener, base, token, xsrf):
    created = _request(
        opener,
        base + "/api/terminals",
        token,
        method="POST",
        body=b"{}",
        xsrf=xsrf,
    )
    if created.status >= 400:
        raise RuntimeError("创建 Jupyter 终端失败，HTTP %s" % created.status)
    info = json.loads(created.body.decode("utf-8") or "{}")
    name = str(info.get("name") or "")
    if not name:
        raise RuntimeError("Jupyter 没有返回终端名称")
    return name


def _iter_machine_shards(machine_id):
    root = BACKUP_ROOT / machine_id
    if not root.is_dir():
        return
    for path in root.rglob("*.json"):
        if path.name == "_state.json" or "task_outputs" in path.parts:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and (data.get("instance_id") or data.get("status") or data.get("eval_status")):
            yield data


def _busy_snapshot(machine_id):
    busy = []
    for shard in _iter_machine_shards(machine_id):
        status = str(shard.get("status") or "")
        eval_status = str(shard.get("eval_status") or "")
        if status == "running" or eval_status in ("pending", "running"):
            busy.append(shard)
    if busy:
        return busy
    recent = RECENT_WAKE.get(machine_id) or {}
    started = float(recent.get("at") or 0)
    if started and (time.time() - started) < WAKE_BUSY_SECONDS:
        return [{
            "instance_id": str(recent.get("job_id") or ""),
            "eval_request_id": str(recent.get("job_id") or ""),
            "status": "running",
            "eval_status": "running",
        }]
    return []


def _busy_probe_result(machine_id, busy, terminal):
    job_ids = []
    details = []
    processes = []
    for shard in busy:
        ident = str(shard.get("eval_request_id") or shard.get("instance_id") or "").strip()
        if ident and ident not in job_ids:
            job_ids.append(ident)
        if str(shard.get("eval_status") or "") in ("pending", "running"):
            details.append("远程正在评分：%s" % (shard.get("instance_id") or ident or machine_id))
        else:
            details.append("远程正在运行：%s" % (shard.get("instance_id") or ident or machine_id))
        command = str(shard.get("command") or "").strip() or ident or machine_id
        processes.append({
            "pid": "",
            "started_at": str(shard.get("started_at") or shard.get("updated_at") or ""),
            "command": command,
            "job_ids": [ident] if ident else [],
        })
    return {
        "ok": True,
        "running": True,
        "running_job_id": job_ids[0] if job_ids else "",
        "running_job_ids": job_ids,
        "detail": "\n".join(details) or "远程任务仍在运行",
        "processes": processes,
        "live_files": [],
        "terminal": terminal or DEFAULT_TERMINAL,
        "probe_skipped": True,
    }


def _summarize(config, machine_id):
    opener, jar, xsrf, names = _jupyter_session(config["base"], config["token"])
    name = _job_terminal_name(opener, config["base"], config["token"], xsrf, names, config["terminal"])
    nonce = os.urandom(6).hex()
    output = _send_terminal_command(
        config["base"],
        config["token"],
        name,
        _xsrf_value(jar),
        jar,
        _analysis_command(config["repo_path"], nonce),
        until="gatesteer-end-" + nonce,
        read_seconds=ANALYSIS_READ_SECONDS,
        columns=2000,
    )
    compact = " ".join(output.split())
    if compact:
        print("[analysis] " + compact[-500:], flush=True)
    rows = _interpret_analysis(output, nonce)
    if rows is None:
        return {
            "ok": False,
            "machine_id": machine_id,
            "files": [],
            "error": "读取生成结果未完成，未看到结束标记",
            "terminal": name,
        }
    return {
        "ok": True,
        "machine_id": machine_id,
        "files": [_generation_file(row) for row in rows],
        "terminal": name,
    }


def _analysis_command(repo_path, nonce):
    script = (
        "import base64, json, os\n"
        "roots = [\"generation\", \"examples/generation\"]\n"
        "rows = []\n"
        "seen = set()\n"
        "for root in roots:\n"
        "    if not os.path.isdir(root):\n"
        "        continue\n"
        "    for dirpath, dirnames, files in os.walk(root):\n"
        "        dirnames[:] = [item for item in dirnames if item != \".ipynb_checkpoints\"]\n"
        "        for name in sorted(files):\n"
        "            if not name.startswith(\"all_generation_results_\") or not name.endswith(\".json\"):\n"
        "                continue\n"
        "            path = os.path.join(dirpath, name)\n"
        "            concepts = []\n"
        "            error = \"\"\n"
        "            try:\n"
        "                handle = open(path, \"r\", encoding=\"utf-8\")\n"
        "                try:\n"
        "                    data = json.load(handle)\n"
        "                finally:\n"
        "                    handle.close()\n"
        "                if isinstance(data, list):\n"
        "                    for item in data:\n"
        "                        if isinstance(item, dict):\n"
        "                            concepts.append({\"concept_id\": item.get(\"concept_id\"), \"concept_name\": item.get(\"concept_name\")})\n"
        "            except Exception as exc:\n"
        "                error = str(exc)\n"
        "            rows.append({\"path\": path, \"concepts\": concepts, \"error\": error})\n"
        "raw = json.dumps(rows, ensure_ascii=False).encode(\"utf-8\")\n"
        "print(os.environ[\"GATESTEER_MARK_B\"])\n"
        "print(base64.b64encode(raw).decode(\"ascii\"))\n"
        "print(os.environ[\"GATESTEER_MARK_E\"])\n"
    )
    return (
        "_b=begin; _e=end; _n=%s; "
        "export GATESTEER_MARK_B=gatesteer-$_b-$_n; "
        "export GATESTEER_MARK_E=gatesteer-$_e-$_n; "
        "cd %s && python3 -c %s\n"
        % (shlex.quote(nonce), shlex.quote(repo_path), shlex.quote(script))
    )


def _interpret_analysis(output, nonce):
    begin = "gatesteer-begin-" + nonce
    end = "gatesteer-end-" + nonce
    start = output.rfind(begin)
    stop = output.rfind(end)
    if start < 0 or stop < 0 or stop < start:
        return None
    payload = re.sub(r"\s+", "", output[start + len(begin):stop])
    if not payload:
        return None
    try:
        data = json.loads(base64.b64decode(payload).decode("utf-8"))
    except (ValueError, json.JSONDecodeError):
        return None
    if not isinstance(data, list):
        return None
    return data


def _generation_file(row):
    if not isinstance(row, dict):
        return {
            "path": "",
            "model": "",
            "method": "",
            "layer": "",
            "multiplier": "",
            "exp": "",
            "concept_count": 0,
            "concepts": [],
            "error": "无法读取该结果文件",
        }
    path = str(row.get("path") or "")
    concepts = []
    for item in row.get("concepts") or []:
        if not isinstance(item, dict):
            continue
        concepts.append({
            "concept_id": item.get("concept_id"),
            "concept_name": item.get("concept_name") or "",
        })
    parsed = parse_generation_path(path)
    parsed.update({
        "path": path,
        "concept_count": len(concepts),
        "concepts": concepts,
        "error": str(row.get("error") or ""),
    })
    return parsed


def _status_command(nonce):
    return _scan_shell(nonce, include_files=True) + "\n"


def _stop_command(nonce):
    kills = " ; ".join("pkill -f %s || true" % shlex.quote(pattern) for pattern in PROCESS_PATTERNS)
    return kills + " ; sleep 2 ; " + _scan_shell(nonce, include_files=False) + "\n"


def _scan_shell(nonce, include_files=False):
    scans = " ; ".join("pgrep -f %s" % shlex.quote(pattern) for pattern in PROCESS_PATTERNS)
    files = _live_files_shell(nonce) if include_files else ""
    return (
        "_b=begin; _e=end; _i=idle; _n=%s; "
        "echo gatesteer-$_b-$_n; "
        "echo gatesteer-now-$(date +%%s); "
        "_pids=$( { %s; } 2>/dev/null | sort -u ); "
        "if [ -z \"$_pids\" ]; then echo gatesteer-$_i-$_n; "
        "else for _pid in $_pids; do ps -ww -o pid= -o etimes= -o args= -p \"$_pid\" 2>/dev/null; done; %s"
        "fi; "
        "echo gatesteer-$_e-$_n"
        % (shlex.quote(nonce), scans, files)
    )


def _live_files_shell(nonce):
    script = (
        "import base64, json, os\n"
        "roots = [\"generation\", \"examples/generation\"]\n"
        "rows = []\n"
        "def wanted(name):\n"
        "    if \"detial\" in name or \"detail\" in name:\n"
        "        return False\n"
        "    if name == \"all_generation_results.json\":\n"
        "        return True\n"
        "    if name.startswith(\"all_generation_results_\") and name.endswith(\".json\"):\n"
        "        return True\n"
        "    if name.startswith(\"tmp_generation_results_\") and name.endswith(\".json\"):\n"
        "        return True\n"
        "    return False\n"
        "def pred_present(pred):\n"
        "    if isinstance(pred, str):\n"
        "        return bool(pred.strip())\n"
        "    if isinstance(pred, list):\n"
        "        return any(isinstance(part, str) and part.strip() for part in pred)\n"
        "    return False\n"
        "def generated(item):\n"
        "    results = item.get(\"generated_results\")\n"
        "    if not isinstance(results, list):\n"
        "        return False\n"
        "    for row in results:\n"
        "        if isinstance(row, dict) and pred_present(row.get(\"pred\")):\n"
        "            return True\n"
        "    return False\n"
        "for root in roots:\n"
        "    if not os.path.isdir(root):\n"
        "        continue\n"
        "    for dirpath, dirnames, files in os.walk(root):\n"
        "        dirnames[:] = [item for item in dirnames if item != \".ipynb_checkpoints\"]\n"
        "        for name in sorted(files):\n"
        "            if not wanted(name):\n"
        "                continue\n"
        "            path = os.path.join(dirpath, name)\n"
        "            concepts = []\n"
        "            error = \"\"\n"
        "            try:\n"
        "                handle = open(path, \"r\", encoding=\"utf-8\")\n"
        "                try:\n"
        "                    data = json.load(handle)\n"
        "                finally:\n"
        "                    handle.close()\n"
        "                if isinstance(data, list):\n"
        "                    for item in data:\n"
        "                        if isinstance(item, dict) and item.get(\"concept_id\") not in (None, \"\"):\n"
        "                            label = item.get(\"concept_name\")\n"
        "                            concepts.append({\"concept_id\": item.get(\"concept_id\"), \"concept_name\": label if isinstance(label, str) else \"\", \"generated\": generated(item)})\n"
        "            except Exception as exc:\n"
        "                error = str(exc)\n"
        "            rows.append({\"path\": path, \"mtime\": int(os.path.getmtime(path)), \"concepts\": concepts, \"error\": error})\n"
        "raw = json.dumps(rows, ensure_ascii=False).encode(\"utf-8\")\n"
        "print(base64.b64encode(raw).decode(\"ascii\"))\n"
    )
    return (
        "echo gatesteer-files-begin-%s; "
        "python3 -c %s; "
        "echo gatesteer-files-end-%s; "
        % (shlex.quote(nonce), shlex.quote(script), shlex.quote(nonce))
    )


def _interpret_probe(output, nonce, terminal):
    begin = "gatesteer-begin-" + nonce
    end = "gatesteer-end-" + nonce
    idle = "gatesteer-idle-" + nonce
    start = output.rfind(begin)
    stop = output.rfind(end)
    if start < 0 or stop < 0 or stop < start:
        return {"ok": False, "error": "探测未完成，未看到结束标记", "terminal": terminal}
    body = output[start + len(begin):stop]
    now_match = re.search(r"gatesteer-now-(\d+)", body)
    now = int(now_match.group(1)) if now_match else 0
    processes = []
    seen = set()
    for raw_line in body.splitlines():
        compact = " ".join(raw_line.split())
        if not compact or compact == idle or compact.startswith("gatesteer-"):
            continue
        parsed = _process_row(compact, now)
        if parsed is None:
            continue
        if parsed["pid"] in seen:
            continue
        seen.add(parsed["pid"])
        processes.append(parsed)
    job_ids = []
    for item in processes:
        for job_id in item["job_ids"]:
            if job_id not in job_ids:
                job_ids.append(job_id)
    detail = "\n".join(item["command"] for item in processes)[:500]
    if processes:
        return {
            "ok": True,
            "running": True,
            "running_job_id": job_ids[0] if job_ids else "",
            "running_job_ids": job_ids,
            "detail": detail,
            "processes": processes,
            "live_files": _live_files_from_probe(body, nonce),
            "terminal": terminal,
        }
    if idle in body:
        return {
            "ok": True,
            "running": False,
            "running_job_id": "",
            "running_job_ids": [],
            "detail": "远程已停止",
            "processes": [],
            "live_files": [],
            "terminal": terminal,
        }
    return {"ok": False, "error": "探测结果无法判断，未下发", "terminal": terminal}


def _process_row(line, now):
    match = re.match(r"^(\d+)\s+(\d+)\s+(\S.*)$", line)
    if not match or not _is_process_line(match.group(1) + " " + match.group(3)):
        return None
    pid = match.group(1)
    elapsed = int(match.group(2))
    command = match.group(3)
    started = ""
    if now and elapsed >= 0 and now >= elapsed:
        started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now - elapsed))
    return {
        "pid": pid,
        "started_at": started,
        "command": command,
        "job_ids": _running_job_ids(command),
    }


def _live_files_from_probe(body, nonce):
    begin = "gatesteer-files-begin-" + nonce
    end = "gatesteer-files-end-" + nonce
    start = body.rfind(begin)
    stop = body.rfind(end)
    if start < 0 or stop < 0 or stop < start:
        return []
    payload = re.sub(r"\s+", "", body[start + len(begin):stop])
    if not payload:
        return []
    try:
        data = json.loads(base64.b64decode(payload).decode("utf-8"))
    except (ValueError, json.JSONDecodeError):
        return []
    if not isinstance(data, list):
        return []
    files = []
    for row in data:
        parsed = _live_generation_file(row)
        if parsed:
            files.append(parsed)
    return files


def _live_generation_file(row):
    if not isinstance(row, dict):
        return None
    path = str(row.get("path") or "").replace("\\", "/")
    if not path or path.startswith("/") or ".." in path.split("/"):
        return None
    concepts = []
    for item in row.get("concepts") or []:
        if not isinstance(item, dict) or item.get("concept_id") in (None, ""):
            continue
        name = item.get("concept_name")
        concepts.append({
            "concept_id": item.get("concept_id"),
            "concept_name": name if isinstance(name, str) else "",
            "generated": bool(item.get("generated")),
        })
    model, method, layer, multiplier, exp = _describe_live_path(path)
    try:
        mtime = int(row.get("mtime") or 0)
    except (TypeError, ValueError):
        mtime = 0
    return {
        "path": path,
        "model": model,
        "method": method,
        "layer": layer,
        "multiplier": multiplier,
        "exp": exp,
        "mtime": mtime,
        "concept_count": len(concepts),
        "concepts": concepts,
        "error": str(row.get("error") or ""),
    }


def _describe_live_path(path):
    normalized = str(path or "").replace("\\", "/").lstrip("./")
    index = normalized.find("generation/")
    if index > 0:
        normalized = normalized[index:]
    model_match = re.search(r"generation/([^/]+)/", normalized)
    place_match = re.search(r"/([^/]+)/layer_([^/]+)_multip_([^/]+)/", normalized)
    gate_match = None if place_match else re.search(r"/([^/]+)/layer_([^/]+)_gate/", normalized)
    name = normalized.rsplit("/", 1)[-1]
    model = model_match.group(1) if model_match else ""
    method = place_match.group(1) if place_match else (gate_match.group(1) if gate_match else "")
    layer = place_match.group(2) if place_match else (gate_match.group(2) if gate_match else "")
    multiplier = place_match.group(3) if place_match else ("gate" if gate_match else "")
    if "detial" in name or "detail" in name:
        exp = "detail"
    elif name == "all_generation_results.json":
        exp = "test"
    elif name.startswith("all_generation_results_") and name.endswith(".json"):
        suffix = name[len("all_generation_results_"):-len(".json")]
        if suffix == "valid" or suffix.endswith("_valid"):
            exp = "valid"
        elif suffix in ("test", "generation") or suffix.endswith("_test") or suffix.endswith("_generation"):
            exp = "test"
        else:
            exp = suffix
    elif name.startswith("tmp_generation_results_") and name.endswith(".json"):
        suffix = name[len("tmp_generation_results_"):-len(".json")]
        exp = "valid" if suffix == "valid" or suffix.endswith("_valid") else "test"
    else:
        exp = ""
    return model, method, layer, multiplier, exp


def _running_job_ids(text):
    found = []
    for match in re.finditer(r"--job-id(?:=|\s+)([A-Za-z0-9._-]{1,96})", text or ""):
        job_id = match.group(1)
        if JOB_ID_RE.match(job_id) and job_id not in found:
            found.append(job_id)
    return found


def _running_job_id(text):
    found = _running_job_ids(text)
    return found[0] if found else ""


def _is_process_line(line):
    if not re.match(r"^\d+\s+\S", line):
        return False
    if "[e]xp_dashboard" in line or "[r]un_steer_eval" in line or "[s]teer_eval" in line:
        return False
    return any(needle in line for needle in PROCESS_NEEDLES)


def _terminal_names(body):
    try:
        items = json.loads(body.decode("utf-8") or "[]")
    except json.JSONDecodeError:
        return []
    names = []
    if isinstance(items, list):
        for item in items:
            if isinstance(item, dict) and item.get("name"):
                names.append(str(item["name"]))
    return names


def _conda_failed(output):
    markers = (
        "EnvironmentNameNotFound",
        "Could not find conda environment",
        "CommandNotFoundError",
        "Not a conda environment",
    )
    if any(marker in output for marker in markers):
        return True
    return "activate" in output and "No such file or directory" in output and "[agent]" not in output


def _agent_command(repo_path, machine_id, conda_sh="", conda_env="", job_id="", extra_env=None):
    activate = ""
    if conda_sh and conda_env:
        activate = "source %s %s && " % (shlex.quote(conda_sh), shlex.quote(conda_env))
    exports = ["GATESTEER_MACHINE_ID=%s" % shlex.quote(machine_id)]
    safe_env = _sanitize_extra_env(extra_env)
    for key in ALLOWED_EXTRA_ENV_KEYS:
        if key in safe_env:
            exports.append("%s=%s" % (key, shlex.quote(safe_env[key])))
    # Split printed markers so the terminal echo of this command cannot look like a result.
    return (
        "%scd %s && if pgrep -f '[e]xp_dashboard/agent.py' >/dev/null; then "
        "echo agent-already-''running; else "
        "if git pull --ff-only origin main || git pull --rebase --autostash origin main; then "
        "export %s && python3 exp_dashboard/agent.py --once --job-id %s; "
        "else echo gatesteer-pull-''failed; fi; fi\n"
        % (activate, shlex.quote(repo_path), " ".join(exports), shlex.quote(job_id))
    )


def _claim_seen(output, job_id):
    text = str(output or "")
    token = str(job_id or "")
    if not token:
        return False
    return (
        "[agent] claimed eval %s" % token in text
        or "[agent] claimed %s" % token in text
    )


def _wake_until(job_id):
    token = str(job_id or "")
    return (
        "[agent] claimed eval %s" % token,
        "[agent] claimed %s" % token,
        "gatesteer-pull-failed",
        "job file not found: %s" % token,
        "no pending job",
        "[agent] error",
        "command failed",
        "EnvironmentNameNotFound",
        "Could not find conda environment",
    )


def _wake_tail(output):
    lines = [line.strip() for line in str(output or "").splitlines() if line.strip()]
    if not lines:
        return ""
    return lines[-1][:240]


def _request(opener, url, token, method, body=None, xsrf=""):
    headers = {}
    if token:
        separator = "&" if "?" in url else "?"
        url = url + separator + urllib.parse.urlencode({"token": token})
        headers["Authorization"] = "token " + token
    if body is not None:
        headers["Content-Type"] = "application/json"
    if xsrf:
        headers["X-XSRFToken"] = xsrf
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with opener.open(request, timeout=20) as response:
            return _HttpResult(response.status, response.read())
    except urllib.error.HTTPError as exc:
        payload = exc.read()
        return _HttpResult(exc.code, payload)


class _HttpResult(object):
    def __init__(self, status, body):
        self.status = status
        self.body = body or b""


def _xsrf_value(jar):
    for cookie in jar:
        if cookie.name == "_xsrf":
            return urllib.parse.unquote(cookie.value)
    return ""


def _cookie_header(jar):
    parts = ["%s=%s" % (cookie.name, cookie.value) for cookie in jar]
    return "; ".join(parts)


def _send_terminal_command(base, token, name, xsrf, jar, command, until=None, read_seconds=None, columns=80, interrupt=False):
    parsed = urllib.parse.urlparse(base)
    if parsed.scheme not in ("http", "https"):
        raise RuntimeError("jupyter_base 必须是 http 或 https 地址")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    prefix = parsed.path.rstrip("/")
    path = "%s/terminals/websocket/%s" % (prefix, urllib.parse.quote(name))
    headers = []
    if token:
        path += "?" + urllib.parse.urlencode({"token": token})
        headers.append("Authorization: token %s" % token)
    cookie_header = _cookie_header(jar)
    if cookie_header:
        headers.append("Cookie: " + cookie_header)
    if xsrf:
        headers.append("X-XSRFToken: " + xsrf)
    sock = _SocketBuffer(_open_socket(parsed.hostname, port, parsed.scheme == "https"))
    try:
        _upgrade(sock, parsed.hostname, port, path, headers)
        _send_text(sock, json.dumps(["set_size", 24, columns]))
        if interrupt:
            _send_text(sock, json.dumps(["stdin", "\x03"]))
            time.sleep(0.8)
        _send_text(sock, json.dumps(["stdin", command]))
        sock.settimeout(2)
        output = []
        deadline = time.monotonic() + (READ_SECONDS if read_seconds is None else read_seconds)
        while time.monotonic() < deadline:
            try:
                text = _read_text(sock)
            except socket.timeout:
                continue
            if text is None:
                break
            output.append(text)
            if _command_finished("".join(output), until):
                break
        return "".join(output)
    finally:
        try:
            sock.close()
        except OSError:
            pass


def _command_finished(joined, until):
    if until is None:
        return (
            "agent-already-running" in joined
            or "[agent] error" in joined
            or "command failed" in joined
            or "published " in joined
            or "no pending job" in joined
        )
    if isinstance(until, (list, tuple)):
        return any(marker in joined for marker in until)
    return until in joined


def _open_socket(host, port, use_tls):
    raw = socket.create_connection((host, port), timeout=20)
    if not use_tls:
        return raw
    import ssl

    context = ssl.create_default_context()
    return context.wrap_socket(raw, server_hostname=host)


class _SocketBuffer(object):
    def __init__(self, sock):
        self.sock = sock
        self.buffer = b""

    def recv_exact(self, size):
        while len(self.buffer) < size:
            chunk = self.sock.recv(max(4096, size - len(self.buffer)))
            if not chunk:
                return None
            self.buffer += chunk
        data = self.buffer[:size]
        self.buffer = self.buffer[size:]
        return data

    def sendall(self, data):
        self.sock.sendall(data)

    def settimeout(self, seconds):
        self.sock.settimeout(seconds)

    def close(self):
        self.sock.close()


def _upgrade(sock, host, port, path, extra_headers):
    key = base64.b64encode(os.urandom(16)).decode("ascii")
    host_header = host if port in (80, 443) else "%s:%s" % (host, port)
    lines = [
        "GET %s HTTP/1.1" % path,
        "Host: %s" % host_header,
        "Upgrade: websocket",
        "Connection: Upgrade",
        "Sec-WebSocket-Key: %s" % key,
        "Sec-WebSocket-Version: 13",
    ]
    lines.extend(extra_headers)
    sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("ascii"))
    response = b""
    while b"\r\n\r\n" not in response:
        chunk = sock.sock.recv(4096)
        if not chunk:
            break
        response += chunk
        if len(response) > 65536:
            break
    head, _, rest = response.partition(b"\r\n\r\n")
    status = head.split(b"\r\n", 1)[0]
    if b" 101 " not in status:
        raise RuntimeError("Jupyter websocket 握手失败：%s" % status.decode("ascii", "replace"))
    sock.buffer = rest + sock.buffer


def _send_text(sock, text):
    payload = text.encode("utf-8")
    header = bytearray([0x81])
    length = len(payload)
    if length < 126:
        header.append(0x80 | length)
    elif length < 65536:
        header.append(0x80 | 126)
        header.extend(length.to_bytes(2, "big"))
    else:
        header.append(0x80 | 127)
        header.extend(length.to_bytes(8, "big"))
    mask = os.urandom(4)
    header.extend(mask)
    masked = bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))
    sock.sendall(bytes(header) + masked)


def _read_text(sock):
    while True:
        opcode, payload = _read_frame(sock)
        if opcode is None:
            return None
        if opcode == 0x8:
            return None
        if opcode == 0x9:
            _send_control(sock, 0xA, payload)
            continue
        if opcode != 0x1:
            continue
        message = payload.decode("utf-8", "replace")
        try:
            parsed = json.loads(message)
        except json.JSONDecodeError:
            return message
        if isinstance(parsed, list) and len(parsed) >= 2 and parsed[0] == "stdout":
            return str(parsed[1])
        return message


def _read_frame(sock):
    header = sock.recv_exact(2)
    if header is None:
        return None, None
    opcode = header[0] & 0x0F
    masked = header[1] & 0x80
    length = header[1] & 0x7F
    if length == 126:
        raw = sock.recv_exact(2)
        if raw is None:
            return None, None
        length = int.from_bytes(raw, "big")
    elif length == 127:
        raw = sock.recv_exact(8)
        if raw is None:
            return None, None
        length = int.from_bytes(raw, "big")
    mask = b""
    if masked:
        mask = sock.recv_exact(4)
        if mask is None:
            return None, None
    payload = sock.recv_exact(length) if length else b""
    if payload is None:
        return None, None
    if masked:
        payload = bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))
    return opcode, payload


def _send_control(sock, opcode, payload):
    if len(payload) > 125:
        payload = payload[:125]
    header = bytearray([0x80 | opcode, 0x80 | len(payload)])
    mask = os.urandom(4)
    header.extend(mask)
    masked = bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))
    sock.sendall(bytes(header) + masked)


def _redact(text, token):
    secrets = token if isinstance(token, (list, tuple, set)) else [token]
    for secret in secrets:
        if secret:
            text = text.replace(str(secret), "***")
    return re.sub(
        r"API_KEY=.*?(?=\s+BASE_URL=|\s+EVAL_MODEL=|\s+&&|$)",
        "API_KEY=***",
        text,
        flags=re.S,
    )
