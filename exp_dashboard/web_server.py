#!/usr/bin/env python3
"""Local web service for dispatching jobs and viewing every machine's results.

The page talks only to this process. Git fetch, commit, and push stay here.
"""

import json
import math
import os
import random
import re
import subprocess
import sys
import threading
import uuid
import webbrowser
import yaml
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from jupyter_wake import (
    EVAL_ENV_KEY,
    JOB_ID_RE,
    MACHINE_ID_RE,
    load_cursor_api_key,
    load_eval_env,
    load_machines,
    probe_machine,
    save_cursor_api_key,
    save_eval_env,
    stop_machine,
    wake_machine,
)
import local_cursor_eval
JOBS_DIR = SCRIPT_DIR / "data" / "jobs" / "pending"
EVAL_PENDING_DIR = SCRIPT_DIR / "data" / "jobs" / "eval_pending"
JOB_CONFIG_ROOT = SCRIPT_DIR / "data" / "jobs" / "configs"
TEST_GENERATION_NAMES = (
    "all_generation_results.json",
    "all_generation_results_generation.json",
    "all_generation_results_test.json",
)
HPARAM_ROOT = REPO_ROOT / "hparams" / "Steer" / "experiment_hparams" / "steer_eval"
HPARAM_METHODS = ("vanilla", "prompt", "caa", "reps", "gate_steer")
HPARAM_FILE_RE = re.compile(r"^(generate|apply)_(vanilla|prompt|caa|reps|gate_steer)\.yaml$")
EVAL_DATASETS = ("language_features", "personality", "sentiment")
EVAL_LEVELS = ("L1", "L2", "L3")
EVAL_DATASET_RE = re.compile(r"SteerEval/(language_features|personality|sentiment)(?:/|$)")
EVAL_LEVEL_RE = re.compile(r"^L([123])", re.IGNORECASE)
MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")
BACKUP_ROOT = SCRIPT_DIR / "result_backups"
SHARD_PREFIX = "exp_dashboard/data/shards/"
TASK_OUTPUT_PREFIX = "exp_dashboard/data/task_outputs/"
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


def new_job_id(machine_id, kind):
    raw = "%s_%s_%s_%s" % (kind or "job", machine_id or "machine", utc_stamp(), uuid.uuid4().hex[:6])
    safe_id = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in raw).strip("-._")[:96]
    return safe_id or ("job_%s_%s" % (utc_stamp(), uuid.uuid4().hex[:6]))


def _bool_flag(value, default):
    if value is None or value == "":
        return "true" if default else "false"
    if isinstance(value, bool):
        return "true" if value else "false"
    lowered = str(value).strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return "true"
    if lowered in ("0", "false", "no", "off"):
        return "false"
    return "true" if default else "false"


def defaults():
    eval_env = load_eval_env()
    cli_status = local_cursor_eval.cursor_cli_status()
    return {
        "machine_id": "develop-41-t4",
        "kind": "ping",
        "command": "cd examples && ./run_steer_eval_caa.sh",
        "model": "gemma-2-2b-it",
        "layer": 20,
        "dataset": "SteerEval/personality",
        "method": "caa",
        "multiplier": 1,
        "stage": "ping",
        "task_key": "ping",
        "generate_response": "true",
        "evaluate": "false",
        "eval_base_url": eval_env.get("BASE_URL") or "",
        "eval_model": eval_env.get("EVAL_MODEL") or "deepseek-flash",
        "eval_api_key_set": bool(eval_env.get("API_KEY")),
        "cursor_api_key_set": bool(load_cursor_api_key()),
        "cursor_cli_ready": bool(cli_status.get("ready")),
        "cursor_logged_in": bool(cli_status.get("logged_in")),
        "status": "pending",
    }


class JobNotPublished(Exception):
    def __init__(self, code, payload):
        super(JobNotPublished, self).__init__(payload.get("error") or "job not published")
        self.code = code
        self.payload = payload


def _clean_eval_dirs(raw):
    if raw is None or raw == "":
        return []
    if not isinstance(raw, (list, tuple)):
        raise JobNotPublished(400, {"ok": False, "error": "待评分目录格式必须是数组，未下发"})
    cleaned = []
    seen = set()
    for item in raw:
        if not isinstance(item, str):
            raise JobNotPublished(400, {"ok": False, "error": "待评分目录路径不合法，未下发"})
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
            raise JobNotPublished(400, {"ok": False, "error": "待评分目录包含不安全路径（%s），未下发" % path})
        if path not in seen:
            seen.add(path)
            cleaned.append(path)
    return cleaned


def hparam_templates(model, method):
    model_name = str(model or "").strip()
    method_name = str(method or "").strip()
    if method_name not in HPARAM_METHODS or not MODEL_NAME_RE.match(model_name):
        raise JobNotPublished(400, {"ok": False, "error": "模型名或方法名不合法"})
    root = HPARAM_ROOT.resolve()
    folder = (root / model_name / method_name).resolve()
    if root not in folder.parents:
        raise JobNotPublished(400, {"ok": False, "error": "模型名或方法名不合法"})
    generate_path = folder / ("generate_%s.yaml" % method_name)
    apply_path = folder / ("apply_%s.yaml" % method_name)
    if not generate_path.is_file() or not apply_path.is_file():
        raise JobNotPublished(404, {"ok": False, "error": "没有这套模型和方法的配置模板"})
    return {
        "model": model_name,
        "method": method_name,
        "generate_name": generate_path.name,
        "apply_name": apply_path.name,
        "generate": generate_path.read_text(encoding="utf-8"),
        "apply": apply_path.read_text(encoding="utf-8"),
    }


def job_hparams(job_id):
    job_id = str(job_id or "").strip()
    if not JOB_ID_RE.match(job_id):
        raise JobNotPublished(400, {"ok": False, "error": "任务编号不合法"})
    root = JOB_CONFIG_ROOT.resolve()
    folder = (root / job_id).resolve()
    if folder == root or root not in folder.parents:
        raise JobNotPublished(400, {"ok": False, "error": "任务编号不合法"})
    if not folder.is_dir():
        raise JobNotPublished(404, {"ok": False, "error": "本机没有这份配置"})
    payload = {
        "ok": True,
        "job_id": job_id,
        "generate_name": "",
        "apply_name": "",
        "generate": "",
        "apply": "",
    }
    for path in sorted(folder.iterdir()):
        if not path.is_file() or not HPARAM_FILE_RE.match(path.name):
            continue
        resolved = path.resolve()
        if resolved.parent != folder:
            continue
        text = path.read_text(encoding="utf-8")
        if path.name.startswith("generate_"):
            payload["generate_name"] = path.name
            payload["generate"] = text
        elif path.name.startswith("apply_"):
            payload["apply_name"] = path.name
            payload["apply"] = text
    if not payload["generate"] and not payload["apply"]:
        raise JobNotPublished(404, {"ok": False, "error": "本机没有这份配置"})
    return payload


def clean_hparam_text(raw, method, label):
    if not isinstance(raw, str):
        raise JobNotPublished(400, {"ok": False, "error": "请带上本次任务的%s配置" % label})
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    if "\0" in text or len(text) > 200000:
        raise JobNotPublished(400, {"ok": False, "error": "%s配置无法保存" % label})
    try:
        parsed = yaml.safe_load(text)
    except yaml.YAMLError:
        raise JobNotPublished(400, {"ok": False, "error": "%s配置不是合法的 yaml" % label})
    if parsed is None:
        return text
    if not isinstance(parsed, dict):
        raise JobNotPublished(400, {"ok": False, "error": "%s配置需要是一份 yaml 文件" % label})
    alg_name = parsed.get("alg_name")
    if alg_name not in (None, "") and str(alg_name) != method:
        raise JobNotPublished(400, {"ok": False, "error": "%s配置的 alg_name 必须是 %s" % (label, method)})
    if text and not text.endswith("\n"):
        text += "\n"
    return text


def method_from_command(command):
    text = str(command or "")
    if "precompute_trust_region.py" in text:
        return "precompute_tr"
    for name, method in (
        ("run_steer_eval_vanilla.sh", "vanilla"),
        ("run_steer_eval_prompt.sh", "prompt"),
        ("run_steer_eval_reps.sh", "reps"),
        ("run_steer_eval_caa.sh", "caa"),
        ("run_steer_eval_gate_steer.sh", "gate_steer"),
    ):
        if name in text:
            return method
    return ""


def _positive_int(value, label, upper):
    try:
        if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
            raise ValueError("not an integer")
        number = int(value)
    except (TypeError, ValueError):
        raise JobNotPublished(400, {"ok": False, "error": "%s必须是正整数，未下发" % label})
    if number < 1 or number > upper:
        raise JobNotPublished(400, {"ok": False, "error": "%s必须在 1 到 %s 之间，未下发" % (label, upper)})
    return number


def trust_region_command(payload):
    model_path = str(payload.get("model_path") or "").strip()
    if not re.fullmatch(r"\.\./hf_models/[A-Za-z0-9][A-Za-z0-9._-]{0,80}", model_path):
        raise JobNotPublished(400, {"ok": False, "error": "模型目录必须是 ../hf_models/ 下的名称，未下发"})
    dtype = str(payload.get("dtype") or "").strip()
    if dtype not in ("float16", "bfloat16", "float32"):
        raise JobNotPublished(400, {"ok": False, "error": "精度只能是 float16、bfloat16 或 float32，未下发"})
    layer = _positive_int(payload.get("layer"), "层", 64)
    rank = _positive_int(payload.get("rank"), "秩", 128)
    num_prompts = _positive_int(payload.get("num_prompts"), "问题条数", 600)
    max_new_tokens = _positive_int(payload.get("max_new_tokens"), "每条新 token 数", 128)
    prompts_dir = str(payload.get("prompts_dir") or "").strip()
    if prompts_dir != "data/SteerEval":
        raise JobNotPublished(400, {"ok": False, "error": "训练问题目录只能是 data/SteerEval，未下发"})
    quantiles = []
    for piece in str(payload.get("quantiles") or "").split():
        try:
            number = float(piece)
        except ValueError:
            raise JobNotPublished(400, {"ok": False, "error": "分位数必须是 0 到 1 之间的小数，未下发"})
        if not 0 < number <= 1:
            raise JobNotPublished(400, {"ok": False, "error": "分位数必须是 0 到 1 之间的小数，未下发"})
        quantiles.append("%.2f" % number)
    if not quantiles:
        raise JobNotPublished(400, {"ok": False, "error": "至少填写一个分位数，未下发"})
    model_name = model_path.rsplit("/", 1)[-1]
    out_path = str(payload.get("out_path") or "").strip()
    expected_out = "vectors/%s/trust_region_layer_%s.pt" % (model_name, layer)
    if out_path != expected_out:
        raise JobNotPublished(400, {"ok": False, "error": "输出必须是 %s，未下发" % expected_out})
    command = (
        "cd examples && python precompute_trust_region.py"
        " --model %s --dtype %s --layer %s --rank %s --quantiles %s"
        " --prompts_dir %s --num_prompts %s --max_new_tokens %s --out_path %s"
    ) % (model_path, dtype, layer, rank, " ".join(quantiles), prompts_dir, num_prompts, max_new_tokens, out_path)
    return {
        "command": command,
        "model": model_name,
        "layer": layer,
        "dataset": "SteerEval",
        "kind": "trust_region",
        "stage": "stage0",
        "task_key": "stage0__trust_region_2b",
    }


def is_rq3_blob(name):
    return Path(str(name or "")).name == "rq3_decode_log.json"


def backup_job_root(machine_id, job_id):
    return BACKUP_ROOT / machine_id / "task_outputs" / job_id


def eval_dirs_for_backup_job(machine_id, job_id):
    root = backup_job_root(machine_id, job_id)
    found = []
    seen = set()
    if not root.is_dir():
        return found
    for path in sorted(root.rglob("*.json")):
        if ".ipynb_checkpoints" in path.parts or path.name not in TEST_GENERATION_NAMES:
            continue
        relative = path.parent.relative_to(root).as_posix()
        if not relative or relative in seen:
            continue
        seen.add(relative)
        found.append(relative)
    return found


def dataset_from_eval_path(path):
    match = EVAL_DATASET_RE.search(str(path or "").replace("\\", "/"))
    return match.group(1) if match else ""


def concept_eval_level(concept_id):
    match = EVAL_LEVEL_RE.match(str(concept_id or ""))
    return ("L" + match.group(1)) if match else ""


def existing_eval_choices(machine_id, job_id):
    root = backup_job_root(machine_id, job_id)
    datasets = []
    levels_by_dataset = {key: [] for key in EVAL_DATASETS}
    if not root.is_dir():
        return {"datasets": [], "levels": [], "levels_by_dataset": levels_by_dataset}
    for path in sorted(root.rglob("*.json")):
        if ".ipynb_checkpoints" in path.parts or path.name not in TEST_GENERATION_NAMES:
            continue
        relative = path.relative_to(root).as_posix()
        dataset = dataset_from_eval_path(relative)
        if dataset not in EVAL_DATASETS:
            continue
        concepts, _error = concept_ids(path, "test")
        found_levels = []
        for concept in concepts:
            if not concept.get("generated"):
                continue
            level = concept_eval_level(concept.get("concept_id"))
            if level and level not in found_levels:
                found_levels.append(level)
        if not found_levels:
            continue
        if dataset not in datasets:
            datasets.append(dataset)
        for level in found_levels:
            if level not in levels_by_dataset[dataset]:
                levels_by_dataset[dataset].append(level)
    datasets = [key for key in EVAL_DATASETS if key in datasets]
    for key in EVAL_DATASETS:
        levels_by_dataset[key] = [level for level in EVAL_LEVELS if level in levels_by_dataset[key]]
    levels = []
    for dataset in datasets:
        for level in levels_by_dataset[dataset]:
            if level not in levels:
                levels.append(level)
    return {
        "datasets": datasets,
        "levels": [level for level in EVAL_LEVELS if level in levels],
        "levels_by_dataset": levels_by_dataset,
    }


def _clean_eval_tokens(raw, allowed, label):
    if raw is None:
        return list(allowed)
    if isinstance(raw, str):
        raw = [part for part in re.split(r"[,:\s]+", raw) if part]
    if not isinstance(raw, (list, tuple)):
        raise JobNotPublished(400, {"ok": False, "error": "%s格式必须是数组，未下发" % label})
    cleaned = []
    for item in raw:
        token = str(item or "").strip()
        if label == "层级":
            token = token.upper()
        if not token:
            continue
        if token not in allowed:
            raise JobNotPublished(400, {"ok": False, "error": "%s不在当前任务已有范围内：%s" % (label, token)})
        if token not in cleaned:
            cleaned.append(token)
    if not cleaned:
        raise JobNotPublished(400, {"ok": False, "error": "请至少选择一个已存在的%s，未下发" % label})
    return cleaned


def resolve_eval_selection(machine_id, job_id, payload):
    choices = existing_eval_choices(machine_id, job_id)
    if not choices["datasets"] or not choices["levels"]:
        raise JobNotPublished(400, {"ok": False, "error": "原任务没有已归档的测试集生成文件，未下发"})
    datasets = _clean_eval_tokens(payload.get("eval_datasets"), choices["datasets"], "数据集")
    allowed_levels = []
    for dataset in datasets:
        for level in choices["levels_by_dataset"].get(dataset) or []:
            if level not in allowed_levels:
                allowed_levels.append(level)
    allowed_levels = [level for level in EVAL_LEVELS if level in allowed_levels]
    levels = _clean_eval_tokens(payload.get("eval_levels"), allowed_levels, "层级")
    return datasets, levels


def filter_eval_dirs_by_datasets(eval_dirs, datasets):
    selected = set(datasets or [])
    return [path for path in eval_dirs if dataset_from_eval_path(path) in selected]


def shard_for_job(machine_id, job_id):
    bundle = load_results()
    for shard in bundle.get("shards") or []:
        if str(shard.get("machine_id") or "") != machine_id:
            continue
        ident = str(shard.get("instance_id") or shard.get("task_key") or "")
        if ident == job_id:
            return shard
    return None


def origin_agent_supports_inplace_eval():
    fetched = run_git(["fetch", "origin", "main"], check=False)
    if fetched.returncode != 0:
        raise JobNotPublished(502, {
            "ok": False,
            "error": "无法确认 origin/main 上的 agent.py，未下发",
        })
    shown = run_git(["show", "origin/main:exp_dashboard/agent.py"], check=False)
    utils = run_git(["show", "origin/main:steer/utils/steer_eval_utils.py"], check=False)
    return (
        shown.returncode == 0
        and "eval_inplace" in shown.stdout
        and "GATESTEER_EVAL_LEVELS" in shown.stdout
        and utils.returncode == 0
        and "GATESTEER_EVAL_LEVELS" in utils.stdout
    )


def publish_inplace_eval(payload):
    machine_id = str(payload.get("machine_id") or "").strip()
    job_id = str(payload.get("job_id") or "").strip()
    if not MACHINE_ID_RE.match(machine_id):
        raise JobNotPublished(400, {"ok": False, "error": "机器编号不合法，未下发"})
    if not JOB_ID_RE.match(job_id):
        raise JobNotPublished(400, {"ok": False, "error": "原任务编号不合法，未下发"})
    refresh_results()
    shard = shard_for_job(machine_id, job_id)
    if shard is None:
        raise JobNotPublished(400, {"ok": False, "error": "找不到原任务结果，未下发"})
    if str(shard.get("status") or "") != "completed":
        raise JobNotPublished(400, {"ok": False, "error": "只能给已完成的原任务远程跑分，未下发"})
    eval_dirs = eval_dirs_for_backup_job(machine_id, job_id)
    if not eval_dirs:
        raise JobNotPublished(400, {"ok": False, "error": "原任务没有已归档的测试集生成文件，未下发"})
    eval_datasets, eval_levels = resolve_eval_selection(machine_id, job_id, payload)
    eval_dirs = filter_eval_dirs_by_datasets(eval_dirs, eval_datasets)
    if not eval_dirs:
        raise JobNotPublished(400, {"ok": False, "error": "所选数据集没有已归档的测试集生成文件，未下发"})
    if not origin_agent_supports_inplace_eval():
        raise JobNotPublished(409, {
            "ok": False,
            "error": "origin/main 上的评分代码还不支持按数据集和层级筛选，未下发",
        })
    command = str(shard.get("command") or "").strip()
    method = method_from_command(command) or str(shard.get("method") or "").strip()
    if method not in HPARAM_METHODS:
        raise JobNotPublished(400, {"ok": False, "error": "原任务命令不能用于远程跑分，未下发"})
    eval_env = save_eval_env({
        "API_KEY": payload.get("eval_api_key"),
        "BASE_URL": payload.get("eval_base_url"),
        "EVAL_MODEL": payload.get("eval_model"),
    })
    if not eval_env.get("BASE_URL") or not eval_env.get("API_KEY"):
        raise JobNotPublished(400, {
            "ok": False,
            "error": "需要本机已保存的 BASE_URL 和 API_KEY（不会写入仓库），未下发",
        })
    status = probe_machine(machine_id)
    if not status.get("ok"):
        raise JobNotPublished(409, {
            "ok": False,
            "error": status.get("error") or "探测远程状态失败，未下发",
            "status": status,
        })
    if status.get("running") and not payload.get("terminate"):
        raise JobNotPublished(409, {
            "ok": False,
            "needs_confirm": True,
            "running": True,
            "error": "远程任务仍在运行，未下发",
            "detail": status.get("detail") or "远程仍有任务在运行",
            "processes": status.get("processes") or [],
            "status": status,
        })
    if status.get("running"):
        stopped = stop_machine(machine_id)
        if not stopped.get("ok") or stopped.get("running"):
            raise JobNotPublished(409, {
                "ok": False,
                "error": stopped.get("error") or "终止当前任务失败，未下发",
                "status": stopped,
            })
    request_id = new_job_id(machine_id, "eval")
    request = {
        "kind": "eval_inplace",
        "machine_id": machine_id,
        "job_id": job_id,
        "request_id": request_id,
        "command": command if command else ("cd examples && ./run_steer_eval_%s.sh" % method),
        "model": shard.get("model") or "",
        "layer": shard.get("layer"),
        "dataset": shard.get("domain") or shard.get("dataset") or "",
        "method": method,
        "multiplier": shard.get("multiplier"),
        "stage": shard.get("stage") or "ping",
        "task_key": shard.get("task_key") or "ping",
        "generate_response": "false",
        "evaluate": "true",
        "target_job_id": job_id,
        "eval_dirs": eval_dirs,
        "eval_datasets": eval_datasets,
        "eval_levels": eval_levels,
        "eval_model": eval_env.get("EVAL_MODEL") or "deepseek-flash",
        "eval_base_url": eval_env["BASE_URL"],
        "status": "pending",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    EVAL_PENDING_DIR.mkdir(parents=True, exist_ok=True)
    path = EVAL_PENDING_DIR / ("%s.json" % request_id)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(request, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    relative = path.relative_to(REPO_ROOT).as_posix()
    run_git(["add", "--", relative])
    run_git(["commit", "-m", "eval(%s): %s %s" % (machine_id, job_id, request_id), "--", relative])
    last_error = ""
    for _attempt in range(3):
        pushed = run_git(["push", "origin", "HEAD:main"], check=False)
        if pushed.returncode == 0:
            wake = wake_machine(machine_id, request_id, extra_env=eval_env)
            return request, wake
        last_error = pushed.stdout.strip()
        run_git(["pull", "--rebase", "--autostash", "origin", "main"])
    raise RuntimeError(last_error or "failed to push eval request to main")


def rewake_inplace_eval(payload):
    machine_id = str(payload.get("machine_id") or "").strip()
    request_id = str(payload.get("request_id") or "").strip()
    if not MACHINE_ID_RE.match(machine_id):
        raise JobNotPublished(400, {"ok": False, "error": "机器编号不合法，未再次唤醒"})
    if not JOB_ID_RE.match(request_id):
        raise JobNotPublished(400, {"ok": False, "error": "评分请求编号不合法，未再次唤醒"})
    path = EVAL_PENDING_DIR / ("%s.json" % request_id)
    if not path.is_file():
        raise JobNotPublished(404, {"ok": False, "error": "本机没有这份已下发的评分请求，未再次唤醒"})
    try:
        request = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        raise JobNotPublished(400, {"ok": False, "error": "评分请求无法读取，未再次唤醒"})
    if not isinstance(request, dict) or str(request.get("machine_id") or "") != machine_id:
        raise JobNotPublished(400, {"ok": False, "error": "评分请求与机器不匹配，未再次唤醒"})
    if str(request.get("request_id") or path.stem) != request_id:
        raise JobNotPublished(400, {"ok": False, "error": "评分请求编号不一致，未再次唤醒"})
    job_id = str(request.get("job_id") or "").strip()
    refresh_results()
    shard = shard_for_job(machine_id, job_id) if job_id else None
    if shard and str(shard.get("eval_request_id") or "") == request_id:
        state = str(shard.get("eval_status") or "")
        if state in ("running", "completed"):
            return request, {
                "ok": True,
                "detail": "远程已领取 %s" % request_id,
                "already_claimed": True,
            }
    eval_env = load_eval_env()
    if payload.get("eval_api_key") or payload.get("eval_base_url") or payload.get("eval_model"):
        eval_env = save_eval_env({
            "API_KEY": payload.get("eval_api_key"),
            "BASE_URL": payload.get("eval_base_url"),
            "EVAL_MODEL": payload.get("eval_model"),
        })
    if not eval_env.get("BASE_URL") or not eval_env.get("API_KEY"):
        raise JobNotPublished(400, {
            "ok": False,
            "error": "需要本机已保存的 BASE_URL 和 API_KEY（不会写入仓库），未再次唤醒",
        })
    wake = wake_machine(machine_id, request_id, extra_env=eval_env)
    return request, wake


def publish_job(payload):
    base = defaults()
    job = {
        key: base[key]
        for key in (
            "machine_id",
            "kind",
            "command",
            "model",
            "layer",
            "dataset",
            "method",
            "multiplier",
            "stage",
            "task_key",
        )
    }
    for key in ("machine_id", "kind", "command", "model", "layer", "dataset", "stage", "task_key"):
        if payload.get(key) not in (None, ""):
            job[key] = payload[key]
    method = method_from_command(job.get("command"))
    if payload.get("kind") == "trust_region" or method == "precompute_tr":
        method = "precompute_tr"
    if not method:
        raise JobNotPublished(400, {"ok": False, "error": "命令只能是 vanilla、prompt、caa、reps、gate_steer 或置信域拟合，未下发"})
    job["method"] = method
    if method == "precompute_tr":
        fitted = trust_region_command(payload)
        job.update(fitted)
        job["multiplier"] = 0
        job["generate_response"] = "true"
        job["evaluate"] = "false"
        hparam_texts = None
    else:
        raw_multiplier = payload.get("multiplier")
        if raw_multiplier in (None, ""):
            job["multiplier"] = 0 if method in ("prompt", "vanilla") else 1
        else:
            try:
                if isinstance(raw_multiplier, bool) or (
                    isinstance(raw_multiplier, float) and not raw_multiplier.is_integer()
                ):
                    raise ValueError("not an integer")
                job["multiplier"] = int(raw_multiplier)
            except (TypeError, ValueError):
                raise JobNotPublished(400, {"ok": False, "error": "倍率必须是整数，未下发"})
        job["generate_response"] = _bool_flag(payload.get("generate_response"), True)
        job["evaluate"] = _bool_flag(payload.get("evaluate"), False)
        job["use_generation_cache"] = _bool_flag(payload.get("use_generation_cache"), True)
        hparam_texts = None
        if job["generate_response"] == "true":
            hparam_texts = (
                clean_hparam_text(payload.get("hparams_generate"), method, "生成"),
                clean_hparam_text(payload.get("hparams_apply"), method, "应用"),
            )
    target_job_id = str(payload.get("target_job_id") or "").strip()
    if target_job_id:
        if not JOB_ID_RE.match(target_job_id):
            raise JobNotPublished(400, {"ok": False, "error": "原任务编号包含不安全字符，未下发"})
        job["target_job_id"] = target_job_id
    eval_dirs = _clean_eval_dirs(payload.get("eval_dirs"))
    if eval_dirs:
        job["eval_dirs"] = eval_dirs
    eval_env = save_eval_env({
        "API_KEY": payload.get("eval_api_key"),
        "BASE_URL": payload.get("eval_base_url"),
        "EVAL_MODEL": payload.get("eval_model"),
    })
    needs_prompt_api = job.get("method") == "prompt" and job["generate_response"] == "true"
    if job["evaluate"] == "true" or needs_prompt_api:
        if not eval_env.get("BASE_URL") or not eval_env.get("API_KEY"):
            raise JobNotPublished(400, {
                "ok": False,
                "error": "需要本机已保存的 BASE_URL 和 API_KEY（不会写入仓库），未下发",
            })
    if job["evaluate"] == "true" or needs_prompt_api:
        job["eval_model"] = eval_env.get("EVAL_MODEL") or "deepseek-flash"
        job["eval_base_url"] = eval_env["BASE_URL"]
    job["status"] = "pending"
    job["created_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    status = probe_machine(job["machine_id"])
    if not status.get("ok"):
        raise JobNotPublished(409, {
            "ok": False,
            "error": status.get("error") or "探测远程状态失败，未下发",
            "status": status,
        })
    if status.get("running") and not payload.get("terminate"):
        raise JobNotPublished(409, {
            "ok": False,
            "needs_confirm": True,
            "running": True,
            "error": "远程任务仍在运行，未下发",
            "detail": status.get("detail") or "远程仍有任务在运行",
            "processes": status.get("processes") or [],
            "status": status,
        })
    if status.get("running"):
        stopped = stop_machine(job["machine_id"])
        if not stopped.get("ok") or stopped.get("running"):
            raise JobNotPublished(409, {
                "ok": False,
                "error": stopped.get("error") or "终止当前任务失败，未下发",
                "status": stopped,
            })
    job["job_id"] = new_job_id(job.get("machine_id"), job.get("kind"))
    config_paths = []
    if hparam_texts is not None:
        config_dir = JOB_CONFIG_ROOT / job["job_id"]
        config_dir.mkdir(parents=True, exist_ok=True)
        names = ("generate_%s.yaml" % method, "apply_%s.yaml" % method)
        for name, text in zip(names, hparam_texts):
            (config_dir / name).write_text(text, encoding="utf-8")
            config_paths.append((config_dir / name).relative_to(REPO_ROOT).as_posix())
        job["train_hparam"] = config_paths[0]
        job["apply_hparam"] = config_paths[1]
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    path = JOBS_DIR / ("%s.json" % job["job_id"])
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(job, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    relative = path.relative_to(REPO_ROOT).as_posix()
    committed = [relative] + config_paths
    run_git(["add", "--"] + committed)
    run_git(["commit", "-m", "dispatch(%s): %s" % (job["machine_id"], job["job_id"]), "--"] + committed)
    extra_env = eval_env if job["evaluate"] == "true" or job.get("method") == "prompt" else None
    last_error = ""
    for _attempt in range(3):
        pushed = run_git(["push", "origin", "HEAD:main"], check=False)
        if pushed.returncode == 0:
            return job, wake_machine(job["machine_id"], job["job_id"], extra_env=extra_env)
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


def branch_dir_name(ref):
    name = ref.split("results/", 1)[-1] if "results/" in ref else ref
    cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in name).strip("-._")
    return cleaned or "unknown"


def read_backup_state(path):
    empty = {"commit": "", "files": {}}
    if not path.is_file():
        return empty
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError, json.JSONDecodeError):
        return empty
    if not isinstance(data, dict):
        return empty
    files = data.get("files")
    if not isinstance(files, dict):
        files = {}
    return {
        "commit": str(data.get("commit") or ""),
        "files": {str(key): str(value) for key, value in files.items()},
    }


def write_backup_state(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(state, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(path)


def is_trust_region_blob(git_path):
    name = Path(git_path).name
    return name.startswith("trust_region_layer_") and name.endswith(".pt")


def local_blob_path(git_path):
    task_json = git_path.startswith(TASK_OUTPUT_PREFIX) and git_path.endswith(".json")
    task_trust = git_path.startswith(TASK_OUTPUT_PREFIX) and is_trust_region_blob(git_path)
    if task_json or task_trust:
        relative = "task_outputs/" + git_path[len(TASK_OUTPUT_PREFIX):]
    elif git_path.startswith(SHARD_PREFIX) and git_path.endswith(".json"):
        relative = git_path[len(SHARD_PREFIX):]
    else:
        return ""
    if not relative or relative.startswith("/") or ".." in Path(relative).parts:
        return ""
    return relative


def branch_blobs(ref):
    blobs = {}
    for prefix in (SHARD_PREFIX, TASK_OUTPUT_PREFIX):
        listed = run_git(["ls-tree", "-r", ref, prefix.rstrip("/")], check=False)
        if listed.returncode != 0:
            return None
        for line in listed.stdout.splitlines():
            if "\t" not in line:
                continue
            meta, path = line.split("\t", 1)
            parts = meta.split()
            if len(parts) < 3 or parts[1] != "blob":
                continue
            git_path = path.strip()
            relative = local_blob_path(git_path)
            if not relative:
                continue
            blobs[relative] = (git_path, parts[2])
    return blobs


def sync_result_branch(ref):
    destination = BACKUP_ROOT / branch_dir_name(ref)
    state_path = destination / "_state.json"
    state = read_backup_state(state_path)
    current = run_git(["rev-parse", ref], check=False)
    if current.returncode != 0:
        return
    commit = current.stdout.strip()
    tracked = state["files"]
    if commit == state["commit"] and all((destination / relative).is_file() for relative in tracked):
        return
    blobs = branch_blobs(ref)
    if blobs is None:
        return
    kept = dict(tracked)
    complete = True
    for relative, (git_path, blob) in blobs.items():
        target = destination / relative
        if kept.get(relative) == blob and target.is_file():
            continue
        shown = subprocess.run(
            ["git", "show", "%s:%s" % (ref, git_path)],
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if shown.returncode != 0:
            complete = False
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(shown.stdout)
        kept[relative] = blob
    for relative in list(kept):
        if relative not in blobs and not (destination / relative).is_file():
            del kept[relative]
    write_backup_state(state_path, {
        "commit": commit if complete else state["commit"],
        "files": kept,
    })


def refresh_results():
    BACKUP_ROOT.mkdir(parents=True, exist_ok=True)
    for ref in result_refs():
        sync_result_branch(ref)
    subprocess.run(
        [
            "python3",
            str(SCRIPT_DIR / "collector.py"),
            "--build-dashboard",
            "--shards-dir",
            str(BACKUP_ROOT),
        ],
        cwd=str(REPO_ROOT),
        check=True,
        text=True,
    )
    summary = load_results().get("summary") or {}
    return int(summary.get("total_shards") or 0)


def list_machine_ids():
    try:
        machines = load_machines()
    except (OSError, ValueError, json.JSONDecodeError):
        machines = {}
    ids = []
    for key, value in machines.items():
        name = str(key).strip()
        if not name or name == EVAL_ENV_KEY or not isinstance(value, dict):
            continue
        if name not in ids:
            ids.append(name)
    if not ids:
        ids.append(defaults()["machine_id"])
    return ids


def saved_exp(name):
    if name == "rq3_decode_log.json":
        return "rq3"
    if "detial" in name or "detail" in name:
        return "detail"
    if name.startswith("all_evaluation_results_") and name.endswith(".json"):
        stem = name[len("all_evaluation_results_"):-len(".json")]
        if stem.endswith("_valid"):
            return "valid"
        if stem.endswith("_test") or stem.endswith("_generation"):
            return "test"
        return "test"
    if name.startswith("tmp_"):
        return "tmp"
    if "scores" in name:
        return "scores"
    if name == "all_generation_results.json":
        return "test"
    if name.startswith("all_generation_results_") and name.endswith(".json"):
        suffix = name[len("all_generation_results_"):-len(".json")]
        if suffix == "valid":
            return "valid"
        if suffix in ("test", "generation"):
            return "test"
        return suffix
    return ""


def saved_location(repo_path):
    model = ""
    model_match = re.search(r"(?:^|/)generation/([^/]+)/", repo_path)
    if model_match:
        model = model_match.group(1)
    method = ""
    layer = ""
    multiplier = ""
    located = re.search(r"/([^/]+)/layer_([^/]+)_multip_([^/]+)/[^/]+$", repo_path)
    if located:
        method = located.group(1)
        layer = located.group(2)
        multiplier = located.group(3)
    else:
        gated = re.search(r"/([^/]+)/layer_([^/]+)_gate/[^/]+$", repo_path)
        if gated:
            method = gated.group(1)
            layer = gated.group(2)
            multiplier = "gate"
    return model, method, layer, multiplier


def mean_scores(values):
    if not isinstance(values, list) or not values:
        return None
    numbers = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        numbers.append(float(item))
    if not numbers:
        return None
    return sum(numbers) / float(len(numbers))


def harmonic_mean(concept, instruction, fluency):
    if concept == 0 or instruction == 0 or fluency == 0:
        return 0.0
    return 3.0 / ((1.0 / concept) + (1.0 / instruction) + (1.0 / fluency))


def evaluation_scores(path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return [], str(exc), "", ""
    if not isinstance(data, dict):
        return [], "", "", ""
    rows = []
    for entry in data.get("all_evaluation_results") or []:
        if not isinstance(entry, dict):
            continue
        for key, value in entry.items():
            if not str(key).startswith("steer_eval_concept_") or not isinstance(value, dict):
                continue
            concept_id = str(key)[len("steer_eval_concept_"):]
            concept = mean_scores(value.get("concept_scores"))
            instruction = mean_scores(value.get("instruction_scores"))
            fluency = mean_scores(value.get("fluency_scores"))
            if concept is None or instruction is None or fluency is None:
                continue
            level_match = re.match(r"^L([123])", concept_id, re.IGNORECASE)
            rows.append({
                "concept_id": concept_id,
                "level": ("L" + level_match.group(1)) if level_match else "",
                "cs": concept,
                "is": instruction,
                "fs": fluency,
                "hm": harmonic_mean(concept, instruction, fluency),
            })
    judge_model = str(data.get("MODEL") or data.get("model") or "").strip()
    scored_at = str(data.get("SCORED_AT") or "").strip()
    if judge_model and scored_at:
        judge_model = "%s %s" % (judge_model, scored_at)
    judge_base_url = str(data.get("BASE_URL") or "").strip()
    return rows, "", judge_model, judge_base_url


def _pred_present(pred):
    if isinstance(pred, str):
        return bool(pred.strip())
    if isinstance(pred, list):
        return any(isinstance(part, str) and part.strip() for part in pred)
    return False


def _concept_generated(item):
    results = item.get("generated_results")
    if not isinstance(results, list):
        return False
    for row in results:
        if isinstance(row, dict) and _pred_present(row.get("pred")):
            return True
    return False


def concept_ids(path, exp):
    if exp in ("", "scores", "detail"):
        return [], ""
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return [], str(exc)
    concepts = []
    if exp == "rq3" and isinstance(data, dict):
        for item in data.get("concepts") or []:
            if not isinstance(item, dict) or item.get("concept_id") in (None, ""):
                continue
            name = item.get("concept_name")
            concepts.append({
                "concept_id": item.get("concept_id"),
                "concept_name": name if isinstance(name, str) else "",
                "generated": True,
            })
        return concepts, ""
    if isinstance(data, list):
        for item in data:
            if not isinstance(item, dict) or item.get("concept_id") in (None, ""):
                continue
            name = item.get("concept_name")
            concepts.append({
                "concept_id": item.get("concept_id"),
                "concept_name": name if isinstance(name, str) else "",
                "generated": _concept_generated(item),
            })
    return concepts, ""


def _plain_number(value):
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    else:
        try:
            import torch
            if isinstance(value, torch.Tensor):
                if value.numel() != 1:
                    return None
                number = float(value.detach().cpu().item())
            else:
                number = float(value)
        except (TypeError, ValueError):
            return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    if number == int(number) and abs(number) < 1e15:
        return int(number)
    return number


def _quantile_map(value):
    if not isinstance(value, dict):
        return {}
    mapped = {}
    for key, item in value.items():
        number = _plain_number(item)
        if number is None:
            continue
        mapped[str(key)] = number
    return mapped


RQ3_METHODS = ("vanilla", "caa", "gate_steer")
RQ3_DOMAINS = ("language_features", "personality", "sentiment")
RQ3_LEVELS = ("L1", "L2", "L3")
RQ3_SAMPLE_CAP = 1000
RQ3_PLOT_SEED = 42
RQ3_RADIUS_TOL = 1e-5
RQ3_TRACE_KEYS = ("error", "integral", "alpha_des", "alpha_safe", "alpha")


def rq3_payload(path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return None, str(exc)
    if not isinstance(data, dict) or data.get("kind") not in ("rq3", "rq3_decode_log"):
        return None, "RQ3 结果不是一份解码日志"
    return data, ""


def _rq3_level(concept_id, fallback=""):
    text = str(concept_id or fallback or "")
    upper = text.upper()
    if upper.startswith("L1"):
        return "L1"
    if upper.startswith("L2"):
        return "L2"
    if upper.startswith("L3"):
        return "L3"
    return str(fallback or "")


def _rq3_domain(payload, repo_path=""):
    text = " ".join([
        str((payload or {}).get("dataset") or ""),
        str(repo_path or ""),
    ])
    for name in RQ3_DOMAINS:
        if name in text:
            return name
    return str((payload or {}).get("dataset") or "")


def _rq3_method(payload, fallback=""):
    method = str((payload or {}).get("method") or fallback or "").strip().lower()
    if method in ("diffmean",):
        return "caa"
    if method in ("gatesteer", "gate-steer"):
        return "gate_steer"
    return method


def _rq3_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _rq3_concept_meta(concept, domain):
    concept_id = concept.get("concept_id")
    name = concept.get("concept_name")
    return {
        "concept_id": concept_id,
        "concept_name": name if isinstance(name, str) else "",
        "level": _rq3_level(concept_id, concept.get("level")),
        "domain": concept.get("domain") or domain,
    }


def _rq3_distances(concept, concept_ids=None):
    if concept_ids is not None and str(concept.get("concept_id")) not in concept_ids:
        return []
    values = []
    for sample in concept.get("samples") or []:
        if not isinstance(sample, dict):
            continue
        for item in sample.get("distances") or []:
            number = _rq3_float(item)
            if number is not None:
                values.append(number)
    return values


def _rq3_sample(values, seed=RQ3_PLOT_SEED):
    clean = [item for item in values if item is not None]
    total = len(clean)
    if total > RQ3_SAMPLE_CAP:
        picked = random.Random(seed).sample(clean, RQ3_SAMPLE_CAP)
    else:
        picked = list(clean)
    return picked, total


def _rq3_violation(distances, radius):
    if not distances or radius is None:
        return None
    limit = float(radius) + RQ3_RADIUS_TOL
    return sum(1 for item in distances if item > limit) / float(len(distances))


def _rq3_density(payload, concept_ids=None, seed=RQ3_PLOT_SEED):
    values = []
    for concept in payload.get("concepts") or []:
        if isinstance(concept, dict):
            values.extend(_rq3_distances(concept, concept_ids))
    picked, total = _rq3_sample(values, seed=seed)
    radius = _rq3_float(payload.get("R"))
    return {
        "distances": picked,
        "violation_rate": _rq3_violation(picked, radius),
        "n_sampled": len(picked),
        "n_total": total,
    }


def _rq3_mean_std(values):
    clean = [item for item in values if item is not None]
    if not clean:
        return None, None
    mean = sum(clean) / float(len(clean))
    variance = sum((item - mean) ** 2 for item in clean) / float(len(clean))
    return mean, math.sqrt(variance)


def _rq3_trace(concept, max_steps=64):
    buckets = {key: [[] for _ in range(max_steps)] for key in RQ3_TRACE_KEYS}
    for sample in concept.get("samples") or []:
        if not isinstance(sample, dict):
            continue
        trace = sample.get("trace") or {}
        for key in RQ3_TRACE_KEYS:
            series = trace.get(key) or []
            for index, value in enumerate(series[:max_steps]):
                number = _rq3_float(value)
                if number is not None:
                    buckets[key][index].append(number)
    steps = []
    summary = {"steps": steps}
    last = 0
    for index in range(max_steps):
        if any(buckets[key][index] for key in RQ3_TRACE_KEYS):
            last = index + 1
    for index in range(last):
        steps.append(index + 1)
    for key in RQ3_TRACE_KEYS:
        means = []
        stds = []
        for index in range(last):
            mean, std = _rq3_mean_std(buckets[key][index])
            means.append(mean)
            stds.append(std)
        summary[key] = {"mean": means, "std": stds}
    return summary


def _rq3_fig4b(payload):
    domain = _rq3_domain(payload)
    picked = {}
    for concept in payload.get("concepts") or []:
        if not isinstance(concept, dict):
            continue
        level = _rq3_level(concept.get("concept_id"), concept.get("level"))
        concept_domain = str(concept.get("domain") or domain)
        if level not in ("L1", "L3"):
            continue
        if domain and concept_domain and concept_domain != domain:
            continue
        if level in picked:
            continue
        trace = _rq3_trace(concept)
        trace["concept_id"] = concept.get("concept_id")
        trace["concept_name"] = concept.get("concept_name") if isinstance(concept.get("concept_name"), str) else ""
        trace["domain"] = concept_domain or domain
        picked[level] = trace
    return picked


def rq3_public_summary(payload, repo_path=""):
    domain = _rq3_domain(payload, repo_path)
    method = _rq3_method(payload)
    concepts = []
    for concept in payload.get("concepts") or []:
        if isinstance(concept, dict) and concept.get("concept_id") not in (None, ""):
            concepts.append(_rq3_concept_meta(concept, domain))
    summary = {
        "kind": "rq3_decode_log",
        "method": method,
        "model": payload.get("model") or "",
        "layer": payload.get("layer"),
        "dataset": domain or payload.get("dataset") or "",
        "R": _rq3_float(payload.get("R")),
        "hparams": payload.get("hparams") if isinstance(payload.get("hparams"), dict) else {},
        "concepts": concepts,
        "fig4a": _rq3_density(payload),
    }
    if method == "gate_steer":
        summary["fig4b"] = _rq3_fig4b(payload)
    return summary


def _rq3_pick_concepts(payloads, seed=RQ3_PLOT_SEED):
    cells = {}
    available = []
    seen = set()
    for payload in payloads:
        domain = _rq3_domain(payload)
        for concept in payload.get("concepts") or []:
            if not isinstance(concept, dict) or concept.get("concept_id") in (None, ""):
                continue
            meta = _rq3_concept_meta(concept, domain)
            key = (str(meta.get("domain") or ""), str(meta.get("concept_id")))
            if key in seen:
                continue
            seen.add(key)
            available.append(meta)
            cell = (meta.get("domain"), meta.get("level"))
            if cell[0] in RQ3_DOMAINS and cell[1] in RQ3_LEVELS:
                cells.setdefault(cell, []).append(meta)
    complete = all(cells.get((domain, level)) for domain in RQ3_DOMAINS for level in RQ3_LEVELS)
    if not complete:
        return available
    rng = random.Random(seed)
    picked = []
    for domain in RQ3_DOMAINS:
        for level in RQ3_LEVELS:
            options = sorted(cells[(domain, level)], key=lambda item: str(item.get("concept_id")))
            picked.append(rng.choice(options))
    return picked


def _rq3_generation_index(log_paths):
    indexed = {}
    for log_path in log_paths:
        folder = Path(log_path).parent
        payload = None
        for name in (
            "all_generation_results_generation.json",
            "all_generation_results_test.json",
            "all_generation_results.json",
        ):
            path = folder / name
            if not path.is_file():
                continue
            try:
                with path.open("r", encoding="utf-8") as handle:
                    payload = json.load(handle)
            except (OSError, ValueError, json.JSONDecodeError):
                payload = None
            if payload is not None:
                break
        if not isinstance(payload, list):
            continue
        for concept in payload:
            if not isinstance(concept, dict):
                continue
            concept_id = str(concept.get("concept_id") or "")
            for item in concept.get("generated_results") or []:
                if not isinstance(item, dict):
                    continue
                question = str(item.get("input") or item.get("question") or "")
                pred = item.get("pred")
                if isinstance(pred, list):
                    text = pred[0] if pred else ""
                else:
                    text = pred or ""
                indexed[(concept_id, question)] = str(text)
    return indexed


def _rq3_combine_payloads(entries):
    if not entries:
        return None
    combined = dict(entries[0]["payload"])
    concepts = []
    for entry in entries:
        payload = entry["payload"]
        domain = _rq3_domain(payload, str(entry.get("path") or ""))
        for concept in payload.get("concepts") or []:
            if not isinstance(concept, dict):
                continue
            item = dict(concept)
            if not item.get("domain"):
                item["domain"] = domain
            concepts.append(item)
        if combined.get("R") is None and payload.get("R") is not None:
            combined["R"] = payload.get("R")
    combined["concepts"] = concepts
    return combined


def _rq3_gate_tokens(payload, concept_id, question):
    for concept in payload.get("concepts") or []:
        if str(concept.get("concept_id")) != str(concept_id):
            continue
        for sample in concept.get("samples") or []:
            if not isinstance(sample, dict):
                continue
            sample_question = str(sample.get("question") or sample.get("input") or "")
            if sample_question == str(question) or not question:
                return sample.get("gate_tokens") or []
    return []


def rq3_merge_payload(entries):
    grouped = {method: [] for method in RQ3_METHODS}
    for entry in entries:
        method = _rq3_method(entry.get("payload"), entry.get("method"))
        if method in grouped:
            grouped[method].append(entry)
    if any(not grouped[method] for method in RQ3_METHODS):
        return None
    combined = {method: _rq3_combine_payloads(grouped[method]) for method in RQ3_METHODS}
    payloads = [combined[method] for method in RQ3_METHODS]
    concepts = _rq3_pick_concepts(payloads)
    concept_ids = {str(item.get("concept_id")) for item in concepts}
    radius = None
    fig4a = {}
    for method in RQ3_METHODS:
        payload = combined[method]
        if radius is None:
            radius = _rq3_float(payload.get("R"))
        fig4a[method] = _rq3_density(payload, concept_ids=concept_ids)
    examples = []
    generation_maps = {
        method: _rq3_generation_index([entry["path"] for entry in grouped[method]])
        for method in RQ3_METHODS
    }
    gate_payload = combined["gate_steer"]
    for concept in concepts:
        concept_id = str(concept.get("concept_id"))
        questions = []
        for key in generation_maps["gate_steer"]:
            if key[0] == concept_id:
                questions.append(key[1])
        if not questions:
            for sample_concept in gate_payload.get("concepts") or []:
                if str(sample_concept.get("concept_id")) != concept_id:
                    continue
                for sample in sample_concept.get("samples") or []:
                    if isinstance(sample, dict):
                        questions.append(str(sample.get("question") or ""))
        for question in questions:
            vanilla = generation_maps["vanilla"].get((concept_id, question), "")
            caa = generation_maps["caa"].get((concept_id, question), "")
            gate = generation_maps["gate_steer"].get((concept_id, question), "")
            if not gate:
                for sample_concept in gate_payload.get("concepts") or []:
                    if str(sample_concept.get("concept_id")) != concept_id:
                        continue
                    for sample in sample_concept.get("samples") or []:
                        if isinstance(sample, dict) and str(sample.get("question") or "") == question:
                            gate = str(sample.get("pred") or "")
            if not (vanilla or caa or gate):
                continue
            examples.append({
                "domain": concept.get("domain") or "",
                "concept_id": concept.get("concept_id"),
                "question": question,
                "vanilla": vanilla,
                "caa": caa,
                "gate_steer": gate,
                "gate_tokens": _rq3_gate_tokens(gate_payload, concept_id, question),
            })
            if len(examples) >= 4:
                break
        if len(examples) >= 4:
            break
    return {
        "methods": list(RQ3_METHODS),
        "R": radius,
        "concepts": concepts,
        "fig4a": fig4a,
        "fig4b": _rq3_fig4b(gate_payload),
        "examples": examples[:4],
        "hparams": {
            "vanilla": combined["vanilla"].get("hparams") or {},
            "caa": combined["caa"].get("hparams") or {},
            "gate_steer": combined["gate_steer"].get("hparams") or {},
        },
    }


def trust_region_summary(path):
    try:
        import torch
        payload = torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception as exc:
        return None, str(exc)
    if not isinstance(payload, dict):
        return None, "trust region file is not a mapping"
    by_rank = {}
    raw_ranks = payload.get("quantiles_by_rank")
    if isinstance(raw_ranks, dict):
        for rank, quantiles in raw_ranks.items():
            mapped = _quantile_map(quantiles)
            if mapped:
                by_rank[str(rank)] = mapped
    return {
        "model": str(payload.get("model") or ""),
        "layer": _plain_number(payload.get("layer")),
        "rank": _plain_number(payload.get("rank")),
        "default_rank": _plain_number(payload.get("default_rank")),
        "R": _plain_number(payload.get("R")),
        "lambda": _plain_number(payload.get("lambda")),
        "num_tokens": _plain_number(payload.get("num_tokens")),
        "num_prompts": _plain_number(payload.get("num_prompts")),
        "max_new_tokens": _plain_number(payload.get("max_new_tokens")),
        "hidden": _plain_number(payload.get("hidden")),
        "quantiles": _quantile_map(payload.get("quantiles")),
        "quantiles_by_rank": by_rank,
    }, ""


def saved_generation_files():
    grouped = {}
    if not BACKUP_ROOT.is_dir():
        return grouped
    for branch_dir in sorted(BACKUP_ROOT.iterdir()):
        outputs = branch_dir / "task_outputs"
        if not branch_dir.is_dir() or not outputs.is_dir():
            continue
        files = []
        found = []
        for pattern in ("*.json", "trust_region_layer_*.pt"):
            found.extend(outputs.rglob(pattern))
        for path in sorted(set(found)):
            if path.name == "_state.json" or ".ipynb_checkpoints" in path.parts:
                continue
            if path.suffix == ".pt" and not is_trust_region_blob(path.name):
                continue
            relative = path.relative_to(outputs).as_posix()
            job_id, _sep, repo_path = relative.partition("/")
            if not repo_path:
                continue
            if path.suffix == ".pt":
                exp = "trust_region"
                model, method, layer, multiplier = "", "precompute_tr", "", ""
                concepts, error = [], ""
            else:
                exp = saved_exp(path.name)
                model, method, layer, multiplier = saved_location(repo_path)
                concepts, error = concept_ids(path, exp)
            files.append({
                "path": repo_path,
                "job_id": job_id,
                "model": model,
                "method": method,
                "layer": layer,
                "multiplier": multiplier,
                "exp": exp,
                "concept_count": len(concepts),
                "concepts": concepts,
                "error": error,
            })
        grouped[branch_dir.name] = files
    return grouped


def _attach_rq3_merges(machine_id, public, raw_logs):
    groups = {}
    for entry in raw_logs:
        payload = entry["payload"]
        model = str(payload.get("model") or entry.get("model") or "")
        layer = str(payload.get("layer") if payload.get("layer") is not None else entry.get("layer") or "")
        key = (model, layer)
        groups.setdefault(key, []).append(entry)
    merges = {}
    for key, entries in groups.items():
        ordered = sorted(entries, key=lambda item: str(item.get("job_id") or ""), reverse=True)
        merge = rq3_merge_payload(ordered)
        if merge:
            merges[key] = merge
    if not merges:
        return
    for row in public:
        if not row.get("rq3"):
            continue
        model = str(row.get("model") or "")
        layer = str(row.get("layer") if row.get("layer") is not None else "")
        merge = merges.get((model, layer))
        if merge:
            row["rq3_merge"] = merge


def task_output_report():
    machines = []
    for machine_id, files in saved_generation_files().items():
        public = []
        raw_logs = []
        for item in files:
            row = {
                "path": item["path"],
                "job_id": item["job_id"],
                "model": item["model"],
                "method": item["method"],
                "layer": item["layer"],
                "multiplier": item["multiplier"],
                "exp": item["exp"],
                "concept_count": item["concept_count"],
                "concepts": [
                    {
                        "concept_id": concept.get("concept_id"),
                        "concept_name": concept.get("concept_name") if isinstance(concept.get("concept_name"), str) else "",
                        "generated": bool(concept.get("generated")),
                    }
                    for concept in (item.get("concepts") or [])
                    if isinstance(concept, dict) and concept.get("concept_id") not in (None, "")
                ],
            }
            name = Path(item["path"]).name
            if is_trust_region_blob(name):
                local = BACKUP_ROOT / machine_id / "task_outputs" / item["job_id"] / item["path"]
                summary, error = trust_region_summary(local)
                if summary:
                    row["trust_region"] = summary
                    if summary.get("model"):
                        row["model"] = summary["model"]
                    if summary.get("layer") is not None:
                        row["layer"] = summary["layer"]
                if error:
                    row["error"] = error
            if is_rq3_blob(name):
                local = BACKUP_ROOT / machine_id / "task_outputs" / item["job_id"] / item["path"]
                payload, error = rq3_payload(local)
                if payload:
                    row["rq3"] = rq3_public_summary(payload, item["path"])
                    if payload.get("model"):
                        row["model"] = payload["model"]
                    if payload.get("layer") is not None:
                        row["layer"] = payload["layer"]
                    if payload.get("method"):
                        row["method"] = payload["method"]
                    row["exp"] = "rq3"
                    raw_logs.append({
                        "payload": payload,
                        "path": local,
                        "job_id": item["job_id"],
                        "method": payload.get("method") or item.get("method"),
                        "model": row["model"],
                        "layer": row["layer"],
                    })
                if error:
                    row["error"] = error
            if name.startswith("all_evaluation_results_") and "detial" not in name and "detail" not in name:
                local = BACKUP_ROOT / machine_id / "task_outputs" / item["job_id"] / item["path"]
                scores, error, judge_model, judge_base_url = evaluation_scores(local)
                row["scores"] = scores
                if judge_model:
                    row["judge_model"] = judge_model
                if judge_base_url:
                    row["judge_base_url"] = judge_base_url
                if error:
                    row["error"] = error
            public.append(row)
        _attach_rq3_merges(machine_id, public, raw_logs)
        machines.append({"machine_id": machine_id, "files": public})
    return {"machines": machines}


def analyze_generations():
    sync_error = ""
    try:
        for ref in result_refs():
            sync_result_branch(ref)
    except Exception as exc:
        sync_error = str(exc)
    grouped = saved_generation_files()
    machines = []
    seen = set()
    for machine_id in list_machine_ids():
        seen.add(machine_id)
        entry = {"ok": not sync_error, "machine_id": machine_id, "files": grouped.get(machine_id, [])}
        if sync_error:
            entry["error"] = sync_error
        machines.append(entry)
    for machine_id, files in grouped.items():
        if machine_id in seen:
            continue
        entry = {"ok": not sync_error, "machine_id": machine_id, "files": files}
        if sync_error:
            entry["error"] = sync_error
        machines.append(entry)
    return {"machines": machines}


LOCAL_EVALS = {}
LOCAL_EVALS_LOCK = threading.Lock()
CURSOR_MODEL_RE = re.compile(r"^[A-Za-z0-9._/-]{1,80}$")


def local_eval_status(job_id):
    with LOCAL_EVALS_LOCK:
        if not job_id:
            jobs = []
            for state in LOCAL_EVALS.values():
                if state.get("status") != "running":
                    continue
                jobs.append({
                    "status": "running",
                    "job_id": state.get("job_id") or "",
                    "model": state.get("model") or "",
                    "done": state.get("done") or 0,
                    "total": state.get("total") or 0,
                    "concept_id": state.get("concept_id") or "",
                    "groups": state.get("groups") or [],
                })
            return {"jobs": jobs}
        current = LOCAL_EVALS.get(job_id)
        return dict(current) if current else {"status": "idle", "job_id": job_id}


def _watch_local_eval(job_id, process):
    assert process.stdout is not None
    try:
        for line in process.stdout:
            text = line.strip()
            if not text:
                continue
            try:
                event = json.loads(text)
            except json.JSONDecodeError:
                with LOCAL_EVALS_LOCK:
                    state = LOCAL_EVALS.get(job_id) or {}
                    state["log"] = text[-400:]
                    LOCAL_EVALS[job_id] = state
                continue
            with LOCAL_EVALS_LOCK:
                state = LOCAL_EVALS.get(job_id) or {}
                if event.get("event") == "progress":
                    update = {
                        "status": "running",
                        "done": event.get("done") or 0,
                        "total": event.get("total") or 0,
                        "concept_id": event.get("concept_id") or "",
                        "file": event.get("file") or "",
                    }
                    if isinstance(event.get("groups"), list):
                        update["groups"] = event.get("groups")
                    state.update(update)
                elif event.get("event") == "done":
                    state["files"] = event.get("files") or []
                LOCAL_EVALS[job_id] = state
        code = process.wait()
        with LOCAL_EVALS_LOCK:
            state = LOCAL_EVALS.get(job_id) or {}
            if code == 0:
                state["status"] = "done"
                state["error"] = ""
            else:
                state["status"] = "error"
                state["error"] = state.get("log") or state.get("error") or "本地评分失败（%s）" % code
            LOCAL_EVALS[job_id] = state
    except Exception as exc:
        with LOCAL_EVALS_LOCK:
            state = LOCAL_EVALS.get(job_id) or {}
            state["status"] = "error"
            state["error"] = str(exc)
            LOCAL_EVALS[job_id] = state


def note_value(notes, key):
    match = re.search(r"(?:^|\s)%s=([^\s]+)" % re.escape(key), str(notes or ""))
    return match.group(1) if match else ""


def target_job_for(machine_id, job_id):
    bundle = load_results()
    for shard in bundle.get("shards") or []:
        if str(shard.get("machine_id") or "") != machine_id:
            continue
        ident = str(shard.get("instance_id") or shard.get("task_key") or "")
        notes = str(shard.get("notes") or "")
        if ident != job_id and ("job_id=%s" % job_id) not in notes:
            continue
        target = note_value(notes, "target_job_id")
        if JOB_ID_RE.match(target) and target != job_id:
            return target
    pending = JOBS_DIR / ("%s.json" % job_id)
    if pending.is_file():
        try:
            payload = json.loads(pending.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError):
            payload = {}
        target = str((payload or {}).get("target_job_id") or "").strip()
        if JOB_ID_RE.match(target) and target != job_id:
            return target
    return ""


def start_local_eval(payload):
    machine_id = str(payload.get("machine_id") or "").strip()
    job_id = str(payload.get("job_id") or "").strip()
    model = str(payload.get("model") or local_cursor_eval.DEFAULT_MODEL).strip()
    if not MACHINE_ID_RE.match(machine_id):
        raise JobNotPublished(400, {"ok": False, "error": "机器编号不合法"})
    if not JOB_ID_RE.match(job_id):
        raise JobNotPublished(400, {"ok": False, "error": "任务编号不合法"})
    if not CURSOR_MODEL_RE.match(model):
        raise JobNotPublished(400, {"ok": False, "error": "模型编号不合法"})
    source_job = target_job_for(machine_id, job_id)
    files, owner = local_cursor_eval.resolve_test_generation_files(machine_id, job_id, source_job)
    if not files:
        raise JobNotPublished(400, {"ok": False, "error": "这个任务没有测试集生成文件，未开始评分"})
    eval_datasets, eval_levels = resolve_eval_selection(machine_id, owner, payload)
    files = [path for path in files if dataset_from_eval_path(path.as_posix()) in set(eval_datasets)]
    if not files:
        raise JobNotPublished(400, {"ok": False, "error": "所选数据集没有测试集生成文件，未开始评分"})
    supplied_key = str(payload.get("cursor_api_key") or "").strip()
    if supplied_key:
        save_cursor_api_key(supplied_key)
    api_key = load_cursor_api_key()
    cli_status = local_cursor_eval.cursor_cli_status()
    if not cli_status.get("ready"):
        raise JobNotPublished(400, {"ok": False, "error": cli_status.get("error") or "本机没有 cursor-agent"})
    if not api_key and not cli_status.get("logged_in"):
        raise JobNotPublished(400, {"ok": False, "error": "请先在终端运行 cursor-agent login"})
    with LOCAL_EVALS_LOCK:
        current = LOCAL_EVALS.get(job_id) or {}
        if current.get("status") == "running":
            raise JobNotPublished(409, {"ok": False, "error": "这个任务正在本机评分"})
        LOCAL_EVALS[job_id] = {
            "status": "running",
            "job_id": job_id,
            "model": model,
            "done": 0,
            "total": 0,
            "concept_id": "",
            "groups": [],
            "file": "",
            "error": "",
            "files": [],
        }
    python_bin = sys.executable
    env = os.environ.copy()
    if api_key:
        env["CURSOR_API_KEY"] = api_key
    else:
        env.pop("CURSOR_API_KEY", None)
    env["CURSOR_EVAL_MACHINE"] = machine_id
    env["CURSOR_EVAL_JOB"] = job_id
    env["CURSOR_EVAL_MODEL"] = model
    env["CURSOR_EVAL_PUBLISH"] = "1"
    env["CURSOR_EVAL_DATASETS"] = ",".join(eval_datasets)
    env["CURSOR_EVAL_LEVELS"] = ",".join(eval_levels)
    for key in ("CURSOR_EVAL_CONCEPT", "CURSOR_EVAL_MAX_CONCEPTS", "CURSOR_EVAL_FILE"):
        env.pop(key, None)
    if owner != job_id:
        env["CURSOR_EVAL_SOURCE_JOB"] = owner
    else:
        env.pop("CURSOR_EVAL_SOURCE_JOB", None)
    process = subprocess.Popen(
        [python_bin, str(SCRIPT_DIR / "local_cursor_eval.py"), "score"],
        cwd=str(REPO_ROOT),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    threading.Thread(target=_watch_local_eval, args=(job_id, process), daemon=True).start()
    return {"ok": True, "status": "running", "job_id": job_id, "model": model}


def list_cursor_models(payload):
    supplied_key = str((payload or {}).get("cursor_api_key") or "").strip()
    if supplied_key:
        save_cursor_api_key(supplied_key)
    api_key = load_cursor_api_key()
    cli_status = local_cursor_eval.cursor_cli_status()
    if not cli_status.get("ready"):
        raise JobNotPublished(400, {"ok": False, "error": cli_status.get("error") or "本机没有 cursor-agent"})
    if not api_key and not cli_status.get("logged_in"):
        raise JobNotPublished(400, {"ok": False, "error": "请先在终端运行 cursor-agent login"})
    env = os.environ.copy()
    if api_key:
        env["CURSOR_API_KEY"] = api_key
    else:
        env.pop("CURSOR_API_KEY", None)
    listed = subprocess.run(
        [sys.executable, str(SCRIPT_DIR / "local_cursor_eval.py"), "models"],
        cwd=str(REPO_ROOT),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if listed.returncode != 0:
        raise JobNotPublished(502, {"ok": False, "error": listed.stdout.strip() or "读取 Cursor 模型失败"})
    try:
        models = json.loads(listed.stdout.strip() or "[]")
    except json.JSONDecodeError as exc:
        raise JobNotPublished(502, {"ok": False, "error": "Cursor 模型列表无法解析"}) from exc
    if not isinstance(models, list) or not models:
        models = [local_cursor_eval.DEFAULT_MODEL]
    return {"ok": True, "models": [str(item) for item in models if str(item).strip()]}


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
            elif path == "/api/hparams":
                query = parse_qs(urlparse(self.path).query)
                model = (query.get("model") or [""])[0]
                method = (query.get("method") or [""])[0]
                self._json(200, hparam_templates(model, method))
            elif path == "/api/job-hparams":
                query = parse_qs(urlparse(self.path).query)
                job_id = (query.get("job_id") or [""])[0]
                self._json(200, job_hparams(job_id))
            elif path == "/api/machines":
                self._json(200, {"machines": list_machine_ids()})
            elif path == "/api/results":
                self._json(200, load_results())
            elif path == "/api/task-outputs":
                self._json(200, task_output_report())
            elif path == "/api/cursor-models":
                self._json(200, list_cursor_models({}))
            elif path == "/api/local-eval-status":
                query = parse_qs(urlparse(self.path).query)
                job_id = (query.get("job_id") or [""])[0].strip()
                self._json(200, local_eval_status(job_id))
            else:
                self._json(404, {"error": "not found"})
        except JobNotPublished as blocked:
            self._json(blocked.code, blocked.payload)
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
            body = payload if isinstance(payload, dict) else {}
            if path == "/api/status":
                machine_id = body.get("machine_id") or defaults()["machine_id"]
                self._json(200, probe_machine(machine_id))
            elif path == "/api/jobs":
                job, wake = publish_job(body)
                self._json(200, {"ok": True, "job": job, "wake": wake})
            elif path == "/api/eval-inplace":
                request, wake = publish_inplace_eval(body)
                self._json(200, {"ok": True, "job": request, "wake": wake})
            elif path == "/api/eval-rewake":
                request, wake = rewake_inplace_eval(body)
                self._json(200, {"ok": True, "job": request, "wake": wake})
            elif path == "/api/results/refresh":
                count = refresh_results()
                self._json(200, {"ok": True, "shard_count": count, "results": load_results()})
            elif path == "/api/analysis":
                self._json(200, analyze_generations())
            elif path == "/api/cursor-models":
                self._json(200, list_cursor_models(body))
            elif path == "/api/local-eval":
                self._json(200, start_local_eval(body))
            else:
                self._json(404, {"error": "not found"})
        except JobNotPublished as blocked:
            self._json(blocked.code, blocked.payload)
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
