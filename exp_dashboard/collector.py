#!/usr/bin/env python3
"""
GateSteer Experiment Collector & Multi-Machine Shard Aggregator
===============================================================
Zero external dependencies (Python 3.8+ standard library only).

Two modes:
  1) --mode shard (GPU server):
     Scans EasyEdit outputs & optional extra metric JSONs for one experiment run,
     writes atomically to:
       exp_dashboard/data/shards/<machine_id>/<instance_id>.json
     Never mutates shared files -> 0 overwrite, 0 git merge conflicts across machines.

  2) --build-dashboard (Mac / local):
     Reads all shards under exp_dashboard/data/shards/**/*.json,
     preserves every machine & every run instance without overwriting,
     performs cross-machine judge-consistency & Theorem 1 audits,
     and emits local:
       exp_dashboard/data/merged/dashboard_bundle.json
       exp_dashboard/data/dashboard_data.js  (window.GATESTEER_DATA = ...)
"""

import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import uuid
from typing import Any, Dict, List, Optional, Tuple


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "data")
SHARDS_DIR = os.path.join(DATA_DIR, "shards")
MERGED_DIR = os.path.join(DATA_DIR, "merged")
CATALOG_PATH = os.path.join(DATA_DIR, "task_catalog.json")
SELECTION_PATH = os.path.join(DATA_DIR, "active_selection.json")
BUNDLE_JSON_PATH = os.path.join(MERGED_DIR, "dashboard_bundle.json")
BUNDLE_JS_PATH = os.path.join(DATA_DIR, "dashboard_data.js")


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sanitize_id(raw: str, max_len: int = 48) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", str(raw).strip()).strip("-._")
    if not cleaned:
        cleaned = "unknown"
    return cleaned[:max_len]


def safe_read_json(path: str) -> Optional[Any]:
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def atomic_write_text(path: str, content: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp_path, path)


def atomic_write_json(path: str, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def detect_gpu_info() -> Tuple[str, Optional[float]]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=5,
            text=True,
        ).strip()
        if out:
            first = out.splitlines()[0]
            parts = [p.strip() for p in first.split(",")]
            name = parts[0] if parts else "Unknown-GPU"
            mem_gb = round(float(parts[1]) / 1024.0, 1) if len(parts) > 1 else None
            return name, mem_gb
    except Exception:
        pass
    return "CPU-or-Unknown", None


def detect_git_commit() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=SCRIPT_DIR,
                stderr=subprocess.DEVNULL,
                timeout=3,
                text=True,
            ).strip()
            or "unknown"
        )
    except Exception:
        return "unknown"


def auto_machine_id(gpu_name: str) -> str:
    env_id = os.environ.get("GATESTEER_MACHINE_ID", "").strip()
    if env_id:
        return sanitize_id(env_id, 40)
    host = socket.gethostname().split(".")[0]
    gpu_tag = re.sub(r"(NVIDIA|GeForce|Tesla|RTX|GTX|\s+)", "", gpu_name, flags=re.I)
    gpu_tag = sanitize_id(gpu_tag, 12).lower()
    # Deterministic short suffix from full hostname so same machine stays consistent
    short_hash = hashlib.sha1(socket.gethostname().encode("utf-8")).hexdigest()[:4]
    if gpu_tag and gpu_tag != "cpu-or-unkno":
        return sanitize_id(f"{host}-{gpu_tag}-{short_hash}", 40)
    return sanitize_id(f"{host}-{short_hash}", 40)


def tail_file(path: Optional[str], max_lines: int = 40, max_chars: int = 4000) -> str:
    if not path or not os.path.isfile(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        snippet = "".join(lines[-max_lines:])
        if len(snippet) > max_chars:
            snippet = snippet[-max_chars:]
        return snippet.strip()
    except Exception:
        return ""


def _mean(values: List[float]) -> Optional[float]:
    valid = [float(v) for v in values if v is not None]
    if not valid:
        return None
    return round(sum(valid) / len(valid), 4)


def _infer_level(concept_key: str, idx: int, total: int, detail_obj: Optional[dict] = None) -> str:
    if isinstance(detail_obj, dict):
        g = detail_obj.get("granularity") or detail_obj.get("level")
        if isinstance(g, str) and g.upper() in ("L1", "L2", "L3"):
            return g.upper()
    m = re.search(r"(?:^|[_\-\s])(L[123]|level[_\-]?([123]))(?:$|[_\-\s])", concept_key, flags=re.I)
    if m:
        if m.group(2):
            return f"L{m.group(2)}"
        return m.group(1).upper()
    # Fallback: SteerEval has 24 concepts per domain evenly split across L1/L2/L3 (8 each)
    if total >= 3:
        bucket = min(2, int(idx * 3 // total))
        return f"L{bucket + 1}"
    return "L1"


def parse_easyedit_eval_dir(eval_dir: Optional[str], expected_concepts: int = 24) -> Dict[str, Any]:
    """
    Parse EasyEdit SteerEval generation & evaluation outputs from eval_dir:
      - tmp_generation_results_*.json / all_generation_results*.json -> progress
      - all_evaluation_results_<model>.json (excluding *_detial_*)   -> CS/IS/FS/HM + L1/L2/L3
    """
    result: Dict[str, Any] = {
        "eval_dir": eval_dir or "",
        "completed_concepts": 0,
        "expected_concepts": expected_concepts,
        "judge_model": None,
        "eval_file": None,
        "split_method": None,
        "overall": None,
        "levels": {"L1": None, "L2": None, "L3": None},
        "concept_count_evaluated": 0,
    }
    if not eval_dir or not os.path.isdir(eval_dir):
        return result

    # 1. Generation progress
    gen_candidates = sorted(
        glob.glob(os.path.join(eval_dir, "all_generation_results*.json"))
        + glob.glob(os.path.join(eval_dir, "tmp_generation_results*.json")),
        key=os.path.getmtime,
        reverse=True,
    )
    for gpath in gen_candidates:
        gdata = safe_read_json(gpath)
        if isinstance(gdata, list):
            result["completed_concepts"] = max(result["completed_concepts"], len(gdata))
            break

    # 2. Evaluation JSON (newest non-detail evaluation file)
    eval_candidates = [
        p
        for p in glob.glob(os.path.join(eval_dir, "all_evaluation_results*.json"))
        if "detial" not in os.path.basename(p).lower()
        and "detail" not in os.path.basename(p).lower()
    ]
    eval_candidates.sort(key=os.path.getmtime, reverse=True)
    if not eval_candidates:
        return result

    epath = eval_candidates[0]
    edata = safe_read_json(epath)
    if not isinstance(edata, dict):
        return result

    result["eval_file"] = os.path.basename(epath)
    result["judge_model"] = edata.get("MODEL") or edata.get("model")

    overall = {
        "hm": round(float(edata["all_average_scores"]), 4)
        if edata.get("all_average_scores") is not None
        else None,
        "cs": round(float(edata["all_average_concept_scores"]), 4)
        if edata.get("all_average_concept_scores") is not None
        else None,
        "is": round(float(edata["all_average_instruction_scores"]), 4)
        if edata.get("all_average_instruction_scores") is not None
        else None,
        "fs": round(float(edata["all_average_fluency_scores"]), 4)
        if edata.get("all_average_fluency_scores") is not None
        else None,
    }
    result["overall"] = overall

    per_concept = edata.get("all_evaluation_results")
    if isinstance(per_concept, list) and per_concept:
        result["concept_count_evaluated"] = len(per_concept)
        result["completed_concepts"] = max(result["completed_concepts"], len(per_concept))
        buckets: Dict[str, Dict[str, List[float]]] = {
            lvl: {"cs": [], "is": [], "fs": [], "hm": []} for lvl in ("L1", "L2", "L3")
        }
        inferred_by_key = False
        total = len(per_concept)
        for idx, entry in enumerate(per_concept):
            if not isinstance(entry, dict) or not entry:
                continue
            ckey, cval = next(iter(entry.items()))
            if not isinstance(cval, dict):
                continue
            if re.search(r"L[123]|level[_\-]?[123]", ckey, flags=re.I) or cval.get("granularity"):
                inferred_by_key = True
            lvl = _infer_level(ckey, idx, total, cval)
            cs_list = cval.get("concept_scores") or []
            is_list = cval.get("instruction_scores") or []
            fs_list = cval.get("fluency_scores") or []
            cs_m = _mean(cs_list)
            is_m = _mean(is_list)
            fs_m = _mean(fs_list)
            hm_m = cval.get("mean_aggregated_rating")
            if hm_m is None and cs_m is not None and is_m is not None and fs_m is not None:
                denom = (1 / cs_m if cs_m > 0 else 0) + (1 / is_m if is_m > 0 else 0) + (1 / fs_m if fs_m > 0 else 0)
                hm_m = round(3.0 / denom, 4) if denom > 0 else 0.0
            if cs_m is not None:
                buckets[lvl]["cs"].append(cs_m)
            if is_m is not None:
                buckets[lvl]["is"].append(is_m)
            if fs_m is not None:
                buckets[lvl]["fs"].append(fs_m)
            if hm_m is not None:
                buckets[lvl]["hm"].append(float(hm_m))

        result["split_method"] = "explicit_label" if inferred_by_key else "positional_3x8"
        for lvl in ("L1", "L2", "L3"):
            b = buckets[lvl]
            if b["hm"] or b["cs"]:
                result["levels"][lvl] = {
                    "cs": _mean(b["cs"]),
                    "is": _mean(b["is"]),
                    "fs": _mean(b["fs"]),
                    "hm": _mean(b["hm"]),
                    "n": len(b["hm"]) or len(b["cs"]),
                }
    return result


def load_extra_payloads(paths: List[str]) -> Dict[str, Any]:
    merged: Dict[str, Any] = {}
    for p in paths:
        data = safe_read_json(p)
        if not isinstance(data, dict):
            continue
        for k, v in data.items():
            merged[k] = v
    return merged


def run_shard_mode(args: argparse.Namespace) -> int:
    gpu_name, gpu_mem_gb = detect_gpu_info()
    if args.gpu_name:
        gpu_name = args.gpu_name
    if args.gpu_mem_gb is not None:
        gpu_mem_gb = args.gpu_mem_gb

    machine_id = sanitize_id(args.machine_id, 40) if args.machine_id else auto_machine_id(gpu_name)
    stage = sanitize_id(args.stage or "custom", 24)
    task_key = sanitize_id(args.task_key or "unnamed_task", 64)
    now = utc_now_iso()

    if args.instance_id:
        instance_id = sanitize_id(args.instance_id, 96)
    else:
        ts_compact = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        instance_id = sanitize_id(f"{stage}__{task_key}__{ts_compact}_{uuid.uuid4().hex[:6]}", 96)

    shard_dir = os.path.join(SHARDS_DIR, machine_id)
    shard_path = os.path.join(shard_dir, f"{instance_id}.json")

    existing = safe_read_json(shard_path) or {}
    started_at = existing.get("started_at") or now

    eval_metrics = parse_easyedit_eval_dir(args.eval_dir, expected_concepts=args.expected_concepts)
    extra_payload = load_extra_payloads(args.extra_json or [])

    # Allow extra JSON to override judge_model or progress when EasyEdit eval_dir is not used
    judge_model = args.judge_model or eval_metrics.get("judge_model") or extra_payload.get("judge_model") or existing.get("judge_model")
    if judge_model:
        eval_metrics["judge_model"] = judge_model

    # Compute Theorem 1 verification if rq3_mahalanobis present
    theorem1_audit = existing.get("theorem1_audit")
    maha = extra_payload.get("rq3_mahalanobis")
    if isinstance(maha, dict):
        vr = maha.get("gatesteer_violation_rate")
        max_exc = maha.get("gatesteer_max_excess", 0.0)
        if vr is not None:
            theorem1_audit = {
                "violation_rate": float(vr),
                "max_excess": float(max_exc) if max_exc is not None else 0.0,
                "passed": (float(vr) == 0.0 and float(max_exc or 0.0) <= 1e-5),
            }

    # Duration calculation
    duration_sec = existing.get("duration_sec")
    try:
        t0 = dt.datetime.strptime(started_at, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
        t1 = dt.datetime.strptime(now, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
        duration_sec = max(0, int((t1 - t0).total_seconds()))
    except Exception:
        pass

    shard_doc = {
        "schema_version": "2.0.0",
        "instance_id": instance_id,
        "machine_id": machine_id,
        "hostname": socket.gethostname(),
        "gpu_name": gpu_name,
        "gpu_mem_gb": gpu_mem_gb,
        "git_commit": detect_git_commit(),
        "stage": stage,
        "task_key": task_key,
        "model": args.model or existing.get("model") or "",
        "layer": args.layer if args.layer is not None else existing.get("layer"),
        "domain": args.domain or existing.get("domain") or "",
        "method": args.method or existing.get("method") or "",
        "multiplier": args.multiplier if args.multiplier is not None else existing.get("multiplier"),
        "train_hparam": args.train_hparam or existing.get("train_hparam") or "",
        "apply_hparam": args.apply_hparam or existing.get("apply_hparam") or "",
        "status": args.status or existing.get("status") or "running",
        "exit_code": args.exit_code if args.exit_code is not None else existing.get("exit_code"),
        "started_at": started_at,
        "updated_at": now,
        "finished_at": now if args.status in ("completed", "failed") else existing.get("finished_at"),
        "duration_sec": duration_sec,
        "command": args.command or existing.get("command") or "",
        "judge_model": judge_model,
        "notes": args.notes or existing.get("notes") or "",
        "metrics": eval_metrics,
        "extra": {**(existing.get("extra") or {}), **extra_payload},
        "theorem1_audit": theorem1_audit,
        "log_tail": tail_file(args.log_file) if args.log_file else existing.get("log_tail", ""),
    }

    atomic_write_json(shard_path, shard_doc)
    rel_path = os.path.relpath(shard_path, os.path.dirname(SCRIPT_DIR))
    print(f"[collector] shard written: {rel_path} (machine={machine_id}, status={shard_doc['status']})")
    return 0


def _instance_sort_key(inst: Dict[str, Any]) -> Tuple[int, str]:
    status_rank = {"completed": 3, "running": 2, "failed": 1}.get(inst.get("status", ""), 0)
    return (status_rank, inst.get("updated_at") or inst.get("started_at") or "")


def _extract_method_entry(inst: Dict[str, Any], method: str) -> Optional[Dict[str, Any]]:
    # Case A: shard itself is for a single method and has EasyEdit eval metrics
    metrics = inst.get("metrics") or {}
    if inst.get("method") == method and metrics.get("overall"):
        return {
            "instance_id": inst["instance_id"],
            "machine_id": inst["machine_id"],
            "gpu_name": inst.get("gpu_name"),
            "updated_at": inst.get("updated_at"),
            "judge_model": inst.get("judge_model"),
            "overall": metrics.get("overall"),
            "levels": metrics.get("levels"),
        }
    # Case B: shard carries multi-method rq1_results map in extra
    extra = inst.get("extra") or {}
    rq1_map = extra.get("rq1_methods")
    if isinstance(rq1_map, dict) and method in rq1_map:
        mval = rq1_map[method]
        return {
            "instance_id": inst["instance_id"],
            "machine_id": inst["machine_id"],
            "gpu_name": inst.get("gpu_name"),
            "updated_at": inst.get("updated_at"),
            "judge_model": inst.get("judge_model"),
            "overall": mval.get("overall"),
            "levels": mval.get("levels"),
        }
    return None


def build_dashboard_bundle(shards_dir: str = SHARDS_DIR, verify: bool = False) -> Dict[str, Any]:
    catalog = safe_read_json(CATALOG_PATH) or {"stages": [], "tasks": [], "models": {}, "domains": [], "main_methods": []}
    selection_doc = safe_read_json(SELECTION_PATH) or {"selections": {}}
    active_selections: Dict[str, str] = selection_doc.get("selections") or {}

    # One level is data/shards/<machine>/<file>.json.
    # Two levels is result_backups/<branch>/<machine>/<file>.json.
    shard_files = sorted(
        path
        for pattern in (
            os.path.join(shards_dir, "*", "*.json"),
            os.path.join(shards_dir, "*", "*", "*.json"),
        )
        for path in glob.glob(pattern)
        if os.path.basename(path) != "_state.json"
    )
    all_shards: List[Dict[str, Any]] = []
    invalid_files: List[str] = []
    for sp in shard_files:
        doc = safe_read_json(sp)
        if isinstance(doc, dict) and doc.get("instance_id") and doc.get("machine_id"):
            doc["_rel_path"] = os.path.relpath(sp, DATA_DIR)
            all_shards.append(doc)
        else:
            invalid_files.append(sp)

    # Sort newest first
    all_shards.sort(key=lambda x: x.get("updated_at") or x.get("started_at") or "", reverse=True)

    # 2. Build machine summary wall
    machines_map: Dict[str, Dict[str, Any]] = {}
    for sh in all_shards:
        mid = sh["machine_id"]
        if mid not in machines_map:
            machines_map[mid] = {
                "machine_id": mid,
                "hostname": sh.get("hostname") or mid,
                "gpu_name": sh.get("gpu_name") or "Unknown",
                "gpu_mem_gb": sh.get("gpu_mem_gb"),
                "last_seen": sh.get("updated_at") or sh.get("started_at"),
                "total_runs": 0,
                "running": 0,
                "completed": 0,
                "failed": 0,
                "tasks": set(),
            }
        m = machines_map[mid]
        m["total_runs"] += 1
        st = sh.get("status", "running")
        if st in ("running", "completed", "failed"):
            m[st] += 1
        if sh.get("task_key"):
            m["tasks"].add(sh["task_key"])
        if (sh.get("updated_at") or "") > (m["last_seen"] or ""):
            m["last_seen"] = sh.get("updated_at")
            if sh.get("gpu_name"):
                m["gpu_name"] = sh["gpu_name"]
                m["gpu_mem_gb"] = sh.get("gpu_mem_gb")

    machines = []
    for m in machines_map.values():
        m["tasks"] = sorted(m["tasks"])
        machines.append(m)
    machines.sort(key=lambda x: x.get("last_seen") or "", reverse=True)

    # 3. Group shards by logical task_key (preserving ALL machines & ALL runs)
    task_instances: Dict[str, List[Dict[str, Any]]] = {}
    for sh in all_shards:
        tk = sh.get("task_key") or "custom"
        task_instances.setdefault(tk, []).append(sh)

    tasks_runtime: Dict[str, Dict[str, Any]] = {}
    multi_machine_task_count = 0
    for tk, insts in task_instances.items():
        insts_sorted = sorted(insts, key=_instance_sort_key, reverse=True)
        unique_machines = sorted({x["machine_id"] for x in insts_sorted})
        if len(unique_machines) > 1:
            multi_machine_task_count += 1
        selected_id = active_selections.get(tk)
        valid_ids = {x["instance_id"] for x in insts_sorted}
        if selected_id not in valid_ids:
            selected_id = insts_sorted[0]["instance_id"]
        tasks_runtime[tk] = {
            "task_key": tk,
            "run_count": len(insts_sorted),
            "machines": unique_machines,
            "machine_count": len(unique_machines),
            "has_multi_machine": len(unique_machines) > 1,
            "has_multi_runs": len(insts_sorted) > 1,
            "default_active_instance_id": selected_id,
            "instance_ids": [x["instance_id"] for x in insts_sorted],
        }

    # 4. Cross-machine judge consistency & Theorem 1 & Go/No-Go audits
    judge_models_seen: Dict[str, List[str]] = {}
    theorem1_checks: List[Dict[str, Any]] = []
    for sh in all_shards:
        jm = sh.get("judge_model")
        if jm:
            judge_models_seen.setdefault(str(jm), []).append(sh["instance_id"])
        t1 = sh.get("theorem1_audit")
        if isinstance(t1, dict):
            theorem1_checks.append(
                {
                    "instance_id": sh["instance_id"],
                    "machine_id": sh["machine_id"],
                    "violation_rate": t1.get("violation_rate"),
                    "max_excess": t1.get("max_excess"),
                    "passed": bool(t1.get("passed")),
                }
            )

    legacy_judge_detected = any(
        "gpt-4" in jm.lower() or "gpt-5" in jm.lower() for jm in judge_models_seen.keys()
    )
    judge_consistent = (len(judge_models_seen) == 1) and (not legacy_judge_detected)
    judge_status = (
        "pending"
        if not judge_models_seen
        else ("pass" if judge_consistent else "fail")
    )

    theorem1_status = (
        "pending"
        if not theorem1_checks
        else ("pass" if all(c["passed"] for c in theorem1_checks) else "fail")
    )

    # Stage 0 Go/No-Go automatic check on Gemma-2-2B personality
    def _best_hm_for(task_key_name: str, method_name: str) -> Optional[float]:
        insts = task_instances.get(task_key_name, [])
        for inst in sorted(insts, key=_instance_sort_key, reverse=True):
            entry = _extract_method_entry(inst, method_name)
            if entry and entry.get("overall") and entry["overall"].get("hm") is not None:
                return float(entry["overall"]["hm"])
        return None

    s0_gate = _best_hm_for("stage0__2b_personality_ablation_gatesteer", "gate_steer")
    s0_caa = _best_hm_for("stage0__2b_personality_ablation_caa", "caa")
    s0_l2 = _best_hm_for("stage0__2b_personality_ablation_l2", "gate_steer_l2")
    s0_notr = _best_hm_for("stage0__2b_personality_ablation_no_tr", "gate_steer_no_tr")

    if s0_gate is None or s0_caa is None:
        go_nogo = {
            "status": "pending",
            "reason": "等待 Stage 0 完成完整 GateSteer 与开环 CAA 在 Gemma-2-2B personality 上的评测。",
            "scores": {"gate_steer": s0_gate, "caa": s0_caa, "l2": s0_l2, "no_tr": s0_notr},
        }
    else:
        beats_caa = s0_gate > s0_caa
        beats_l2 = (s0_l2 is None) or (s0_gate > s0_l2)
        beats_notr = (s0_notr is None) or (s0_gate > s0_notr)
        if beats_caa and beats_l2 and beats_notr:
            go_nogo = {
                "status": "pass",
                "reason": f"GO: GateSteer HM ({s0_gate:.3f}) 稳定高于 CAA ({s0_caa:.3f})"
                + (f"、L2 球 ({s0_l2:.3f})" if s0_l2 is not None else "")
                + (f" 与无置信域 ({s0_notr:.3f})" if s0_notr is not None else "")
                + "，可放行租用 24G+ 单卡进入 Stage 1B。",
                "scores": {"gate_steer": s0_gate, "caa": s0_caa, "l2": s0_l2, "no_tr": s0_notr},
            }
        else:
            go_nogo = {
                "status": "warn",
                "reason": f"NO-GO 诊断: GateSteer HM ({s0_gate:.3f}) 尚未全面超越对照 (CAA={s0_caa:.3f}, L2={s0_l2}, no_tr={s0_notr})，建议先排查 q / tau / k_i 再租卡。",
                "scores": {"gate_steer": s0_gate, "caa": s0_caa, "l2": s0_l2, "no_tr": s0_notr},
            }

    # 5. Collect Table 8 latency grouped strictly by (machine_id, gpu_name)
    latency_by_machine: Dict[str, List[Dict[str, Any]]] = {}
    for sh in all_shards:
        lat = (sh.get("extra") or {}).get("rq4_latency")
        if isinstance(lat, dict) and lat.get("rows"):
            key = f"{sh['machine_id']} ({sh.get('gpu_name', 'Unknown')})"
            latency_by_machine.setdefault(key, []).append(
                {
                    "instance_id": sh["instance_id"],
                    "machine_id": sh["machine_id"],
                    "gpu_name": sh.get("gpu_name"),
                    "updated_at": sh.get("updated_at"),
                    "model": sh.get("model"),
                    "rows": lat.get("rows"),
                }
            )

    bundle = {
        "schema_version": "2.0.0",
        "generated_at": utc_now_iso(),
        "catalog": catalog,
        "active_selections": active_selections,
        "summary": {
            "total_shards": len(all_shards),
            "invalid_shards": len(invalid_files),
            "machine_count": len(machines),
            "multi_machine_task_count": multi_machine_task_count,
            "running_count": sum(1 for s in all_shards if s.get("status") == "running"),
            "completed_count": sum(1 for s in all_shards if s.get("status") == "completed"),
            "failed_count": sum(1 for s in all_shards if s.get("status") == "failed"),
        },
        "audits": {
            "judge": {
                "status": judge_status,
                "models_seen": judge_models_seen,
                "legacy_judge_detected": legacy_judge_detected,
            },
            "theorem1": {
                "status": theorem1_status,
                "checks": theorem1_checks,
            },
            "go_nogo": go_nogo,
        },
        "machines": machines,
        "tasks_runtime": tasks_runtime,
        "latency_by_machine": latency_by_machine,
        "shards": all_shards,
    }

    if not verify:
        atomic_write_json(BUNDLE_JSON_PATH, bundle)
        js_payload = (
            "// Auto-generated locally by exp_dashboard/collector.py --build-dashboard\n"
            "// Do NOT commit this derived file from GPU servers; commit shards/<machine>/<instance>.json only.\n"
            f"window.GATESTEER_DATA = {json.dumps(bundle, ensure_ascii=False)};\n"
        )
        atomic_write_text(BUNDLE_JS_PATH, js_payload)
        print(
            f"[collector] dashboard built: {len(all_shards)} shards across {len(machines)} machine(s) "
            f"-> {os.path.relpath(BUNDLE_JS_PATH, os.path.dirname(SCRIPT_DIR))}"
        )
    else:
        print(
            f"[collector] verify OK: {len(all_shards)} valid shards, "
            f"{len(invalid_files)} invalid, {len(machines)} machine(s), "
            f"judge={judge_status}, theorem1={theorem1_status}"
        )
    return bundle


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="GateSteer Multi-Machine Experiment Collector")
    p.add_argument("--mode", choices=["shard", "build"], default="build", help="Operation mode")
    p.add_argument("--build-dashboard", action="store_true", help="Alias for --mode build")
    p.add_argument("--verify", action="store_true", help="Verify shards without writing dashboard_data.js")
    p.add_argument("--shards-dir", default=SHARDS_DIR, help="Override shards directory (for testing)")

    # Shard mode args
    p.add_argument("--machine-id", default="", help="Unique machine identifier (defaults to auto-detected)")
    p.add_argument("--instance-id", default="", help="Unique run instance identifier (defaults to auto-generated)")
    p.add_argument("--stage", default="stage0", help="Stage id: stage0 / stage1a / stage1b / stage2")
    p.add_argument("--task-key", default="", help="Logical task_key from task_catalog.json")
    p.add_argument("--model", default="", help="Model name, e.g. gemma-2-2b-it or Qwen2.5-7B-Instruct")
    p.add_argument("--layer", type=int, default=None, help="Intervention layer")
    p.add_argument("--domain", default="", help="SteerEval domain")
    p.add_argument("--method", default="", help="Method name")
    p.add_argument("--multiplier", type=int, default=None, help="Steering multiplier")
    p.add_argument("--train-hparam", default="", help="Per-job generate yaml path")
    p.add_argument("--apply-hparam", default="", help="Per-job apply yaml path")
    p.add_argument("--status", choices=["running", "completed", "failed"], default="running")
    p.add_argument("--exit-code", type=int, default=None)
    p.add_argument("--eval-dir", default="", help="EasyEdit generation/evaluation output directory")
    p.add_argument("--extra-json", action="append", default=[], help="Optional extra metrics JSON path(s)")
    p.add_argument("--judge-model", default="", help="Explicit judge model snapshot name")
    p.add_argument("--expected-concepts", type=int, default=24)
    p.add_argument("--command", default="", help="Full command string")
    p.add_argument("--log-file", default="", help="Path to job log file")
    p.add_argument("--gpu-name", default="", help="Override GPU name")
    p.add_argument("--gpu-mem-gb", type=float, default=None, help="Override GPU memory (GB)")
    p.add_argument("--notes", default="", help="Optional run notes")
    return p


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.build_dashboard or args.mode == "build":
        build_dashboard_bundle(shards_dir=args.shards_dir, verify=args.verify)
        return 0
    return run_shard_mode(args)


if __name__ == "__main__":
    sys.exit(main())
