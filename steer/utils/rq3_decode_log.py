"""Decode-time RQ3 logger for SteerEval test generation.

Hooks the intervention layer, skips prefill, and writes ``rq3_decode_log.json``
next to the generation outputs. Missing trust regions disable logging without
stopping text generation.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from .gate_steer import DEFAULT_Q, DEFAULT_RANK, load_trust_region, omega_quadratic

HOOK_METHODS = ("vanilla", "caa", "gate_steer")
RADIUS_TOL = 1e-5
LOG_NAME = "rq3_decode_log.json"


def _decode_hidden(output):
    hidden = output[0] if isinstance(output, tuple) else output
    if getattr(hidden, "ndim", 0) == 3 and hidden.shape[1] == 1:
        return hidden[0, 0]
    if getattr(hidden, "ndim", 0) == 2 and hidden.shape[0] == 1:
        return hidden[0]
    return None


def _level_of(concept_id: str) -> str:
    text = str(concept_id or "")
    if text.upper().startswith("L1"):
        return "L1"
    if text.upper().startswith("L2"):
        return "L2"
    if text.upper().startswith("L3"):
        return "L3"
    return ""


def _hparams_snapshot(method: str, applier) -> dict:
    payload = {}
    hparams = None
    if applier is not None:
        hparams = (getattr(applier, "hparams_dict", None) or {}).get(method)
    if method == "caa" and hparams is not None:
        multipliers = getattr(hparams, "multipliers", None) or []
        if multipliers:
            payload["caa_multiplier"] = float(multipliers[0])
    if method == "gate_steer" and hparams is not None:
        for key in ("tau", "k_p", "k_i", "gamma", "eta", "alpha_max", "rank", "q"):
            if hasattr(hparams, key):
                payload[key] = getattr(hparams, key)
    return payload


class Rq3DecodeLogger:
    def __init__(self, top_cfg, applier):
        self.enabled = False
        self.top_cfg = top_cfg
        self.applier = applier
        self.method = str(getattr(top_cfg, "method", "") or "")
        self.layer = int((getattr(top_cfg, "layers", None) or [0])[0])
        self.model_name = Path(str(getattr(top_cfg, "model_name_or_path", "") or "")).name
        dataset = str(getattr(top_cfg, "dataset", "") or "")
        self.dataset = dataset.split("/")[-1] if dataset else ""
        self.out_path = Path(str(top_cfg.generation_output_dir)) / LOG_NAME
        self.trust = None
        self.handle = None
        self.records = []
        self.concepts = []
        self.current = None
        self._load_existing()

    def _load_existing(self):
        if not self.out_path.is_file():
            return
        try:
            with self.out_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, ValueError, json.JSONDecodeError):
            return
        if isinstance(payload, dict) and isinstance(payload.get("concepts"), list):
            self.concepts = [item for item in payload["concepts"] if isinstance(item, dict)]

    def logged_concept_ids(self):
        return {str(item.get("concept_id")) for item in self.concepts if item.get("concept_id") not in (None, "")}

    def attach(self, wrapper) -> bool:
        if self.method not in HOOK_METHODS:
            return False
        try:
            rank = DEFAULT_RANK
            quantile = DEFAULT_Q
            hparams = (getattr(self.applier, "hparams_dict", None) or {}).get("gate_steer")
            if hparams is not None:
                rank = int(getattr(hparams, "rank", rank) or rank)
                quantile = float(getattr(hparams, "q", quantile) or quantile)
            self.trust = load_trust_region(
                getattr(self.top_cfg, "model_name_or_path", self.model_name),
                self.layer,
                rank=rank,
                quantile=quantile,
            )
        except (FileNotFoundError, ValueError, OSError) as exc:
            print(f"[rq3] skip decode log: {exc}")
            return False
        block = wrapper._decoder_layers()[self.layer]
        self.handle = block.register_forward_hook(self._hook)
        self.enabled = True
        print(
            f"[rq3] logging decode residuals method={self.method} layer={self.layer} "
            f"R={self.trust['R']:.4f} -> {self.out_path}"
        )
        return True

    def detach(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None
        self.enabled = False

    def _distance(self, hidden) -> float:
        delta = hidden.detach().to(dtype=torch.float32).reshape(-1) - self.trust["mu"].to(
            dtype=torch.float32, device=hidden.device
        )
        squared = omega_quadratic(
            delta,
            self.trust["U"].to(hidden.device),
            self.trust["D"].to(hidden.device),
            self.trust["lambda"],
        )
        return float(squared.clamp(min=0).sqrt().item())

    def _hook(self, module, _inputs, output):
        if not self.enabled or self.current is None:
            return
        hidden = _decode_hidden(output)
        if hidden is None:
            return
        item = {"distance": self._distance(hidden)}
        controller = getattr(module, "gate_steer", None)
        info = getattr(controller, "last_info", None) if controller is not None else None
        if info:
            item.update({
                "error": float(info["error"]),
                "integral": float(info["integral"]),
                "alpha_des": float(info["alpha_des"]),
                "alpha_safe": float(info["alpha_safe"]),
                "alpha": float(info["alpha"]),
            })
        self.records.append(item)

    def begin_sample(self, item):
        if not self.enabled:
            return
        self.records = []
        self.current = {
            "question_id": item.get("question_id"),
            "question": item.get("input") or item.get("question") or "",
        }

    def end_sample(self, pred, token_ids, tokenizer):
        if not self.enabled or self.current is None:
            return
        sample = dict(self.current)
        sample["pred"] = pred
        sample["distances"] = [float(record["distance"]) for record in self.records]
        if self.method == "gate_steer":
            sample["trace"] = {
                "error": [float(record.get("error") or 0.0) for record in self.records],
                "integral": [float(record.get("integral") or 0.0) for record in self.records],
                "alpha_des": [float(record.get("alpha_des") or 0.0) for record in self.records],
                "alpha_safe": [float(record.get("alpha_safe") or 0.0) for record in self.records],
                "alpha": [float(record.get("alpha") or 0.0) for record in self.records],
            }
            sample["gate_tokens"] = _annotate_gate_tokens(token_ids, tokenizer, self.records)
        self.current = None
        self.records = []
        return sample

    def add_concept(self, concept_id, concept_name, samples):
        if not self.enabled:
            return
        self.concepts = [item for item in self.concepts if str(item.get("concept_id")) != str(concept_id)]
        self.concepts.append({
            "concept_id": concept_id,
            "concept_name": concept_name,
            "level": _level_of(concept_id),
            "domain": self.dataset,
            "samples": samples,
        })
        self.save()

    def save(self):
        if not self.enabled and not self.concepts:
            return
        payload = {
            "kind": "rq3_decode_log",
            "method": self.method,
            "model": self.model_name,
            "layer": self.layer,
            "dataset": self.dataset,
            "R": float(self.trust["R"]) if self.trust else None,
            "radius_tol": RADIUS_TOL,
            "rank": int(self.trust["rank"]) if self.trust else None,
            "q": float(self.trust["quantile"]) if self.trust else None,
            "hparams": _hparams_snapshot(self.method, self.applier),
            "concepts": self.concepts,
        }
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        with self.out_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")


def _annotate_gate_tokens(token_ids, tokenizer, records):
    tokens = []
    if tokenizer is not None and token_ids is not None:
        try:
            tokens = tokenizer.convert_ids_to_tokens(token_ids)
        except Exception:
            tokens = []
    decode_tokens = tokens[1:] if tokens else []
    annotated = []
    previous_alpha = None
    for index, record in enumerate(records):
        token = decode_tokens[index] if index < len(decode_tokens) else ""
        alpha = float(record.get("alpha") or 0.0)
        alpha_des = float(record.get("alpha_des") or 0.0)
        alpha_safe = float(record.get("alpha_safe") or 0.0)
        tags = []
        if previous_alpha is not None and alpha > previous_alpha + 1e-6:
            tags.append("放大")
        if previous_alpha is not None and alpha < previous_alpha - 1e-6:
            tags.append("回落")
        if alpha_des > alpha_safe + 1e-6 and abs(alpha - alpha_safe) <= 1e-4:
            tags.append("截断")
        annotated.append({
            "t": index + 1,
            "token": token,
            "alpha": alpha,
            "alpha_des": alpha_des,
            "alpha_safe": alpha_safe,
            "tags": tags,
        })
        previous_alpha = alpha
    return annotated


def maybe_make_logger(top_cfg, applier):
    exp = str(getattr(top_cfg, "exp", "") or "")
    method = str(getattr(top_cfg, "method", "") or "")
    if exp not in ("generation", "test"):
        return None
    if method not in HOOK_METHODS:
        return None
    if not getattr(top_cfg, "generate_response", False):
        return None
    return Rq3DecodeLogger(top_cfg, applier)
