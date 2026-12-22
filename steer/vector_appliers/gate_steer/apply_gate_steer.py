import os
from pathlib import Path

import torch

from .apply_gate_steer_hparam import ApplyGateSteerHyperParams
from ...utils.gate_steer import (
    GateSteerController,
    load_trust_region,
    unit_normalize,
)


def reset_gate_steer_layers(model, layers):
    decoder_layers = model._decoder_layers()
    for layer in layers:
        decoder_layers[layer].reset(method_name="gate_steer")
    if hasattr(model, "reset_gate_steer_state"):
        model.reset_gate_steer_state()


def _concept_cache_path(hparams: ApplyGateSteerHyperParams, layer: int) -> Path:
    load_dir = Path(hparams.steer_vector_load_dir or ".")
    concept_dir = load_dir.parent if load_dir.name == "caa_vector" else load_dir
    cache_dir = concept_dir / "gate_steer_stats"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"layer_{layer}.pt"


def _load_caa_vector(hparams: ApplyGateSteerHyperParams, layer: int, vector, device):
    if vector is not None:
        steering_vector = vector[f"layer_{layer}"]
        print(f"GateSteer direction: user input CAA vector for layer_{layer}")
    else:
        vector_path = os.path.join(hparams.steer_vector_load_dir, f"layer_{layer}.pt")
        if not os.path.isfile(vector_path):
            raise FileNotFoundError(
                f"GateSteer CAA vector not found at {vector_path}. "
                "Extract DiffMean vectors first; they are stored under caa_vector/."
            )
        steering_vector = torch.load(vector_path, map_location="cpu")
        print("GateSteer CAA vector path: ", vector_path)
    return unit_normalize(steering_vector).to(device=device)


def compute_concept_stats(model, train_dataset, layer: int, direction: torch.Tensor, hparams) -> dict:
    """Project positive reply-token activations onto unit ``v`` and return mu/sigma."""
    from ...datasets.caa_data import get_tokens_for_caa

    tokenizer = model.tokenizer
    pos_tokens_list, _ = get_tokens_for_caa(train_dataset, tokenizer, hparams)
    if not pos_tokens_list:
        raise RuntimeError("GateSteer concept stats need at least one positive training reply")

    projections = []
    v = direction.detach().to(dtype=torch.float32, device="cpu")
    was_training = model.model.training
    model.model.eval()
    try:
        for item in pos_tokens_list:
            model.reset_all()
            with torch.no_grad():
                model.get_logits(item["pos_tokens"])
            activations = model.get_last_activations(layer)
            if activations is None:
                raise RuntimeError(
                    f"GateSteer could not read layer {layer} activations while computing concept stats"
                )
            if activations.dim() == 2:
                activations = activations.unsqueeze(0)
            reply = activations[0, item["ques_tokens_len"] :, :].detach().to(dtype=torch.float32, device="cpu")
            if reply.numel() == 0:
                continue
            projections.append(reply @ v)
    finally:
        model.reset_all()
        if was_training:
            model.model.train()

    if not projections:
        raise RuntimeError("GateSteer concept stats collected no positive reply tokens")
    proj = torch.cat(projections, dim=0)
    mu = float(proj.mean().item())
    sigma = float(proj.std(unbiased=False).item()) if proj.numel() > 1 else 0.0
    return {
        "mu": mu,
        "sigma": sigma,
        "n_tokens": int(proj.numel()),
        "vector_checksum": float(v[: min(8, v.numel())].sum().item()),
    }


def load_or_compute_concept_stats(model, hparams, layer: int, direction: torch.Tensor) -> dict:
    cache_path = _concept_cache_path(hparams, layer)
    checksum = float(direction.detach().to(dtype=torch.float32, device="cpu")[:8].sum().item())
    if cache_path.is_file():
        cached = torch.load(cache_path, map_location="cpu")
        if abs(float(cached.get("vector_checksum", 0.0)) - checksum) < 1e-5:
            print(f"GateSteer concept stats cache: {cache_path}")
            return cached
        print(f"GateSteer concept stats cache stale, recomputing: {cache_path}")

    train_dataset = getattr(hparams, "train_dataset", None)
    if not train_dataset:
        raise RuntimeError(
            "GateSteer concept stats are missing and no training data was provided. "
            f"Expected cache at {cache_path}."
        )
    stats = compute_concept_stats(model, train_dataset, layer, direction, hparams)
    torch.save(stats, cache_path)
    print(
        f"GateSteer concept stats layer {layer}: mu={stats['mu']:.4f} "
        f"sigma={stats['sigma']:.4f} tokens={stats['n_tokens']} -> {cache_path}"
    )
    return stats


def apply_gate_steer(hparams: ApplyGateSteerHyperParams, pipline=None, vector=None):
    from ...models.get_model import get_model

    if getattr(hparams, "vllm_enable", False):
        print("GateSteer disables vLLM and uses HuggingFace generate.")
        hparams.vllm_enable = False

    device = hparams.device
    if pipline is None:
        model, _ = get_model(hparams)
    else:
        model = pipline
    if getattr(model, "VLLM_model", None) is not None:
        raise RuntimeError("GateSteer requires HuggingFace generate; turn vLLM off.")
    print("Apply GateSteer to model: {}".format(hparams.model_name_or_path))

    reset_gate_steer_layers(model, hparams.layers)
    model.reset_all()

    for layer in hparams.layers:
        direction = _load_caa_vector(hparams, layer, vector, device="cpu")
        stats = load_or_compute_concept_stats(model, hparams, layer, direction)
        z_star = float(stats["mu"]) + float(hparams.tau) * float(stats["sigma"])
        trust = load_trust_region(
            hparams.model_name_or_path,
            layer,
            rank=int(hparams.rank),
            quantile=float(hparams.q),
            explicit=hparams.trust_region_path,
        )
        print(
            f"GateSteer layer {layer}: z*={z_star:.4f} tau={hparams.tau} "
            f"R={trust['R']:.4f} rank={trust['rank']} trust={trust['path']}"
        )
        controller = GateSteerController(
            direction,
            z_star=z_star,
            trust_region=trust,
            k_p=hparams.k_p,
            k_i=hparams.k_i,
            gamma=hparams.gamma,
            eta=hparams.eta,
            alpha_max=hparams.alpha_max,
        ).to(model.device if getattr(model, "device", None) is not None else device)
        model.set_gate_steer(layer, controller)

    if hasattr(model, "reset_gate_steer_state"):
        model.reset_gate_steer_state()
    return model
