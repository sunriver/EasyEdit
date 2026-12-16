"""Fit one trust region from unguided decode residuals.

Reads training questions only, skips the prompt prefill, and writes
``vectors/{model}/trust_region_layer_{l}.pt``. No judge, no test split.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

EXAMPLES_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXAMPLES_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from steer.models.get_model import get_model
from steer.utils.templates import build_model_input
from steer.utils.trust_region import DEFAULT_QUANTILES, fit_trust_region

DOMAINS = ("language_features", "personality", "sentiment")


class _HParams:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def load_train_questions(prompts_dir: Path, num_prompts: int) -> list[str]:
    seen = []
    seen_set = set()
    for domain in DOMAINS:
        path = prompts_dir / domain / "train.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing training split: {path}")
        with path.open("r", encoding="utf-8") as f:
            rows = json.load(f)
        for row in rows:
            question = str(row.get("question", "")).strip()
            if not question or question in seen_set:
                continue
            seen_set.add(question)
            seen.append(question)
            if len(seen) >= num_prompts:
                return seen
    if not seen:
        raise RuntimeError(f"no questions found under {prompts_dir}")
    print(f"only {len(seen)} unique training questions, fewer than {num_prompts}")
    return seen


def collect_decode_residuals(wrapper, tokenizer, questions: list[str], layer: int, max_new_tokens: int) -> torch.Tensor:
    layers = wrapper._decoder_layers()
    if layer < 0 or layer >= len(layers):
        raise IndexError(f"layer {layer} is outside 0..{len(layers) - 1}")
    block = layers[layer]
    bucket: list[torch.Tensor] = []

    def _keep_decode(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden.ndim == 3 and hidden.shape[1] == 1:
            bucket.append(hidden[0, 0].detach().to(dtype=torch.float32, device="cpu"))
        elif hidden.ndim == 2 and hidden.shape[0] == 1:
            bucket.append(hidden[0].detach().to(dtype=torch.float32, device="cpu"))

    handle = block.register_forward_hook(_keep_decode)
    try:
        for index, question in enumerate(questions, start=1):
            text = build_model_input(question, tokenizer, use_chat_template=True)
            inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False)
            inputs = {key: value.to(wrapper.device) for key, value in inputs.items()}
            with torch.no_grad():
                wrapper.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                )
            if index == 1 or index % 20 == 0 or index == len(questions):
                print(f"prompt {index}/{len(questions)}, decode tokens {len(bucket)}")
    finally:
        handle.remove()
    if not bucket:
        raise RuntimeError("no decode residuals were collected; generation never ran a length-1 step")
    return torch.stack(bucket, dim=0)


def main():
    parser = argparse.ArgumentParser(description="Fit a GateSteer trust region from unguided train prompts.")
    parser.add_argument("--model", required=True, help="Local model directory or hub id.")
    parser.add_argument("--dtype", default="float16", choices=("float16", "bfloat16", "float32"))
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--quantiles", type=float, nargs="+", default=list(DEFAULT_QUANTILES))
    parser.add_argument("--prompts_dir", default="data/SteerEval")
    parser.add_argument("--num_prompts", type=int, default=600)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out_path", default=None)
    args = parser.parse_args()

    prompts_dir = Path(args.prompts_dir)
    if not prompts_dir.is_absolute():
        prompts_dir = EXAMPLES_DIR / prompts_dir
    questions = load_train_questions(prompts_dir, args.num_prompts)
    print(f"using {len(questions)} unique training questions from {prompts_dir}")

    hparams = _HParams(
        model_name_or_path=args.model,
        dtype=args.dtype,
        use_cache=True,
        use_chat_template=True,
        device=args.device,
        vllm_enable=False,
        save_activations=False,
        override_model_weights_path=None,
    )
    wrapper, tokenizer = get_model(hparams)
    residuals = collect_decode_residuals(wrapper, tokenizer, questions, args.layer, args.max_new_tokens)
    print(f"collected {residuals.shape[0]} decode residuals of dim {residuals.shape[1]}")

    payload = fit_trust_region(residuals, rank=args.rank, quantiles=tuple(args.quantiles))
    model_name = Path(args.model).name
    out_path = Path(args.out_path) if args.out_path else Path("vectors") / model_name / f"trust_region_layer_{args.layer}.pt"
    if not out_path.is_absolute():
        out_path = EXAMPLES_DIR / out_path
    payload.update({
        "layer": args.layer,
        "model": model_name,
        "num_prompts": len(questions),
        "max_new_tokens": args.max_new_tokens,
    })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    print(
        f"wrote {out_path} rank={payload['rank']} default_rank={payload['default_rank']} "
        f"R={payload['R']:.4f} lambda={payload['lambda']:.4e} tokens={payload['num_tokens']}"
    )


if __name__ == "__main__":
    main()
