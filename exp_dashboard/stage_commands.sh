#!/usr/bin/env bash
# ==============================================================================
# GateSteer Stage-by-Stage Launcher (aligned 100% with GateSteer完整实验方案.md)
# ==============================================================================
# Every command runs through exp_dashboard/run_and_sync.sh so that every GPU
# server pushes ONLY its own shard to GitHub (zero overwrite across machines).
#
# Environment variables (recommended):
#   export GATESTEER_MACHINE_ID="colab-t4-01"   # or autodl-4090-01
#   export GPU=0
#   export EVAL_API_BASE="https://api.deepseek.com"
#   export EVAL_API_KEY="your_deepseek_api_key"
#   export EVAL_MODEL="deepseek-chat"
#
# Examples:
#   ./exp_dashboard/stage_commands.sh stage0_tr
#   ./exp_dashboard/stage_commands.sh stage0_variant gate_steer
#   ./exp_dashboard/stage_commands.sh stage1b_domain language_features
#   DRY_RUN=1 ./exp_dashboard/stage_commands.sh stage0_caa
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUNNER="${SCRIPT_DIR}/run_and_sync.sh"

GPU="${GPU:-0}"
GEN_OUT_2B="${GEN_OUT_2B:-f_gatesteer_final_t4}"
GEN_OUT_7B="${GEN_OUT_7B:-f_gatesteer_final_7b}"
EXTRA_RUNNER_ARGS=()
[[ "${DRY_RUN:-0}" == "1" ]] && EXTRA_RUNNER_ARGS+=(--dry-run)
[[ "${NO_PUSH:-0}" == "1" ]] && EXTRA_RUNNER_ARGS+=(--no-push)
[[ -n "${GATESTEER_MACHINE_ID:-}" ]] && EXTRA_RUNNER_ARGS+=(--machine "${GATESTEER_MACHINE_ID}")

usage() {
  cat <<'EOF'
Usage: ./exp_dashboard/stage_commands.sh <subcommand> [arg]

Stage 0 (T4 16GB, Gemma-2-2B-it Layer 20, float16):
  stage0_tr                          Precompute 2B Mahalanobis trust region (r_max=128)
  stage0_caa                         Run 2B personality CAA vector + valid/test eval
  stage0_variant <variant>           Run 2B Personality ablation variant:
                                     gate_steer | gate_steer_no_tr | gate_steer_no_ki | gate_steer_l2 | gate_steer_pos
  stage0_sensitivity                 Run 2B Personality q/r sensitivity sweep (Figure 5)

Stage 1A (T4 16GB, Gemma-2-2B-it Layer 20, float16):
  stage1a_domain <domain>            Run 6-row main table on domain (language_features|personality|sentiment)
  stage1a_rq2                        Run 2B MMLU 570 + offline PPL/rep-3 (Table 5 2B column)
  stage1a_plugplay                   Run 2B Personality single-domain plug-and-play (CAA/RePS/SPLIT + GateSteer)

Stage 1B (24G-48G GPU, Qwen2.5-7B-Instruct Layer 14, bfloat16):
  stage1b_tr                         Precompute 7B Mahalanobis trust region (r=64)
  stage1b_domain <domain>            Run 7B 6-row main table on domain (language_features|personality|sentiment)
  stage1b_rq3                        RQ3 logs are written during 7B test-set generation

Stage 2 (24G-48G GPU, Qwen2.5-7B-Instruct Layer 14, bfloat16):
  stage2_rq2                         Run 7B 9-concept MMLU 570 + 4-level stress curve + PPL/rep-3
  stage2_plugplay                    Alias of stage1a_plugplay (2B Personality plug-and-play)
  stage2_latency                     Run 7B latency (ms/token) & extra VRAM (MB) benchmark (Table 8)

Environment flags:
  GATESTEER_MACHINE_ID=<name>        Distinguish machines cleanly (e.g. colab-t4-01, autodl-4090-02)
  DRY_RUN=1                          Dry-run wrapper without executing heavy GPU job or pushing
  NO_PUSH=1                          Write shard locally only
EOF
}

if [[ $# -lt 1 ]]; then
  usage
  exit 1
fi

SUBCMD="$1"
shift || true

case "${SUBCMD}" in
  stage0_tr)
    "${RUNNER}" "${EXTRA_RUNNER_ARGS[@]}" \
      --stage stage0 --task-key stage0__trust_region_2b \
      --model gemma-2-2b-it --layer 20 --domain all --method precompute_tr \
      --expected-concepts 1 \
      -- bash -c "cd '${REPO_ROOT}/examples' && CUDA_VISIBLE_DEVICES=${GPU} python precompute_trust_region.py --model ../hf_models/gemma-2-2b-it --dtype float16 --layer 20 --rank 128 --quantiles 0.85 0.90 0.95 0.99 --prompts_dir data/SteerEval --num_prompts 600 --out_path vectors/gemma-2-2b-it/trust_region_layer_20.pt"
    ;;

  stage0_caa)
    EVAL_DIR="${REPO_ROOT}/examples/generation/gemma-2-2b-it/SteerEval/personality/${GEN_OUT_2B}/caa/layer_20_multip_0"
    "${RUNNER}" "${EXTRA_RUNNER_ARGS[@]}" \
      --stage stage0 --task-key stage0__2b_personality_ablation_caa \
      --model gemma-2-2b-it --layer 20 --domain personality --method caa \
      --eval-dir "${EVAL_DIR}" --expected-concepts 24 \
      -- bash -c "cd '${REPO_ROOT}/examples' && ./steer_eval.sh --gpu=${GPU} --model=gemma-2-2b-it --method=caa --dataset=SteerEval/personality --generate_vector=true --generate_response=false --generate_orig_output=false --evaluate=false --layers=20 --multipliers=0 --exp=test --gen_out_path=${GEN_OUT_2B} --vllm_enable=false && ./steer_eval.sh --gpu=${GPU} --model=gemma-2-2b-it --method=caa --dataset=SteerEval/personality --generate_vector=false --generate_response=true --generate_orig_output=false --evaluate=true --layers=20 --use_best_multip=true --exp=test --gen_out_path=${GEN_OUT_2B} --vllm_enable=false"
    ;;

  stage0_variant)
    VARIANT="${1:?Missing variant name (e.g. gate_steer, gate_steer_no_tr, gate_steer_no_ki, gate_steer_l2, gate_steer_pos)}"
    case "${VARIANT}" in
      gate_steer) TASK_KEY="stage0__2b_personality_ablation_gatesteer" ;;
      gate_steer_no_tr) TASK_KEY="stage0__2b_personality_ablation_no_tr" ;;
      gate_steer_no_ki) TASK_KEY="stage0__2b_personality_ablation_no_ki" ;;
      gate_steer_l2) TASK_KEY="stage0__2b_personality_ablation_l2" ;;
      gate_steer_pos) TASK_KEY="stage0__2b_personality_ablation_pos" ;;
      *) echo "Unknown variant: ${VARIANT}" >&2; exit 2 ;;
    esac
    EVAL_DIR="${REPO_ROOT}/examples/generation/gemma-2-2b-it/SteerEval/personality/${GEN_OUT_2B}/${VARIANT}/layer_20_multip_1"
    "${RUNNER}" "${EXTRA_RUNNER_ARGS[@]}" \
      --stage stage0 --task-key "${TASK_KEY}" \
      --model gemma-2-2b-it --layer 20 --domain personality --method "${VARIANT}" \
      --eval-dir "${EVAL_DIR}" --expected-concepts 24 \
      -- bash -c "cd '${REPO_ROOT}/examples' && ./steer_eval.sh --gpu=${GPU} --model=gemma-2-2b-it --method=${VARIANT} --dataset=SteerEval/personality --generate_vector=false --generate_response=true --generate_orig_output=false --evaluate=true --layers=20 --multipliers=1 --exp=test --gen_out_path=${GEN_OUT_2B} --vllm_enable=false"
    ;;

  stage0_sensitivity)
    EXTRA_PATH="${REPO_ROOT}/exp_dashboard/raw_inputs/stage0_sensitivity_2b.json"
    "${RUNNER}" "${EXTRA_RUNNER_ARGS[@]}" \
      --stage stage0 --task-key stage0__2b_personality_sensitivity \
      --model gemma-2-2b-it --layer 20 --domain personality --method sensitivity \
      --extra-json "${EXTRA_PATH}" --expected-concepts 24 \
      -- bash -c "cd '${REPO_ROOT}/examples' && CUDA_VISIBLE_DEVICES=${GPU} python eval_gatesteer_sensitivity.py --model ../hf_models/gemma-2-2b-it --dtype float16 --layer 20 --dataset SteerEval/personality --out_json '${EXTRA_PATH}'"
    ;;

  stage1a_domain)
    DOMAIN="${1:?Missing domain (language_features|personality|sentiment)}"
    TASK_KEY="stage1a__2b_${DOMAIN}"
    [[ "${DOMAIN}" == "personality" ]] && TASK_KEY="stage1a__2b_personality_remaining"
    EXTRA_PATH="${REPO_ROOT}/exp_dashboard/raw_inputs/stage1a_2b_${DOMAIN}.json"
    "${RUNNER}" "${EXTRA_RUNNER_ARGS[@]}" \
      --stage stage1a --task-key "${TASK_KEY}" \
      --model gemma-2-2b-it --layer 20 --domain "${DOMAIN}" --method all_6_methods \
      --extra-json "${EXTRA_PATH}" --expected-concepts 24 \
      -- bash -c "cd '${REPO_ROOT}/examples' && CUDA_VISIBLE_DEVICES=${GPU} python run_gatesteer_main_domain.py --model gemma-2-2b-it --dtype float16 --layer 20 --domain ${DOMAIN} --gen_out_path ${GEN_OUT_2B} --summary_json '${EXTRA_PATH}'"
    ;;

  stage1a_rq2)
    EXTRA_PATH="${REPO_ROOT}/exp_dashboard/raw_inputs/stage1a_2b_rq2.json"
    "${RUNNER}" "${EXTRA_RUNNER_ARGS[@]}" \
      --stage stage1a --task-key stage1a__2b_mmlu_ppl \
      --model gemma-2-2b-it --layer 20 --domain 9_concepts --method all_6_methods \
      --extra-json "${EXTRA_PATH}" --expected-concepts 9 \
      -- bash -c "cd '${REPO_ROOT}/examples' && CUDA_VISIBLE_DEVICES=${GPU} python eval_gatesteer_rq2.py --model ../hf_models/gemma-2-2b-it --dtype float16 --layer 20 --seed 42 --out_json '${EXTRA_PATH}'"
    ;;

  stage1a_plugplay|stage2_plugplay)
    EXTRA_PATH="${REPO_ROOT}/exp_dashboard/raw_inputs/stage1a_2b_plugplay.json"
    "${RUNNER}" "${EXTRA_RUNNER_ARGS[@]}" \
      --stage stage1a --task-key stage1a__2b_rq4_plugplay \
      --model gemma-2-2b-it --layer 20 --domain personality --method plug_and_play \
      --extra-json "${EXTRA_PATH}" --expected-concepts 24 \
      -- bash -c "cd '${REPO_ROOT}/examples' && CUDA_VISIBLE_DEVICES=${GPU} python eval_gatesteer_plugplay.py --model ../hf_models/gemma-2-2b-it --dtype float16 --layer 20 --domain personality --out_json '${EXTRA_PATH}'"
    ;;

  stage1b_tr)
    "${RUNNER}" "${EXTRA_RUNNER_ARGS[@]}" \
      --stage stage1b --task-key stage1b__trust_region_7b \
      --model Qwen2.5-7B-Instruct --layer 14 --domain all --method precompute_tr \
      --expected-concepts 1 \
      -- bash -c "cd '${REPO_ROOT}/examples' && CUDA_VISIBLE_DEVICES=${GPU} python precompute_trust_region.py --model ../hf_models/Qwen2.5-7B-Instruct --dtype bfloat16 --layer 14 --rank 128 --quantiles 0.85 0.90 0.95 0.99 --prompts_dir data/SteerEval --num_prompts 600 --out_path vectors/Qwen2.5-7B-Instruct/trust_region_layer_14.pt"
    ;;

  stage1b_domain)
    DOMAIN="${1:?Missing domain (language_features|personality|sentiment)}"
    EXTRA_PATH="${REPO_ROOT}/exp_dashboard/raw_inputs/stage1b_7b_${DOMAIN}.json"
    "${RUNNER}" "${EXTRA_RUNNER_ARGS[@]}" \
      --stage stage1b --task-key "stage1b__7b_${DOMAIN}" \
      --model Qwen2.5-7B-Instruct --layer 14 --domain "${DOMAIN}" --method all_6_methods \
      --extra-json "${EXTRA_PATH}" --expected-concepts 24 \
      -- bash -c "cd '${REPO_ROOT}/examples' && CUDA_VISIBLE_DEVICES=${GPU} python run_gatesteer_main_domain.py --model Qwen2.5-7B-Instruct --dtype bfloat16 --layer 14 --domain ${DOMAIN} --gen_out_path ${GEN_OUT_7B} --summary_json '${EXTRA_PATH}'"
    ;;

  stage1b_rq3)
    EXTRA_PATH="${REPO_ROOT}/exp_dashboard/raw_inputs/stage1b_7b_rq3.json"
    "${RUNNER}" "${EXTRA_RUNNER_ARGS[@]}" \
      --stage stage1b --task-key stage1b__7b_rq3_mechanism \
      --model Qwen2.5-7B-Instruct --layer 14 --domain language_features --method rq3_hooks \
      --extra-json "${EXTRA_PATH}" --expected-concepts 9 \
      -- bash -c "echo 'RQ3 decode logs are written during test-set generation; no separate collector.'"
    ;;

  stage2_rq2)
    EXTRA_PATH="${REPO_ROOT}/exp_dashboard/raw_inputs/stage2_7b_rq2.json"
    "${RUNNER}" "${EXTRA_RUNNER_ARGS[@]}" \
      --stage stage2 --task-key stage2__7b_rq2_mmlu_stress \
      --model Qwen2.5-7B-Instruct --layer 14 --domain 9_concepts --method all_6_methods \
      --extra-json "${EXTRA_PATH}" --expected-concepts 9 \
      -- bash -c "cd '${REPO_ROOT}/examples' && CUDA_VISIBLE_DEVICES=${GPU} python eval_gatesteer_rq2.py --model ../hf_models/Qwen2.5-7B-Instruct --dtype bfloat16 --layer 14 --seed 42 --stress_levels 4 --out_json '${EXTRA_PATH}'"
    ;;

  stage2_latency)
    EXTRA_PATH="${REPO_ROOT}/exp_dashboard/raw_inputs/stage2_7b_latency.json"
    "${RUNNER}" "${EXTRA_RUNNER_ARGS[@]}" \
      --stage stage2 --task-key stage2__7b_rq4_latency \
      --model Qwen2.5-7B-Instruct --layer 14 --domain benchmark --method latency_bench \
      --extra-json "${EXTRA_PATH}" --expected-concepts 1 \
      -- bash -c "cd '${REPO_ROOT}/examples' && CUDA_VISIBLE_DEVICES=${GPU} python bench_gatesteer_latency.py --model ../hf_models/Qwen2.5-7B-Instruct --dtype bfloat16 --layer 14 --num_prompts 80 --max_new_tokens 128 --out_json '${EXTRA_PATH}'"
    ;;

  *)
    echo "[stage_commands] Unknown subcommand: ${SUBCMD}" >&2
    usage
    exit 2
    ;;
esac
