#!/bin/bash
# SteerEval GateSteer + DiffMean 运行脚本
# 说明：
#   - 方法固定为 gate_steer。模型、层、数据集由环境变量下发；未设置时使用下面的默认值。
#       GATESTEER_MODEL / GATESTEER_LAYER / GATESTEER_DATASET
#   - 方向复用 CAA 向量并在施加前单位化。倍率不参与闭式步长，输出目录固定为 layer_{layer}_gate。
#   - 置信域文件必须已存在：vectors/{model}/trust_region_layer_{layer}.pt
#       缺失时先运行 examples/precompute_trust_region.py。
#   - 以下环境变量控制生成与评分开关：
#       GATESTEER_GENERATE_RESPONSE: true（默认，新任务跑向量+文本生成）/ false（已完成任务跳过生成）
#       GATESTEER_CONTINUE_GENERATION: true（默认，复用已有 tmp 生成缓存）/ false（忽略缓存，强制重新生成文本）
#       GATESTEER_EVALUATE:          false（默认，不评分）/ true（只对测试集文本启用 LLM 裁判评分，不评验证集；需已配置 API_KEY 与 BASE_URL）
#       GATESTEER_EVAL_DIRS:         可选，已完成任务单独评分时传入的实际目录列表（以 : 分隔，相对仓库根目录），
#                                    传入后直接对这些真实目录评分，不再按本脚本固定路径拼接。
#       GATESTEER_EVAL_LEVELS:       可选，只评这些概览层级，例如 L1 或 L1,L3。未设置时评全部层级。
#   - 单独评分只读测试集目录，不使用方法、层、数据集、倍率或 yaml。
cd "$(dirname "$0")"
repo_root="$(cd .. && pwd)"
export PYTHONPATH="${repo_root}:${PYTHONPATH}"

# =========================
# 1. 生成配置：未设置时使用 gate_steer 默认值
# =========================
gpu=0
model="${GATESTEER_MODEL:-gemma-2-2b-it}"
layers="${GATESTEER_LAYER:-20}"
method=gate_steer
gen_out_path=f_steer_eval
dataset_name="${GATESTEER_DATASET:-language_features}"
dataset_name="${dataset_name#SteerEval/}"
datasets_list=("${dataset_name}")
# 倍率只用于兼容 steer_eval.sh 参数，不进入 GateSteer 步长。
multipliers_list=(1)

# =========================
# 2. 外部开关解析
# =========================
normalize_bool() {
    case "$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')" in
        1|true|yes|on) printf 'true' ;;
        0|false|no|off) printf 'false' ;;
        *) printf '%s' "$2" ;;
    esac
}

generate_response="$(normalize_bool "${GATESTEER_GENERATE_RESPONSE:-}" "true")"
continue_generation="$(normalize_bool "${GATESTEER_CONTINUE_GENERATION:-}" "true")"
evaluate="$(normalize_bool "${GATESTEER_EVALUATE:-}" "false")"
eval_model="${EVAL_MODEL:-deepseek-flash}"
python_bin="${PYTHON_BIN:-python3}"
steer_eval_bin="${STEER_EVAL_BIN:-./steer_eval.sh}"

trust_region_path="${repo_root}/vectors/${model}/trust_region_layer_${layers}.pt"
if [ ! -f "${trust_region_path}" ]; then
    trust_region_path="${repo_root}/examples/vectors/${model}/trust_region_layer_${layers}.pt"
fi

# =========================
# 3. 阶段函数
# =========================

require_trust_region() {
    if [ -f "${repo_root}/vectors/${model}/trust_region_layer_${layers}.pt" ] \
        || [ -f "${repo_root}/examples/vectors/${model}/trust_region_layer_${layers}.pt" ]; then
        return 0
    fi
    echo "[run_steer_eval_gate_steer] missing trust region: ${repo_root}/vectors/${model}/trust_region_layer_${layers}.pt" >&2
    echo "[run_steer_eval_gate_steer] run examples/precompute_trust_region.py first" >&2
    return 1
}

# 统一封装 steer_eval.sh 公共参数，仅传入各阶段变化项
run_steer() {
    local dataset="$1"
    local gen_vec="$2"
    local gen_resp="$3"
    local do_eval="$4"
    local multip="$5"
    local exp="$6"

    "${steer_eval_bin}" \
        --gpu="${gpu}" \
        --model="${model}" \
        --method="${method}" \
        --dataset="SteerEval/${dataset}" \
        --generate_vector="${gen_vec}" \
        --generate_response="${gen_resp}" \
        --generate_orig_output=false \
        --evaluate="${do_eval}" \
        --layers="${layers}" \
        --multipliers="${multip}" \
        --exp="${exp}" \
        --gen_out_path="${gen_out_path}" \
        --continue_generation_results="${continue_generation}"
}

# 阶段 A：基于训练集提取或复用 CAA 方向向量
extract_vector() {
    local dataset="$1"
    run_steer "${dataset}" true false false 0 test
}

# 阶段 B：新任务先生成验证集（不评分），再生成测试集；评分开关只作用在测试集
generate_and_maybe_eval() {
    local dataset="$1"
    local multip="$2"
    run_steer "${dataset}" false true false "${multip}" valid || return $?
    run_steer "${dataset}" false true "${evaluate}" "${multip}" test
}

# 解析传入的待评分目录（支持绝对路径、相对仓库根目录路径、相对 examples/ 路径）
resolve_eval_dir() {
    local raw_dir="$1"
    case "${raw_dir}" in
        /*) printf '%s' "${raw_dir}" ;;
        *)
            if [ -d "${repo_root}/${raw_dir}" ]; then
                printf '%s' "${repo_root}/${raw_dir}"
            elif [ -d "${raw_dir}" ]; then
                printf '%s' "${raw_dir}"
            else
                printf '%s' "${repo_root}/${raw_dir}"
            fi
            ;;
    esac
}

# 直接按给定真实目录调用已有 evaluate_steer_eval，只评测试集，不评验证集
eval_dir_outputs() {
    local out_dir="$1"

    if [ -f "${out_dir}/all_generation_results.json" ] \
        || [ -f "${out_dir}/all_generation_results_generation.json" ] \
        || [ -f "${out_dir}/all_generation_results_test.json" ]; then
        echo "[run_steer_eval_gate_steer] eval test: ${out_dir} (model=${eval_model} levels=${GATESTEER_EVAL_LEVELS:-all})"
        "${python_bin}" -c \
            'import sys; from steer.utils.steer_eval_utils import evaluate_steer_eval, evaluate_steer_eval_parallel, eval_parallel_enabled; fn = evaluate_steer_eval_parallel if eval_parallel_enabled() else evaluate_steer_eval; fn(sys.argv[1], sys.argv[2], suffix=sys.argv[3])' \
            "${eval_model}" "${out_dir}" "" || return $?
        return 0
    fi

    echo "[run_steer_eval_gate_steer] skip eval: no test generation JSON under ${out_dir}"
}

# 新任务生成后的默认目录检查。单独评分不再调用这里，避免读到 main 上的公共生成目录。
eval_existing_outputs() {
    local dataset="$1"
    local out_dir="generation/${model}/SteerEval/${dataset}/${gen_out_path}/${method}/layer_${layers}_gate"

    if [ -f "${out_dir}/all_generation_results.json" ] \
        || [ -f "${out_dir}/all_generation_results_generation.json" ] \
        || [ -f "${out_dir}/all_generation_results_test.json" ]; then
        run_steer "${dataset}" false false true 1 test || return $?
        return 0
    fi

    echo "[run_steer_eval_gate_steer] skip eval: no test generation JSON under ${out_dir}"
}

# =========================
# 4. 主流程
# =========================
echo "[run_steer_eval_gate_steer] method=${method} model=${model} layer=${layers} dataset=${dataset_name} generate_response=${generate_response} evaluate=${evaluate}"

if [ "${generate_response}" = "false" ] && [ "${evaluate}" = "true" ] && [ -n "${GATESTEER_EVAL_DIRS:-}" ]; then
    IFS=':' read -r -a eval_dirs_list <<< "${GATESTEER_EVAL_DIRS}"
    for raw_dir in "${eval_dirs_list[@]}"; do
        [ -z "${raw_dir}" ] && continue
        resolved_dir="$(resolve_eval_dir "${raw_dir}")"
        eval_dir_outputs "${resolved_dir}" || exit $?
    done
    exit 0
fi

for dataset in "${datasets_list[@]}"; do
    if [ "${generate_response}" = "true" ]; then
        require_trust_region || exit $?
        extract_vector "${dataset}" || exit $?
        for multip in "${multipliers_list[@]}"; do
            generate_and_maybe_eval "${dataset}" "${multip}" || exit $?
        done
    elif [ "${evaluate}" = "true" ]; then
        echo "[run_steer_eval_gate_steer] 单独评分没有当前任务的归档目录，未开始评分"
        exit 1
    fi
done
