#!/bin/bash
# SteerEval CAA 运行脚本
# 说明：
#   - 模型、层数、数据集、倍率等实验参数全部以本脚本内配置为准。
#   - 仅通过以下外部环境变量（由网页下发或手动传入）控制生成与评分开关：
#       GATESTEER_GENERATE_RESPONSE: true（默认，新任务跑向量+文本生成）/ false（已完成任务跳过生成）
#       GATESTEER_EVALUATE:          false（默认，不评分）/ true（启用 LLM 裁判评分，需已配置 API_KEY 与 BASE_URL）
#       GATESTEER_EVAL_DIRS:         可选，已完成任务单独评分时传入的实际目录列表（以 : 分隔，相对仓库根目录），
#                                    传入后直接对这些真实目录评分，不再按本脚本固定路径拼接。
cd "$(dirname "$0")"
repo_root="$(cd .. && pwd)"
export PYTHONPATH="${repo_root}:${PYTHONPATH}"

# =========================
# 1. 基础实验配置（全部从本脚本读取）
# =========================
gpu=0
model=gemma-2-2b-it
layers=20
gen_out_path=f_steer_eval
# datasets_list=("language_features" "personality" "reasoning_patterns" "sentiment")
datasets_list=("language_features")
# multipliers_list=(1 2 3 4 5 6 7 8)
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
evaluate="$(normalize_bool "${GATESTEER_EVALUATE:-}" "false")"
eval_model="${EVAL_MODEL:-deepseek-flash}"
python_bin="${PYTHON_BIN:-python3}"
steer_eval_bin="${STEER_EVAL_BIN:-./steer_eval.sh}"

# =========================
# 3. 阶段函数
# =========================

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
        --method=caa \
        --dataset="SteerEval/${dataset}" \
        --generate_vector="${gen_vec}" \
        --generate_response="${gen_resp}" \
        --generate_orig_output=false \
        --evaluate="${do_eval}" \
        --layers="${layers}" \
        --multipliers="${multip}" \
        --exp="${exp}" \
        --gen_out_path="${gen_out_path}"
}

# 阶段 A：基于训练集提取 CAA 方向向量（新任务使用）
extract_vector() {
    local dataset="$1"
    run_steer "${dataset}" true false false 0 test
}

# 阶段 B：新任务生成验证集回复，并按 evaluate 开关决定是否立即评分
generate_and_maybe_eval() {
    local dataset="$1"
    local multip="$2"
    run_steer "${dataset}" false true "${evaluate}" "${multip}" valid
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

# 直接按给定真实目录调用已有 evaluate_steer_eval（不依赖本脚本固定 model/dataset/method/layer/multip）
eval_dir_outputs() {
    local out_dir="$1"
    local ran_any=false

    if [ -f "${out_dir}/all_generation_results_valid.json" ]; then
        ran_any=true
        echo "[run_steer_eval_caa] eval valid: ${out_dir} (model=${eval_model})"
        "${python_bin}" -c \
            'import sys; from steer.utils.steer_eval_utils import evaluate_steer_eval; evaluate_steer_eval(sys.argv[1], sys.argv[2], suffix=sys.argv[3])' \
            "${eval_model}" "${out_dir}" "valid" || return $?
    fi

    if [ -f "${out_dir}/all_generation_results.json" ] \
        || [ -f "${out_dir}/all_generation_results_generation.json" ] \
        || [ -f "${out_dir}/all_generation_results_test.json" ]; then
        ran_any=true
        echo "[run_steer_eval_caa] eval test: ${out_dir} (model=${eval_model})"
        "${python_bin}" -c \
            'import sys; from steer.utils.steer_eval_utils import evaluate_steer_eval; evaluate_steer_eval(sys.argv[1], sys.argv[2], suffix=sys.argv[3])' \
            "${eval_model}" "${out_dir}" "" || return $?
    fi

    if [ "${ran_any}" = "false" ]; then
        echo "[run_steer_eval_caa] skip eval: no generation JSON under ${out_dir}"
    fi
}

# 阶段 C（兜底）：未传 GATESTEER_EVAL_DIRS 时，按本脚本默认配置拼目录单独评分
eval_existing_outputs() {
    local dataset="$1"
    local multip="$2"
    local out_dir="generation/${model}/SteerEval/${dataset}/${gen_out_path}/caa/layer_${layers}_multip_${multip}"
    local ran_any=false

    if [ -f "${out_dir}/all_generation_results_valid.json" ]; then
        ran_any=true
        run_steer "${dataset}" false false true "${multip}" valid || return $?
    fi

    if [ -f "${out_dir}/all_generation_results.json" ] || [ -f "${out_dir}/all_generation_results_generation.json" ]; then
        ran_any=true
        run_steer "${dataset}" false false true "${multip}" test || return $?
    fi

    if [ "${ran_any}" = "false" ]; then
        echo "[run_steer_eval_caa] skip eval: no generation JSON under ${out_dir}"
    fi
}

# =========================
# 4. 主流程
# =========================
echo "[run_steer_eval_caa] generate_response=${generate_response} evaluate=${evaluate}"

if [ "${generate_response}" = "false" ] && [ "${evaluate}" = "true" ] && [ -n "${GATESTEER_EVAL_DIRS:-}" ]; then
    # 情况 2A：已完成任务单独评分且传入了实际目录列表，直接逐目录评分，不依赖脚本固定路径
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
        # 情况 1：新任务（提向量 -> 逐倍率生成文本，按需立即评分）
        extract_vector "${dataset}" || exit $?
        for multip in "${multipliers_list[@]}"; do
            generate_and_maybe_eval "${dataset}" "${multip}" || exit $?
        done
    elif [ "${evaluate}" = "true" ]; then
        # 情况 2B（兜底）：未传实际目录时，按本脚本默认目录逐倍率评已有文件
        for multip in "${multipliers_list[@]}"; do
            eval_existing_outputs "${dataset}" "${multip}" || exit $?
        done
    fi
done
