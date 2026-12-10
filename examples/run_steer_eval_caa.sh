#!/bin/bash
cd "$(dirname "$0")"
export PYTHONPATH="$(cd .. && pwd):${PYTHONPATH}"

gpu=0
model=gemma-2-2b-it
layers=20
gen_out_path=f_steer_eval
# datasets_list=("language_features" "personality" "reasoning_patterns" "sentiment")
datasets_list=("language_features")
# multipliers_list=(1 2 3 4 5 6 7 8)
multipliers_list=(1)

normalize_bool() {
    case "$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')" in
        1|true|yes|on) printf 'true' ;;
        0|false|no|off) printf 'false' ;;
        *) printf '%s' "$2" ;;
    esac
}

generate_response="$(normalize_bool "${GATESTEER_GENERATE_RESPONSE:-}" "true")"
evaluate="$(normalize_bool "${GATESTEER_EVALUATE:-}" "false")"
steer_eval_bin="${STEER_EVAL_BIN:-./steer_eval.sh}"

echo "[run_steer_eval_caa] generate_response=${generate_response} evaluate=${evaluate}"

for dataset in "${datasets_list[@]}"; do
    if [ "${generate_response}" = "true" ]; then
        "${steer_eval_bin}" --gpu=${gpu} --model=${model} --method=caa \
            --dataset=SteerEval/${dataset} \
            --generate_vector=true --generate_response=false \
            --generate_orig_output=false --evaluate=false \
            --layers=${layers} --multipliers=0 --exp=test \
            --gen_out_path=${gen_out_path}
    fi

    for multipliers in "${multipliers_list[@]}"; do
        if [ "${generate_response}" = "true" ]; then
            "${steer_eval_bin}" --gpu=${gpu} --model=${model} --method=caa \
                --dataset=SteerEval/${dataset} \
                --generate_vector=false --generate_response=true \
                --generate_orig_output=false --evaluate=${evaluate} \
                --layers=${layers} --multipliers=${multipliers} --exp=valid \
                --gen_out_path=${gen_out_path}
        elif [ "${evaluate}" = "true" ]; then
            out_dir="generation/${model}/SteerEval/${dataset}/${gen_out_path}/caa/layer_${layers}_multip_${multipliers}"
            ran_any=false
            if [ -f "${out_dir}/all_generation_results_valid.json" ]; then
                ran_any=true
                "${steer_eval_bin}" --gpu=${gpu} --model=${model} --method=caa \
                    --dataset=SteerEval/${dataset} \
                    --generate_vector=false --generate_response=false \
                    --generate_orig_output=false --evaluate=true \
                    --layers=${layers} --multipliers=${multipliers} --exp=valid \
                    --gen_out_path=${gen_out_path}
            fi
            if [ -f "${out_dir}/all_generation_results.json" ] || [ -f "${out_dir}/all_generation_results_generation.json" ]; then
                ran_any=true
                "${steer_eval_bin}" --gpu=${gpu} --model=${model} --method=caa \
                    --dataset=SteerEval/${dataset} \
                    --generate_vector=false --generate_response=false \
                    --generate_orig_output=false --evaluate=true \
                    --layers=${layers} --multipliers=${multipliers} --exp=test \
                    --gen_out_path=${gen_out_path}
            fi
            if [ "${ran_any}" = "false" ]; then
                echo "[run_steer_eval_caa] skip eval: no generation JSON under ${out_dir}"
            fi
        fi
    done
done
