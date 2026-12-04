#!/usr/bin/env bash
# 12/4 기준 평가: Qwen2.5 Instruct 0.5B, 1.5B를 같은 조건으로 평가한다.
# 조건: HF 백엔드, bf16, 0-shot, chat template 끔, 과제당 앞 1000문제(MMLU는 과목별 1000이라 사실상 전체)
# 실행 위치: ~/llm-study/vllm-lab (vllm-lab 가상환경을 켠 상태)
#   nohup bash ~/llm-study/llm-inference-from-scratch/code/eval/run_baseline_1204.sh > logs/eval_base_1204.txt 2>&1 &

set -u                       # 정의 안 된 변수를 쓰면 바로 멈춤 (오타 방지)

TASKS="arc_easy,arc_challenge,hellaswag,mmlu"
LIMIT=1000
OUT=eval/base_1204

echo "== 측정 환경 $(date '+%F %T')"
python -c "import torch, transformers, lm_eval; print('torch', torch.__version__, '| transformers', transformers.__version__, '| lm_eval', lm_eval.__version__)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

for MODEL in Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct; do
    echo
    echo "== 시작 $MODEL $(date '+%T')"
    START=$(date +%s)
    python -m lm_eval --model hf \
        --model_args pretrained=$MODEL,dtype=bfloat16 \
        --tasks $TASKS \
        --num_fewshot 0 \
        --device cuda:0 --batch_size 32 --limit $LIMIT \
        --log_samples --output_path $OUT
    echo "== 끝 $MODEL $(date '+%T') 걸린 시간 $(( $(date +%s) - START ))초"
done

echo
echo "== 전체 끝 $(date '+%T')"
