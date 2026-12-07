#!/usr/bin/env bash
# 12/7 정밀도 4종의 속도와 정확도. 실행 위치: ~/llm-study/vllm-lab (가상환경 켠 상태)
# 정확도 조건은 12/4와 같음(0-shot, chat 끔, 과제당 앞 1000문제). 단 백엔드가 hf가 아니라 vllm
set -u
D=~/llm-study/llm-inference-from-scratch/code/eval
B=Qwen/Qwen2.5-1.5B-Instruct
L=logs/1207_quant
mkdir -p $L

# 이름|모델|vLLM quantization 값(비우면 체크포인트 설정을 따름)
CONFIGS=(
  "bf16|$B|"
  "fp8|$B|fp8_per_channel"
  "int8w|$B-GPTQ-Int8|"
  "awq4|$B-AWQ|"
)

echo "== 측정 환경 $(date '+%F %T')"
python -c "import torch, vllm, lm_eval; print('torch', torch.__version__, '| vllm', vllm.__version__, '| lm_eval', lm_eval.__version__)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

for C in "${CONFIGS[@]}"; do
  IFS='|' read -r N M Q <<< "$C"
  echo "== 속도 $N $(date '+%T')"
  python $D/quant_speed_1207.py $N $M $Q > $L/speed_$N.txt 2>&1 || echo "== 실패 속도 $N (로그 $L/speed_$N.txt)"
  grep "^\[R\]" $L/speed_$N.txt
  grep -i "model loading took\|Selected .*Kernel" $L/speed_$N.txt | head -3
done

for C in "${CONFIGS[@]}"; do
  IFS='|' read -r N M Q <<< "$C"
  ARGS="pretrained=$M,dtype=bfloat16,gpu_memory_utilization=0.7,max_model_len=4096,enable_prefix_caching=False"
  [ -n "$Q" ] && ARGS="$ARGS,quantization=$Q"
  echo "== 정확도 $N $(date '+%T')"
  python -m lm_eval --model vllm --model_args $ARGS \
    --tasks arc_easy,arc_challenge,hellaswag,mmlu --num_fewshot 0 \
    --batch_size auto --limit 1000 --log_samples --output_path eval/quant_1207/$N > $L/eval_$N.txt 2>&1 || echo "== 실패 정확도 $N (로그 $L/eval_$N.txt)"
  grep -E "^\|(arc_easy|arc_challenge|hellaswag|mmlu) " $L/eval_$N.txt
done
echo "== 전체 끝 $(date '+%T')"
