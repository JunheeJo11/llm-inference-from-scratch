#!/usr/bin/env bash
# 11/30 13:00 서빙 벤치마크 (요청 도착률을 올려가며 지연 분포 재기)
# 먼저 창 1에서 서버를 띄워 둘 것:
#   vllm serve Qwen/Qwen2.5-0.5B-Instruct --max-model-len 4096 --gpu-memory-utilization 0.6
# 실행 위치: ~/llm-study/vllm-lab (창 2, venv 켠 상태)
# 실행: bash run_bench_serve.sh
set -u
MODEL=Qwen/Qwen2.5-0.5B-Instruct
OUT=bench/serve
N=300            # 도착률마다 요청 수
mkdir -p "$OUT" logs

for RATE in 1 4 16 64 inf; do
  echo "=== request rate $RATE ==="
  vllm bench serve \
    --backend vllm \
    --model "$MODEL" \
    --base-url http://localhost:8000 \
    --dataset-name random \
    --random-input-len 512 \
    --random-output-len 128 \
    --num-prompts "$N" \
    --request-rate "$RATE" \
    --ignore-eos \
    --seed 1130 \
    --percentile-metrics ttft,tpot,itl,e2el \
    --metric-percentiles 50,90,99 \
    --save-result \
    --result-dir "$OUT" \
    --result-filename "rate_${RATE}.json" 2>&1 | tee "logs/serve_rate_${RATE}.txt"
done
echo "끝. 요약: python summarize_bench.py"
