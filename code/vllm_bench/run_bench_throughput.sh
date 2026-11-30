#!/usr/bin/env bash
# 11/30 10:00 처리량 벤치마크 (오프라인: 요청을 한꺼번에 넣고 다 끝날 때까지 시간 재기)
# 실행 위치: ~/llm-study/vllm-lab (venv 켠 상태)
# 실행: bash run_bench_throughput.sh
set -u
MODEL=Qwen/Qwen2.5-0.5B-Instruct
OUT=bench/throughput
N=500            # 조건마다 요청 수
mkdir -p "$OUT" logs

# "입력길이 출력길이 범위비율"  범위비율 0 = 모든 요청 길이가 같음
for spec in "128 128 0" "1024 128 0" "128 1024 0" "1024 1024 0" "512 256 0.9"; do
  read IN OUTLEN R <<< "$spec"
  name="in${IN}_out${OUTLEN}_r${R}"
  echo "=== $name ==="
  vllm bench throughput \
    --model "$MODEL" \
    --dataset-name random \
    --random-input-len "$IN" \
    --random-output-len "$OUTLEN" \
    --random-range-ratio "$R" \
    --num-prompts "$N" \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.6 \
    --seed 1130 \
    --output-json "$OUT/$name.json" 2>&1 | tee "logs/tp_$name.txt"
done
echo "끝. 요약: python summarize_bench.py"
