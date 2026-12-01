#!/usr/bin/env bash
# 12/1 14:45 MoE 대 dense 비교. 모델마다 엔진을 새로 띄움 (처음엔 모델 받는 시간이 걸림)
# 실행 위치: ~/llm-study/vllm-lab (venv 켠 상태)
set -u
cd "$(dirname "$0")"
mkdir -p logs/1201_moe

for m in qwen05 moe dense2b; do
  echo "===== $m  $(date +%T) ====="
  python moe_compare.py --model $m 2>&1 | tee logs/1201_moe/$m.txt
done

python moe_compare.py --summary 2>&1 | tee logs/1201_moe/summary.txt
echo "----- 로그에서 뽑은 줄 -----"
grep -H "Model loading took\|KV cache size\|default MoE config\|Traceback\|Error:" logs/1201_moe/*.txt \
  | grep -v "Tokenizer not available" | tee logs/1201_moe/grep.txt
echo "모두 끝남: $(date)"
