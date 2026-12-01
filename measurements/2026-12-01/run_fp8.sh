#!/usr/bin/env bash
# 12/1 16:30 7B FP8 대 0.5B. 7B는 처음에 받는 시간이 걸림
# 실행 위치: ~/llm-study/vllm-lab (venv 켠 상태)
set -u
cd "$(dirname "$0")"
mkdir -p logs/1201_fp8

for m in qwen05 qwen7b_fp8; do
  echo "===== $m  $(date +%T) ====="
  python fp8_7b.py --model $m 2>&1 | tee logs/1201_fp8/$m.txt
done

python fp8_7b.py --summary 2>&1 | tee logs/1201_fp8/summary.txt
echo "----- 로그에서 뽑은 줄 -----"
grep -H "Model loading took\|KV cache size\|quantization\|fp8\|FP8\|Traceback\|Error:" logs/1201_fp8/*.txt \
  | grep -v "Tokenizer not available" | head -40 | tee logs/1201_fp8/grep.txt
echo "모두 끝남: $(date)"
