#!/usr/bin/env bash
# 12/1 13:00 기능별 효과 측정. 설정마다 엔진을 새로 띄움 (한 설정이 죽어도 다음 설정은 계속)
# 실행 위치: ~/llm-study/vllm-lab (venv 켠 상태)
set -u
cd "$(dirname "$0")"
mkdir -p logs/1201

for m in base eager compile_only nochunk; do
  for s in 4 64; do
    echo "===== $m s$s  $(date +%T) ====="
    python feature_effects.py --mode $m --slots $s 2>&1 | tee logs/1201/${m}_s${s}.txt
  done
done
for m in base pc_on; do
  echo "===== $m s16 prefix  $(date +%T) ====="
  python feature_effects.py --mode $m --slots 16 --prefix 2>&1 | tee logs/1201/${m}_s16_prefix.txt
done

python feature_effects.py --summary 2>&1 | tee logs/1201/summary.txt
echo "모두 끝남: $(date)"
