"""12/1 14:45 블록: MoE 모델과 dense 모델을 vLLM에서 메모리와 속도로 비교

위치: ~/llm-study/vllm-lab/moe_compare.py   (vllm-lab venv에서 실행)
실행 (모델 하나 = 엔진 한 번. 보통은 run_moe.sh 가 차례로 부름)
  python moe_compare.py --model moe
  python moe_compare.py --summary

모델 세 개 (모두 bf16, 처음 실행할 때 HuggingFace에서 자동으로 받음)
  qwen05  : Qwen/Qwen2.5-0.5B-Instruct            dense, 약 0.49B   (11/23부터 쓰던 기준점, 이미 받아 둠)
  moe     : ibm-granite/granite-3.1-1b-a400m-instruct  MoE, 전체 약 1.3B, 토큰당 약 0.4B 사용
            (층 24개, 층마다 전문가 32명 중 8명 선택, 약 2.7GB)
  dense2b : ibm-granite/granite-3.1-2b-instruct    dense, 약 2.5B   (같은 회사 같은 구조의 dense, 약 5.1GB)

재는 것
  [M] 메모리: 엔진이 잡은 KV 캐시 블록 수 -> 토큰 몇 개를 담을 수 있는지
      (가중치 메모리는 로그의 "Model loading took" 줄에서 run_moe.sh 가 따로 뽑음)
  [B] 배치 곡선: 동시에 b개 요청 (b = 1, 4, 16, 64, 256), 프롬프트 128토큰, 생성 128토큰
      스텝 시간 = (128개 생성 시간 - 1개 생성 시간) / 127  (11/27 TPOT 재는 방법과 같음)
      처리량 = b / 스텝 시간. 워밍업 1, 반복 3, 중앙값

같게 맞춘 조건: gpu_memory_utilization 0.8, max_model_len 512, prefix caching 끔(같은 프롬프트 반복 때문),
              greedy, ignore_eos, 프롬프트는 seed 고정 무작위 토큰
"""
import argparse
import json
import random
import statistics
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "compare" / "moe_1201"

MODELS = {
    "qwen05":  "Qwen/Qwen2.5-0.5B-Instruct",
    "moe":     "ibm-granite/granite-3.1-1b-a400m-instruct",
    "dense2b": "ibm-granite/granite-3.1-2b-instruct",
}
BATCHES = [1, 4, 16, 64, 256]
P, N = 128, 128


def gen(llm, SP, prompts, n):
    sp = SP(temperature=0.0, max_tokens=n, ignore_eos=True, detokenize=False)
    llm.generate([{"prompt_token_ids": p} for p in prompts], sp, use_tqdm=False)


def timed(fn):
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def run(args):
    import torch
    import vllm
    from vllm import LLM, SamplingParams as SP

    name = MODELS[args.model]
    print(f"vllm {vllm.__version__}, torch {torch.__version__}, 모델 {args.model} = {name}")
    t0 = time.perf_counter()
    llm = LLM(model=name, skip_tokenizer_init=True, dtype="bfloat16", max_model_len=512,
              max_num_seqs=256, gpu_memory_utilization=0.8, enable_prefix_caching=False, seed=0)
    start_s = time.perf_counter() - t0
    cc = llm.llm_engine.vllm_config.cache_config
    blocks, bs = cc.num_gpu_blocks, cc.block_size
    print(f"엔진 시작 {start_s:.1f} s (모델 받는 시간 포함일 수 있음)")
    print(f"[M] KV 캐시 블록 {blocks:,}개 x {bs}토큰 = {blocks * bs:,}토큰")
    res = {"model": args.model, "hf": name, "vllm": vllm.__version__, "start_s": start_s,
           "kv_blocks": blocks, "block_size": bs, "kv_tokens": blocks * bs, "batch": {}}

    rng = random.Random(1201)
    print(f"[B] 배치 곡선 (프롬프트 {P}, 생성 {N}, 반복 3 중앙값)")
    print(f"{'b':>5} | {'스텝 ms':>8} | {'tok/s':>9}")
    for b in BATCHES:
        prompts = [[rng.randrange(1000, 30000) for _ in range(P)] for _ in range(b)]
        one = lambda: gen(llm, SP, prompts, 1)
        full = lambda: gen(llm, SP, prompts, N)
        one(), full()                                   # 워밍업
        steps = []
        for _ in range(3):
            t1, tn = timed(one), timed(full)
            steps.append((tn - t1) / (N - 1))
        step = statistics.median(steps)
        res["batch"][b] = {"step_ms": 1000 * step, "tok_s": b / step, "all_step_ms": [1000 * s for s in steps]}
        print(f"{b:>5} | {1000 * step:>8.3f} | {b / step:>9,.0f}")

    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{args.model}.json"
    p.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"저장: {p}")


def summary():
    rows = {p.stem: json.loads(p.read_text()) for p in OUT.glob("*.json")}
    order = [m for m in MODELS if m in rows]
    if not order:
        print("결과가 없어요")
        return
    print("\n[M] KV 캐시 (gpu_memory_utilization 0.8)")
    for m in order:
        print(f"{m:<8} 블록 {rows[m]['kv_blocks']:>7,}개   {rows[m]['kv_tokens']:>9,}토큰")
    print("\n[B] 스텝 ms (괄호는 tok/s)")
    print(f"{'b':>5} " + " ".join(f"{m:>20}" for m in order))
    for b in BATCHES:
        cells = []
        for m in order:
            r = rows[m]["batch"].get(str(b))
            cells.append(f"{r['step_ms']:>8.3f} ({r['tok_s']:>8,.0f})" if r else f"{'-':>20}")
        print(f"{b:>5} " + " ".join(f"{c:>20}" for c in cells))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), default="moe")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    summary() if a.summary else run(a)
