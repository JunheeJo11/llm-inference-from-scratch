"""12/1 16:30 블록: 7B급 모델을 FP8로 올려 0.5B와 비교 (TPOT가 크기에 비례하나, 긴 컨텍스트에서 KV 캐시, 가설 H4)

위치: ~/llm-study/vllm-lab/fp8_7b.py   (vllm-lab venv에서 실행)
실행 (모델 하나 = 엔진 한 번. 보통은 run_fp8.sh 가 차례로 부름)
  python fp8_7b.py --model qwen7b_fp8
  python fp8_7b.py --summary

모델 두 개 (같은 Qwen2.5 계열)
  qwen05     : Qwen/Qwen2.5-0.5B-Instruct (bf16, 약 0.49B)
  qwen7b_fp8 : RedHatAI/Qwen2.5-7B-Instruct-FP8-dynamic (약 7.6B)
               블록 안 선형층 가중치는 FP8(채널마다 스케일), 활성값은 실행 중 토큰마다 FP8로 바꿈(dynamic)
               lm_head 와 임베딩은 bf16 그대로. 처음 실행 때 약 9GB를 받음 (추정)

재는 것
  [M] KV 캐시에 담을 수 있는 토큰 수
  [B] 배치 곡선: b = 1, 4, 16, 64, 프롬프트 128, 생성 128, 스텝 = (128개 - 1개 시간) / 127
  [C] 컨텍스트 곡선 (배치 1): 프롬프트 128, 2048, 8192, 16384 토큰 뒤에 128토큰 생성할 때 스텝 시간
      -> 긴 문맥일수록 한 스텝마다 읽는 KV 캐시가 커지는 효과
  반복 3, 중앙값. 워밍업 1

같게 맞춘 조건: gpu_memory_utilization 0.85, max_model_len 16640, max_num_seqs 64,
              KV 캐시는 bf16(기본값), prefix caching 끔, greedy, ignore_eos, seed 고정 무작위 토큰
"""
import argparse
import json
import random
import statistics
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "compare" / "fp8_1201"

MODELS = {
    "qwen05":     "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen7b_fp8": "RedHatAI/Qwen2.5-7B-Instruct-FP8-dynamic",
}
BATCHES = [1, 4, 16, 64]
CONTEXTS = [128, 2048, 8192, 16384]
N = 128


def gen(llm, SP, prompts, n):
    sp = SP(temperature=0.0, max_tokens=n, ignore_eos=True, detokenize=False)
    llm.generate([{"prompt_token_ids": p} for p in prompts], sp, use_tqdm=False)


def timed(fn):
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def step_ms(llm, SP, prompts):
    one = lambda: gen(llm, SP, prompts, 1)
    full = lambda: gen(llm, SP, prompts, N)
    one(), full()                                   # 워밍업
    steps = []
    for _ in range(3):
        t1, tn = timed(one), timed(full)
        steps.append(1000 * (tn - t1) / (N - 1))
    return statistics.median(steps), steps, t1


def run(args):
    import torch
    import vllm
    from vllm import LLM, SamplingParams as SP

    name = MODELS[args.model]
    print(f"vllm {vllm.__version__}, torch {torch.__version__}, 모델 {args.model} = {name}")
    t0 = time.perf_counter()
    llm = LLM(model=name, skip_tokenizer_init=True, max_model_len=16640, max_num_seqs=64,
              gpu_memory_utilization=0.85, enable_prefix_caching=False, seed=0)
    start_s = time.perf_counter() - t0
    mc = llm.llm_engine.vllm_config.model_config
    cc = llm.llm_engine.vllm_config.cache_config
    blocks, bs = cc.num_gpu_blocks, cc.block_size
    print(f"엔진 시작 {start_s:.1f} s (모델 받는 시간 포함일 수 있음)")
    print(f"  dtype {mc.dtype}, quantization {mc.quantization}, kv_cache_dtype {cc.cache_dtype}")
    print(f"[M] KV 캐시 블록 {blocks:,}개 x {bs}토큰 = {blocks * bs:,}토큰")
    res = {"model": args.model, "hf": name, "vllm": vllm.__version__, "start_s": start_s,
           "dtype": str(mc.dtype), "quantization": str(mc.quantization), "kv_cache_dtype": str(cc.cache_dtype),
           "kv_blocks": blocks, "block_size": bs, "kv_tokens": blocks * bs, "batch": {}, "context": {}}

    rng = random.Random(1201)
    rand = lambda L: [rng.randrange(1000, 30000) for _ in range(L)]

    print(f"[B] 배치 곡선 (프롬프트 128, 생성 {N}, 반복 3 중앙값)")
    for b in BATCHES:
        med, steps, _ = step_ms(llm, SP, [rand(128) for _ in range(b)])
        res["batch"][b] = {"step_ms": med, "tok_s": 1000 * b / med, "all": steps}
        print(f"  b {b:>3}: 스텝 {med:8.3f} ms  {1000 * b / med:>9,.0f} tok/s")

    print(f"[C] 컨텍스트 곡선 (배치 1, 생성 {N})")
    for P in CONTEXTS:
        med, steps, t1 = step_ms(llm, SP, [rand(P)])
        res["context"][P] = {"step_ms": med, "all": steps, "ttft_ms": 1000 * t1}
        print(f"  P {P:>6}: 스텝 {med:8.3f} ms  (TTFT 약 {1000 * t1:,.1f} ms, 마지막 반복)")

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
    print("\n[M] 설정과 KV 캐시 (util 0.85)")
    for m in order:
        r = rows[m]
        print(f"{m:<11} dtype {r['dtype']}, quant {r['quantization']}, kv {r['kv_cache_dtype']}, "
              f"KV {r['kv_tokens']:,}토큰")
    print("\n[B] 배치 곡선 스텝 ms (괄호 tok/s)")
    print(f"{'b':>6} " + " ".join(f"{m:>22}" for m in order))
    for b in BATCHES:
        cells = []
        for m in order:
            r = rows[m]["batch"].get(str(b))
            cells.append(f"{r['step_ms']:>9.3f} ({r['tok_s']:>9,.0f})" if r else "-")
        print(f"{b:>6} " + " ".join(f"{c:>22}" for c in cells))
    print("\n[C] 컨텍스트 곡선 (배치 1) 스텝 ms")
    print(f"{'P':>6} " + " ".join(f"{m:>22}" for m in order))
    for P in CONTEXTS:
        cells = []
        for m in order:
            r = rows[m]["context"].get(str(P))
            cells.append(f"{r['step_ms']:>9.3f}" if r else "-")
        print(f"{P:>6} " + " ".join(f"{c:>22}" for c in cells))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), default="qwen7b_fp8")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    summary() if a.summary else run(a)
