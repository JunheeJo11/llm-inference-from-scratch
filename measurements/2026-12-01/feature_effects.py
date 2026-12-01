"""12/1 13:00 블록: vLLM 기능을 하나씩 끄고 켜며 효과 재기 (가설 H1, H6, prefix caching)

위치: ~/llm-study/vllm-lab/feature_effects.py   (vllm-lab venv에서 실행)
모델과 요청은 11/27 같은 조건 비교와 같음: models/ts_base_hf, compare/requests_ts_base.json

실행 (설정 하나 = 엔진 한 번 띄우기. 보통은 run_1201.sh 가 차례로 부름)
  python feature_effects.py --mode base     --slots 4
  python feature_effects.py --summary        (모은 결과를 표로)

mode 다섯 가지 (전부 bf16, prefix caching 끔이 기본)
  base          : vLLM 기본값. torch.compile + CUDA graph + chunked prefill. 11/27 공식 값 재현용
  eager         : compile 도 graph 도 끔 (enforce_eager). 11/27 eager 재현용, 같은 날 비교 기준
  compile_only  : compile 은 켜고 CUDA graph 만 끔 (cudagraph_mode NONE)   -> H1
  nochunk       : chunked prefill 만 끔                                   -> H6
  pc_on         : prefix caching 만 켬 (공통 앞부분 실험에서 base 와 비교)

재는 것
  [T] 처리량: 요청 256개를 한 번에 넣고 tok/s. 워밍업 1, 반복 3 (11/27과 같음)
  [L] 배치 1 TPOT: 프롬프트 32토큰, 128토큰 생성. TPOT = (128개 시간 - 1개 시간) / 127. 워밍업 1, 반복 5, 중앙값
      --slots 4 일 때만 잰다
  [P] (--prefix) 공통 앞부분 실험: 192토큰이 같고 뒤 16토큰만 다른 요청 256개, 각 32토큰 생성.
      반복마다 prefix 캐시를 비우고 시작. vLLM 통계에서 prefix 캐시 적중 토큰 비율도 같이 읽음

용어
  cudagraph_mode NONE : graph 녹화와 재생을 안 함. 커널을 매번 CPU가 하나씩 보냄
  enable_chunked_prefill : 긴 프롬프트를 한 스텝 토큰 예산(max_num_batched_tokens)에 맞게 잘라 여러 스텝에 나눠 넣기
"""
import argparse
import json
import statistics
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "compare" / "feat_1201"

MODES = {
    "base":         dict(),
    "eager":        dict(enforce_eager=True),
    "compile_only": dict(compilation_config={"cudagraph_mode": "NONE"}),
    "nochunk":      dict(enable_chunked_prefill=False),
    "pc_on":        dict(enable_prefix_caching=True),
}


def gen(llm, SP, prompts, ns):
    params = [SP(temperature=0.0, max_tokens=n, ignore_eos=True, detokenize=False) for n in ns]
    outs = llm.generate([{"prompt_token_ids": p} for p in prompts], params, use_tqdm=False)
    return [list(o.outputs[0].token_ids) for o in outs]


def timed(fn):
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def read_counters(llm, names):
    """vLLM 통계(Prometheus)에서 카운터 값 읽기. 실패하면 None"""
    try:
        got = {m.name: m.value for m in llm.get_metrics() if m.name in names}
        return {n: got.get(n) for n in names}
    except Exception as e:                          # 버전 따라 없을 수 있음. 측정에는 영향 없음
        print(f"  (통계 읽기 실패: {type(e).__name__})")
        return None


def run(args):
    import torch
    import vllm
    from vllm import LLM, SamplingParams as SP

    data = json.loads((HERE / "compare" / "requests_ts_base.json").read_text())
    reqs = data["requests"]
    ctx = data["context_length"]                    # 256
    tag = f"{args.mode}_s{args.slots}{'_prefix' if args.prefix else ''}"

    kw = dict(model=str(HERE / "models" / "ts_base_hf"), skip_tokenizer_init=True, dtype="bfloat16",
              max_model_len=ctx, max_num_seqs=args.slots, gpu_memory_utilization=0.5, seed=0,
              enable_prefix_caching=False,
              disable_log_stats=not args.prefix)   # 통계는 [P]에서만 켬. 11/27 처리량 조건과 같게
    kw.update(MODES[args.mode])                     # 이 mode 에서 바꾸는 것만 덮어씀
    print(f"vllm {vllm.__version__}, torch {torch.__version__}, 설정 {tag}")
    print(f"  바꾼 것: {MODES[args.mode] or '없음 (기본값)'}")

    t0 = time.perf_counter()
    llm = LLM(**kw)
    start_s = time.perf_counter() - t0
    print(f"엔진 시작 {start_s:.1f} s")
    sc = llm.llm_engine.vllm_config.scheduler_config
    cc = llm.llm_engine.vllm_config.compilation_config
    res = {"tag": tag, "mode": args.mode, "slots": args.slots, "vllm": vllm.__version__,
           "torch": torch.__version__, "start_s": start_s,
           "chunked_prefill": sc.enable_chunked_prefill, "max_num_batched_tokens": sc.max_num_batched_tokens,
           "cudagraph_mode": str(cc.cudagraph_mode), "prefix_caching": kw["enable_prefix_caching"],
           "eager": kw.get("enforce_eager", False)}
    print(f"  실제 설정: chunked_prefill={res['chunked_prefill']}, budget={res['max_num_batched_tokens']}, "
          f"cudagraph_mode={res['cudagraph_mode']}, prefix_caching={res['prefix_caching']}")

    pool = [t for r in reqs for t in r["prompt"]]   # 프롬프트 토큰을 이어 붙인 토큰 더미

    if args.prefix:
        # [P] 공통 앞부분 192 + 서로 다른 뒷부분 16, 생성 32
        prefix = pool[:192]
        prompts = [prefix + pool[192 + 16 * i: 208 + 16 * i] for i in range(256)]
        ns = [32] * 256
        total = sum(ns)
        gen(llm, SP, prompts[:32], ns[:32])         # 워밍업
        names = ["vllm:prefix_cache_queries", "vllm:prefix_cache_hits"]
        ts, rates = [], []
        for _ in range(args.repeats):
            llm.reset_prefix_cache()                # 반복마다 캐시를 비우고 시작
            c0 = read_counters(llm, names)
            ts.append(timed(lambda: gen(llm, SP, prompts, ns)))
            c1 = read_counters(llm, names)
            if c0 and c1 and None not in c0.values() and None not in c1.values():
                q = c1[names[0]] - c0[names[0]]
                h = c1[names[1]] - c0[names[1]]
                rates.append(h / q if q else 0.0)
        tps = [total / t for t in ts]
        res["prefix"] = {"sec": ts, "tok_s_mean": statistics.mean(tps), "tok_s_std": statistics.stdev(tps),
                         "hit_rate": rates}
        hr = f"{100 * statistics.mean(rates):.1f}%" if rates else "읽기 실패"
        print(f"[P] 공통 앞부분 192토큰 x 256개: {res['prefix']['tok_s_mean']:,.0f} ± "
              f"{res['prefix']['tok_s_std']:,.0f} tok/s ({statistics.mean(ts):.2f} s), "
              f"prefix 캐시 적중 {hr} (프롬프트 토큰 기준)")
    else:
        # [T] 처리량
        prompts, ns = [r["prompt"] for r in reqs], [r["n"] for r in reqs]
        total = sum(ns)
        gen(llm, SP, prompts, ns)                   # 워밍업 1
        ts = [timed(lambda: gen(llm, SP, prompts, ns)) for _ in range(args.repeats)]
        tps = [total / t for t in ts]
        res["throughput"] = {"sec": ts, "tok_s_mean": statistics.mean(tps), "tok_s_std": statistics.stdev(tps)}
        print(f"[T] 처리량 슬롯 {args.slots}: {res['throughput']['tok_s_mean']:,.0f} ± "
              f"{res['throughput']['tok_s_std']:,.0f} tok/s (256개, {total:,}토큰, {statistics.mean(ts):.2f} s)")

        # [L] 배치 1 TPOT (슬롯 4 엔진에서만)
        if args.slots == 4:
            p, n = [pool[:32]], 128
            one = lambda: gen(llm, SP, p, [1])
            full = lambda: gen(llm, SP, p, [n])
            one(), full()
            t1s, tpots = [], []
            for _ in range(5):
                t1, tn = timed(one), timed(full)
                t1s.append(t1)
                tpots.append((tn - t1) / (n - 1))
            res["batch1"] = {"ttft_ms": 1000 * statistics.median(t1s), "tpot_ms": 1000 * statistics.median(tpots)}
            print(f"[L] 배치 1 (P 32, n 128): TTFT {res['batch1']['ttft_ms']:.2f} ms, "
                  f"TPOT {res['batch1']['tpot_ms']:.3f} ms (중앙값 5회)")

    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{tag}.json"
    p.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"저장: {p}")


def summary():
    rows = {p.stem: json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))}
    if not rows:
        print("결과가 없어요")
        return
    print("\n[T] 처리량 tok/s (bf16, prefix caching 끔, 요청 256개)")
    print(f"{'mode':<13} {'슬롯 4':>14} {'슬롯 64':>14} {'base 대비 s4':>12} {'s64':>7}")
    base = {s: rows.get(f"base_s{s}", {}).get("throughput", {}).get("tok_s_mean") for s in (4, 64)}
    for m in MODES:
        if m == "pc_on":
            continue
        vals = [rows.get(f"{m}_s{s}", {}).get("throughput", {}).get("tok_s_mean") for s in (4, 64)]
        cells = [f"{v:>14,.0f}" if v else f"{'-':>14}" for v in vals]
        ratios = [f"{v / base[s]:.2f}x" if v and base[s] else "-" for v, s in zip(vals, (4, 64))]
        print(f"{m:<13} {cells[0]} {cells[1]} {ratios[0]:>12} {ratios[1]:>7}")

    print("\n[L] 배치 1 (P 32, n 128, 중앙값)")
    for m in MODES:
        b = rows.get(f"{m}_s4", {}).get("batch1")
        if b:
            print(f"{m:<13} TTFT {b['ttft_ms']:6.2f} ms   TPOT {b['tpot_ms']:.3f} ms")

    print("\n[P] 공통 앞부분 192토큰 (슬롯 16)")
    for m in ("base", "pc_on"):
        r = rows.get(f"{m}_s16_prefix", {}).get("prefix")
        if r:
            hr = f"{100 * statistics.mean(r['hit_rate']):.1f}%" if r["hit_rate"] else "-"
            print(f"{m:<13} {r['tok_s_mean']:>10,.0f} ± {r['tok_s_std']:,.0f} tok/s   적중 {hr}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=list(MODES), default="base")
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--prefix", action="store_true")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    summary() if a.summary else run(a)
