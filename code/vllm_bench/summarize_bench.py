"""11/30 vLLM 벤치마크 결과(JSON)를 표로 모아 보기.

실행 위치: ~/llm-study/vllm-lab
실행: python summarize_bench.py            표만 출력
      python summarize_bench.py --keys     JSON에 어떤 항목이 있는지도 출력
버전마다 JSON 항목 이름이 조금 다를 수 있어서, 없는 항목은 '-'로 찍는다.
"""
import glob
import json
import os
import sys

SHOW_KEYS = "--keys" in sys.argv


def load(path):
    with open(path) as f:
        return json.load(f)


def fmt(x, nd=1):
    if x is None:
        return "-"
    if isinstance(x, (int, float)):
        return f"{x:,.{nd}f}"
    return str(x)


# ---------- 처리량 ----------
tp_files = sorted(glob.glob("bench/throughput/*.json"))
if tp_files:
    print("## 처리량 (vllm bench throughput)")
    print("| 조건 | 요청 수 | 걸린 시간 s | 요청/s | 전체 tok/s | 출력 tok/s |")
    print("|---|---|---|---|---|---|")
    for p in tp_files:
        d = load(p)
        name = os.path.basename(p)[:-5]
        elapsed = d.get("elapsed_time")
        out_tok = d.get("total_output_tokens")
        out_tps = out_tok / elapsed if (out_tok and elapsed) else d.get("output_tokens_per_second")
        print(f"| {name} | {d.get('num_requests', '-')} | {fmt(elapsed, 2)} | "
              f"{fmt(d.get('requests_per_second'), 2)} | {fmt(d.get('tokens_per_second'))} | {fmt(out_tps)} |")
        if SHOW_KEYS:
            print("   keys:", list(d.keys()))
    print()

# ---------- 서빙 ----------
def rate_of(path, d):
    r = d.get("request_rate")
    if r is None:
        r = os.path.basename(path)[5:-5]
    try:
        return float(r)
    except (TypeError, ValueError):
        return float("inf")


sv_files = glob.glob("bench/serve/*.json")
if sv_files:
    rows = sorted(((rate_of(p, load(p)), p, load(p)) for p in sv_files), key=lambda t: t[0])
    print("## 서빙 (vllm bench serve, 입력 512 / 출력 128)")
    print("| 도착률 req/s | 완료 | 처리 req/s | 출력 tok/s | TTFT p50/p90/p99 ms | TPOT p50/p90/p99 ms | E2E p50/p90/p99 ms |")
    print("|---|---|---|---|---|---|---|")
    for rate, p, d in rows:
        def pct(metric):
            vals = []
            for q in ("50", "90", "99"):
                v = d.get(f"p{q}_{metric}_ms")
                if v is None and q == "50":
                    v = d.get(f"median_{metric}_ms")
                vals.append(fmt(v, 1))
            return " / ".join(vals)
        print(f"| {rate:g} | {d.get('completed', '-')} | {fmt(d.get('request_throughput'), 2)} | "
              f"{fmt(d.get('output_throughput'))} | {pct('ttft')} | {pct('tpot')} | {pct('e2el')} |")
        if SHOW_KEYS:
            print("   keys:", [k for k in d.keys() if not isinstance(d[k], list)])
    print()

if not tp_files and not sv_files:
    print("bench/throughput 나 bench/serve 아래에 JSON이 없어요. 벤치마크를 먼저 돌려 주세요.")
