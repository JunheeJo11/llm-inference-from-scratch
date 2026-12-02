"""12/2 14:45 SDPA 백엔드 길이별 측정 (forward만, 추론 조건)

백엔드 4개를 시퀀스 길이별로 돌려서 추가 메모리와 시간을 잰다.
  math       : PyTorch 기본 구현 (N x N 점수 행렬을 만듦)
  flash      : FlashAttention-2 커널
  efficient  : memory-efficient 커널 (타일링)
  naive      : 직접 짠 attention (과제 모델과 같은 방식: QK^T, 마스크, softmax, V)

실행 위치: ~/llm-study/llm-inference-from-scratch (vllm-lab venv 켠 상태)
실행: python -u code/sdpa_bench.py
결과: measurements/2026-12-02/sdpa_bench.json, sdpa_bench.png
"""
import argparse
import json
import math
import os
import statistics

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

BACKENDS = {
    "math": SDPBackend.MATH,
    "flash": SDPBackend.FLASH_ATTENTION,
    "efficient": SDPBackend.EFFICIENT_ATTENTION,
}


def naive_attention(q, k, v):
    n = q.shape[-2]
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])      # (B, H, N, N)
    mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=q.device), 1)
    scores = scores.masked_fill(mask, float("-inf"))               # 미래 토큰 가리기
    return torch.softmax(scores, dim=-1) @ v


def run_one(name, q, k, v):
    if name == "naive":
        return naive_attention(q, k, v)
    with sdpa_kernel(BACKENDS[name]):                              # 이 백엔드만 쓰도록 강제
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)


def measure(name, q, k, v, warmup, iters):
    for _ in range(warmup):                                        # 워밍업 (첫 실행 비용 제외)
        run_one(name, q, k, v)
    torch.cuda.synchronize()

    base = torch.cuda.memory_allocated()                           # 입력만 있는 상태
    torch.cuda.reset_peak_memory_stats()
    out = run_one(name, q, k, v)
    torch.cuda.synchronize()
    extra_mb = (torch.cuda.max_memory_allocated() - base) / 2**20  # 실행 중 추가로 쓴 메모리

    times = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        run_one(name, q, k, v)
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))                            # ms
    return out, extra_mb, statistics.median(times), statistics.pstdev(times)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--head-dim", type=int, default=64)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--lens", default="128,256,512,1024,2048,4096,8192")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--out", default="measurements/2026-12-02/sdpa_bench.json")
    a = p.parse_args()

    dtype = getattr(torch, a.dtype)
    dev = torch.device("cuda")
    cap = torch.cuda.get_device_capability()
    env = {"torch": torch.__version__, "cuda": torch.version.cuda,
           "gpu": torch.cuda.get_device_name(), "capability": f"sm_{cap[0]}{cap[1]}"}
    print("환경:", env)
    print(f"조건: batch {a.batch}, heads {a.heads}, head_dim {a.head_dim}, {a.dtype}, "
          f"causal, forward만, 워밍업 {a.warmup}, 반복 {a.iters} (중앙값)")

    results = []
    names = ["math", "flash", "efficient", "naive"]
    print(f"\n{'N':>6} {'backend':>10} {'추가MB':>9} {'ms':>9} {'std':>7} {'최대오차':>9}  비고")
    for n in [int(x) for x in a.lens.split(",")]:
        torch.manual_seed(0)
        q, k, v = (torch.randn(a.batch, a.heads, n, a.head_dim, device=dev, dtype=dtype)
                   for _ in range(3))
        score_mb = a.batch * a.heads * n * n * q.element_size() / 2**20   # N x N 행렬 하나 크기
        ref = None
        for name in names:
            row = {"N": n, "backend": name, "score_matrix_mb": score_mb}
            try:
                out, mb, ms, sd = measure(name, q, k, v, a.warmup, a.iters)
                if ref is None:
                    ref = out.float()                              # 첫 백엔드(math)를 기준으로
                err = (out.float() - ref).abs().max().item()
                row.update(status="ok", extra_mb=mb, ms=ms, std=sd, max_err=err)
                note = ""
            except torch.cuda.OutOfMemoryError:
                row.update(status="oom")
                note = "메모리 부족"
            except RuntimeError as ex:                             # 이 GPU에서 커널을 못 쓰는 경우
                row.update(status="unsupported", error=str(ex).splitlines()[0][:200])
                note = "지원 안 됨: " + row["error"][:60]
            finally:
                torch.cuda.empty_cache()
            results.append(row)
            if row["status"] == "ok":
                print(f"{n:6d} {name:>10} {row['extra_mb']:9.1f} {row['ms']:9.3f} "
                      f"{row['std']:7.3f} {row['max_err']:9.2e}")
            else:
                print(f"{n:6d} {name:>10} {'-':>9} {'-':>9} {'-':>7} {'-':>9}  {note}")
        print(f"{'':6} {'(N x N 행렬 하나 = ' + format(score_mb, '.1f') + ' MB)':>30}")
        del q, k, v, ref
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"env": env, "args": vars(a), "results": results}, f, indent=2, ensure_ascii=False)
    print("\n저장:", a.out)
    plot(results, a.out.replace(".json", ".png"), env)


def plot(results, path, env):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib이 없어 그래프는 건너뜀. pip install matplotlib 후 다시 실행하거나 JSON만 쓰세요")
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for name in ["math", "flash", "efficient", "naive"]:
        pts = [r for r in results if r["backend"] == name and r["status"] == "ok"]
        if not pts:
            continue
        xs = [r["N"] for r in pts]
        axes[0].plot(xs, [max(r["extra_mb"], 0.01) for r in pts], "o-", label=name)
        axes[1].plot(xs, [r["ms"] for r in pts], "o-", label=name)
    ref = sorted({(r["N"], r["score_matrix_mb"]) for r in results})
    axes[0].plot([x for x, _ in ref], [y for _, y in ref], "k--", lw=1, label="one N x N matrix")
    for ax, t in zip(axes, ["extra memory (MB)", "time (ms, median)"]):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("sequence length N")
        ax.set_title(t)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
    fig.suptitle(f"SDPA backends, {env['gpu']} ({env['capability']}), torch {env['torch']}")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print("그래프:", path)


if __name__ == "__main__":
    main()
