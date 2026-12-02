"""12/2 16:30 내 GPU의 실제 대역폭과 행렬곱 속도 재기 (사양값 대신 쓸 기준값)

  copy  : 큰 텐서를 다른 텐서로 복사 -> 읽기 + 쓰기 바이트 / 시간
  read  : 큰 텐서를 더하기만 (읽기 위주) -> 읽은 바이트 / 시간
  matmul: 큰 정사각 행렬곱 bf16, fp32(TF32 끔) -> 2 x N^3 / 시간 (TFLOPS)

실행 위치: ~/llm-study/llm-inference-from-scratch (vllm-lab venv)
실행: python -u code/gpu_peak.py
결과: measurements/2026-12-02/gpu_peak.json
"""
import json
import os
import statistics

import torch


def time_ms(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        out.append(s.elapsed_time(e))
    return statistics.median(out), statistics.pstdev(out)


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = "cuda"
    cap = torch.cuda.get_device_capability()
    env = {"torch": torch.__version__, "cuda": torch.version.cuda,
           "gpu": torch.cuda.get_device_name(), "capability": f"sm_{cap[0]}{cap[1]}"}
    print("환경:", env)
    res = {"env": env, "bandwidth": [], "matmul": []}

    print("\n[대역폭] 사양 896 GB/s")
    for gib in [0.25, 1, 2]:
        n = int(gib * 2**30 / 2)                       # bf16 원소 수
        src = torch.randn(n, device=dev, dtype=torch.bfloat16)
        dst = torch.empty_like(src)
        nbytes = src.numel() * src.element_size()
        ms, sd = time_ms(lambda: dst.copy_(src))
        copy_gbs = 2 * nbytes / (ms / 1e3) / 1e9       # 읽기 + 쓰기
        ms2, sd2 = time_ms(lambda: src.sum(dtype=torch.float32))
        read_gbs = nbytes / (ms2 / 1e3) / 1e9          # 읽기만
        print(f"  {gib:4.2f} GiB  copy {copy_gbs:6.0f} GB/s ({ms:.3f} ms)   "
              f"read {read_gbs:6.0f} GB/s ({ms2:.3f} ms)")
        res["bandwidth"].append({"gib": gib, "copy_ms": ms, "copy_std": sd, "copy_gbs": copy_gbs,
                                 "read_ms": ms2, "read_std": sd2, "read_gbs": read_gbs})
        del src, dst
        torch.cuda.empty_cache()

    print("\n[행렬곱] 사양 bf16 약 88 TFLOPS (배경정보 기준)")
    for dtype in [torch.bfloat16, torch.float32]:
        for n in [2048, 4096, 8192]:
            a = torch.randn(n, n, device=dev, dtype=dtype)
            b = torch.randn(n, n, device=dev, dtype=dtype)
            ms, sd = time_ms(lambda: a @ b)
            tflops = 2 * n**3 / (ms / 1e3) / 1e12
            name = str(dtype).replace("torch.", "")
            print(f"  {name:8} N={n:5d}  {tflops:6.1f} TFLOPS ({ms:.3f} ms, std {sd:.3f})")
            res["matmul"].append({"dtype": name, "n": n, "ms": ms, "std": sd, "tflops": tflops})
            del a, b
            torch.cuda.empty_cache()

    out = "measurements/2026-12-02/gpu_peak.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print("\n저장:", out)


if __name__ == "__main__":
    main()
