"""12/7 정밀도별 속도. 한 번에 한 정밀도만 잰다 (run_quant_1207.sh가 차례로 부름).
  python quant_speed_1207.py 이름 모델 [vLLM quantization 값]
스텝 시간 = (129토큰 생성 시간 - 1토큰 생성 시간) / 128, 반복 3 중앙값
"""
import json, os, statistics as st, sys, time


def main():
    from vllm import LLM, SamplingParams
    name, model = sys.argv[1], sys.argv[2]
    quant = sys.argv[3] if len(sys.argv) > 3 else None
    llm = LLM(model, quantization=quant, dtype="bfloat16", max_model_len=512,
              gpu_memory_utilization=0.8, enable_prefix_caching=False, seed=0)

    def gen(b, n):
        ps = [{"prompt_token_ids": [1000 + (i * 37 + j * 13) % 5000 for j in range(128)]} for i in range(b)]
        t = time.perf_counter()
        llm.generate(ps, SamplingParams(temperature=0, max_tokens=n, ignore_eos=True), use_tqdm=False)
        return time.perf_counter() - t

    res = {"name": name, "model": model, "quantization": quant, "step_ms": {}}
    for b in (1, 16, 64):
        gen(b, 16)  # 워밍업
        v = [(gen(b, 129) - gen(b, 1)) / 128 * 1000 for _ in range(3)]
        res["step_ms"][b] = st.median(v)
        print(f"[R] {name} b={b} 스텝 {st.median(v):.3f} ms  처리량 {b / st.median(v) * 1000:.0f} tok/s  (3회 {min(v):.3f}~{max(v):.3f})", flush=True)
    os.makedirs("compare/quant_1207", exist_ok=True)
    json.dump(res, open(f"compare/quant_1207/speed_{name}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
