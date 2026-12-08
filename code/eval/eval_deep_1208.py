"""12/8 perplexity와 과제 점수, 참조 구현(HuggingFace) 대비 vLLM.

실행 위치: ~/llm-study/vllm-lab (12/7의 eval/quant_1207, 12/4의 eval/base_1204를 읽는다)
  python eval_deep_1208.py          전부 차례로
  python eval_deep_1208.py paired   문제별 비교만 (GPU 안 씀)
"""
import glob, json, math, os, statistics as st, subprocess, sys

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
MODELS = {"bf16": (BASE, None), "fp8": (BASE, "fp8_per_channel"), "int8w": (BASE + "-GPTQ-Int8", None), "awq4": (BASE + "-AWQ", None)}
SAMPLES = {"hf": "eval/base_1204/Qwen__Qwen2.5-1.5B-Instruct", **{n: f"eval/quant_1207/{n}" for n in MODELS}}
OUT, LOG = "compare/quant_1208", "logs/1208_deep"
N_CHUNK, LEN, N_PROMPT, N_NEW = 64, 512, 32, 128


# ---------- 준비: 모든 정밀도가 똑같은 토큰을 받게 파일로 만들어 둔다
def load_samples(name):
    """{과제: {문제 번호: 기록}}. 같은 과제가 여러 번이면 가장 최근 것."""
    out = {}
    for f in sorted(glob.glob(f"{SAMPLES[name]}/**/samples_*.jsonl", recursive=True), key=os.path.getmtime):
        task = os.path.basename(f)[len("samples_"):].rsplit("_", 1)[0]
        with open(f, encoding="utf-8") as h:
            out[task] = {r["doc_id"]: r for r in map(json.loads, h)}
    return out


def prep():
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tok("".join(ds["text"])[:400000]).input_ids        # 앞 16조각은 12/7, 오전 실험과 같은 글
    chunks = [ids[i * LEN:(i + 1) * LEN] for i in range(N_CHUNK)]
    assert len(chunks[-1]) == LEN, "글이 모자람"
    arc = load_samples("bf16")["arc_easy"]
    qs = [arc[i]["doc"]["question"] for i in sorted(arc)[:N_PROMPT]]
    prompts = [tok(tok.apply_chat_template([{"role": "user", "content": q + " Explain your reasoning."}], tokenize=False,
                                           add_generation_prompt=True), add_special_tokens=False).input_ids for q in qs]
    json.dump({"chunks": chunks, "prompts": prompts}, open(f"{OUT}/inputs.json", "w"))


# ---------- vLLM: 정밀도 하나의 조각별 loss와 greedy 출력
def vllm_probe(name):
    from vllm import LLM, SamplingParams
    model, quant = MODELS[name]
    inp = json.load(open(f"{OUT}/inputs.json"))
    llm = LLM(model, quantization=quant, dtype="bfloat16", max_model_len=1024, gpu_memory_utilization=0.7,
              enable_prefix_caching=False, seed=0)
    as_p = lambda xs: [{"prompt_token_ids": x} for x in xs]
    res = {"loss": []}
    for i in range(0, N_CHUNK, 8):
        part = inp["chunks"][i:i + 8]
        for c, o in zip(part, llm.generate(as_p(part), SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=1), use_tqdm=False)):
            res["loss"].append(-sum(o.prompt_logprobs[j][c[j]].logprob for j in range(1, LEN)) / (LEN - 1))
    sp = SamplingParams(temperature=0, max_tokens=N_NEW)
    res["batch"] = [list(o.outputs[0].token_ids) for o in llm.generate(as_p(inp["prompts"]), sp, use_tqdm=False)]
    if name == "bf16":
        res["one"] = [list(llm.generate(as_p([p]), sp, use_tqdm=False)[0].outputs[0].token_ids) for p in inp["prompts"]]
    json.dump(res, open(f"{OUT}/probe_{name}.json", "w"))


# ---------- [1] perplexity
def report_ppl():
    print(f"\n[1] perplexity (vLLM, wikitext-2 {N_CHUNK}조각 x {LEN}토큰, 차이는 같은 조각끼리 뺀 것)")
    loss = {n: json.load(open(f"{OUT}/probe_{n}.json"))["loss"] for n in MODELS}
    for n, v in loss.items():
        d = [a - b for a, b in zip(v, loss["bf16"])]
        m = sum(v) / len(v)
        print(f"  {n:<6} loss {m:.4f}  ppl {math.exp(m):6.2f}  bf16과 차이 {sum(d) / len(d):+.4f} ± {st.stdev(d) / math.sqrt(len(d)):.4f}")
    m = sum(loss["bf16"][:16]) / 16
    print(f"  참고: 앞 16조각만 보면 vLLM bf16 loss {m:.4f} (오전 HuggingFace bf16은 2.6864)")


# ---------- [2][3][4] 문제별로 짝지어 비교
def lls(r):
    return [float(x[0]) for x in r["filtered_resps"]][:4 if len(r["filtered_resps"]) >= 4 else None]


def paired():
    S = {n: load_samples(n) for n in SAMPLES}
    for n in S:
        print(f"  읽은 기록 {n:<6} 과제 {len(S[n]):>3}개  문제 {sum(map(len, S[n].values())):>6}개")
    groups = {"arc_easy": ["arc_easy"], "arc_challenge": ["arc_challenge"], "hellaswag": ["hellaswag"],
              "mmlu": sorted(t for t in S["bf16"] if t.startswith("mmlu_"))}

    def pairs(n, g):
        for t in groups[g]:
            for i, b in S["bf16"][t].items():
                if i in S[n].get(t, {}):
                    q = S[n][t][i]
                    if b.get("doc_hash") != q.get("doc_hash"):
                        raise SystemExit(f"문제가 서로 다름: {n} {t} {i}")
                    yield b, q

    print("\n[2] 문제별로 짝지은 비교 (기준 vLLM bf16, |z|가 2를 넘으면 우연으로 보기 어려움)")
    print("  비교    과제            지표       맞음->틀림  틀림->맞음   차이(%p)    z")
    for n in ("hf", "fp8", "int8w", "awq4"):
        for g in groups:
            for m in (("acc",) if g == "mmlu" else ("acc", "acc_norm")):
                p = [(b[m], q[m]) for b, q in pairs(n, g)]
                if not p:
                    continue
                lost, won = sum(b > q for b, q in p), sum(q > b for b, q in p)
                z = (won - lost) / math.sqrt(won + lost) if won + lost else 0.0
                print(f"  {n:<7} {g:<15} {m:<9} {lost:>8} {won:>11} {100 * (won - lost) / len(p):>+11.1f} {z:>+7.1f}")

    print("\n[3] mmlu에서 답이 바뀐 비율: bf16이 1등과 2등 보기를 얼마나 확신했나에 따라")
    edges = [(0, 0.25), (0.25, 0.5), (0.5, 1), (1, 2), (2, 99)]
    print("  로그 확률 차이 " + "".join(f"{f'{a}~{b}' if b < 99 else f'{a} 이상':>12}" for a, b in edges))
    top = lambda v: max(range(len(v)), key=v.__getitem__)
    for n in ("hf", "fp8", "int8w", "awq4"):
        cnt = [[0, 0] for _ in edges]
        for b, q in pairs(n, "mmlu"):
            lb, lq = lls(b), lls(q)
            s = sorted(lb)[::-1]
            k = next(i for i, (a, c) in enumerate(edges) if s[0] - s[1] < c or c == 99)
            cnt[k][0] += 1
            cnt[k][1] += top(lb) != top(lq)
        if n == "hf":
            print("  문제 수        " + "".join(f"{c[0]:>12}" for c in cnt))
        print(f"  {n:<14}" + "".join(f"{100 * c[1] / max(c[0], 1):>11.1f}%" for c in cnt))

    print("\n[4] mmlu에서 고른 보기의 비율 (%)와, 정답 보기에 준 평균 확률")
    print("              A      B      C      D     정답 확률")
    for n in SAMPLES:
        pick, gold, prob, N = [0] * 4, [0] * 4, 0.0, 0
        for b, q in pairs(n, "mmlu"):
            v, g = lls(q), int(q["doc"]["answer"])
            e = [math.exp(x - max(v)) for x in v]
            pick[top(v)] += 1; gold[g] += 1; prob += e[g] / sum(e); N += 1
        if n == "hf" and N:
            print("  정답  " + "".join(f"{100 * x / N:>7.1f}" for x in gold))
        if N:
            print(f"  {n:<6}" + "".join(f"{100 * x / N:>7.1f}" for x in pick) + f"{100 * prob / N:>11.1f}%")


# ---------- [5] HuggingFace greedy와 비교
def ref():
    import torch
    from transformers import AutoModelForCausalLM
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16).to(dev).eval()
    prompts = json.load(open(f"{OUT}/inputs.json"))["prompts"]
    gc = model.generation_config
    eos = set(gc.eos_token_id if isinstance(gc.eos_token_id, list) else [gc.eos_token_id])
    hf, gap, default = [], [], []
    with torch.no_grad():
        for p in prompts:
            x, past, out, g = torch.tensor([p], device=dev), None, [], []
            while len(out) < N_NEW and not (out and out[-1] in eos):
                o = model(x, past_key_values=past, use_cache=True)
                past, lg = o.past_key_values, o.logits[0, -1].float()
                t = lg.topk(2).values
                out.append(lg.argmax().item()); g.append((t[0] - t[1]).item())
                x = torch.tensor([[out[-1]]], device=dev)
            hf.append(out); gap.append(g)
            x = torch.tensor([p], device=dev)
            default.append(model.generate(x, attention_mask=torch.ones_like(x), do_sample=False, max_new_tokens=N_NEW)[0, len(p):].tolist())

    def cut(s):
        return s[:-1] if s and s[-1] in eos else s

    def first_diff(a, b):
        a, b = cut(a), cut(b)
        k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        return None if k == len(a) == len(b) else k

    P = {n: json.load(open(f"{OUT}/probe_{n}.json")) for n in MODELS}
    rows = [("vLLM bf16 (32개 한꺼번에)", P["bf16"]["batch"]), ("vLLM bf16 (하나씩)", P["bf16"]["one"]),
            ("HF generate 기본 설정", default), ("vLLM fp8", P["fp8"]["batch"]), ("vLLM int8w", P["int8w"]["batch"]), ("vLLM awq4", P["awq4"]["batch"])]
    print(f"\n[5] greedy 출력이 HuggingFace bf16과 같은가 (질문 {len(prompts)}개, 최대 {N_NEW}토큰)")
    print("  완전히 같음 | 갈라진 위치(중앙값) | 갈라진 자리에서 HF의 1등과 2등 logit 차이(중앙값)")
    res = {}
    for name, outs in rows:
        d = [first_diff(a, b) for a, b in zip(hf, outs)]
        k = [x for x in d if x is not None]
        m = [g[x] for g, x in zip(gap, d) if x is not None and x < len(g)]
        res[name] = {"pos": d, "gap": m}
        print(f"  {len(d) - len(k):>2}/{len(d)} | {st.median(k) if k else '-':>6} | {f'{st.median(m):.3f}' if m else '-':>6}   {name}")
    d = [first_diff(a, b) for a, b in zip(P["bf16"]["batch"], P["bf16"]["one"])]
    print(f"  참고: vLLM끼리(한꺼번에 대 하나씩) 완전히 같음 {d.count(None)}/{len(d)}")
    allg = [x for g in gap for x in g]
    print(f"  참고: HF의 전체 {len(allg)}스텝 중 1등과 2등 차이가 0.125 이하인 스텝 {100 * sum(x <= 0.125 for x in allg) / len(allg):.1f}%, 중앙값 {st.median(allg):.2f}")
    print(f"  참고: 모델에 딸린 생성 설정 repetition_penalty = {gc.repetition_penalty}")
    json.dump(res, open(f"{OUT}/ref.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); os.makedirs(LOG, exist_ok=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd == "all":
        me = [sys.executable, os.path.abspath(__file__)]
        paired(); sys.stdout.flush()
        for step in (["prep"], *(["probe", n] for n in MODELS), ["ppl"], ["ref"]):
            show = step[0] in ("ppl", "ref")
            log = f"{LOG}/{'_'.join(step)}.txt"
            if not show:
                print("== " + " ".join(step), flush=True)
            with open(log, "w") as f:
                r = subprocess.run(me + step, stdout=None if show else f, stderr=f)
            if r.returncode:
                sys.exit(f"== 실패 {' '.join(step)} (로그 {log})")
        print("\n== 전체 끝")
    else:
        {"prep": prep, "probe": lambda: vllm_probe(sys.argv[2]), "ppl": report_ppl, "paired": paired, "ref": ref}[cmd]()
