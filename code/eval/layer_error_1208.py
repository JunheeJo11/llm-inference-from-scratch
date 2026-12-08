"""12/8 수치 오차 추적: 활성값을 8비트로 바꾸면 오차가 어디서 생기고 어떻게 쌓이는지 본다.

조건은 12/7 outlier_1207.py와 같다(가중치 bf16, 블록 안 선형층 입력만 가짜 양자화, wikitext-2 16 x 512토큰).
  python layer_error_1208.py
"""
import json, math, os, statistics as st
import torch

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
N_CHUNK, LEN = 16, 512
OUT = "compare/quant_1208/layer_error.json"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def fake_quant(x, kind, mode):
    """8비트로 바꿨다가 되돌린 값.
    mode: all = 텐서 전체에 스케일 하나, token = 토큰마다 하나, skip0 = 첫 토큰은 원래 값으로 두고 나머지에 하나
    """
    if mode == "skip0":
        return torch.cat([x[:, :1].float(), fake_quant(x[:, 1:], kind, "all")], 1)
    x = x.float()
    m = (x.abs().amax(-1, keepdim=True) if mode == "token" else x.abs().max()).clamp(min=1e-8)
    if kind == "int8":
        s = m / 127
        return (x / s).round().clamp(-127, 127) * s
    s = m / 448
    return (x / s).clamp(-448, 448).to(torch.float8_e4m3fn).float() * s


def load_chunks(tok):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tok("".join(ds["text"])[:200000], return_tensors="pt").input_ids[0]
    return ids[: N_CHUNK * LEN].view(N_CHUNK, LEN)


class Quant:
    """with 안에서만 선형층 입력을 8비트로 바꾼다. block을 주면 그 블록만."""
    def __init__(self, model, kind, mode, block=None):
        blocks = model.model.layers if block is None else [model.model.layers[block]]
        self.mods = [m for b in blocks for m in b.modules() if isinstance(m, torch.nn.Linear)]
        self.f = lambda mod, a: (fake_quant(a[0], kind, mode).to(a[0].dtype),) + a[1:]

    def __enter__(self):
        self.hs = [m.register_forward_pre_hook(self.f) for m in self.mods]

    def __exit__(self, *e):
        for h in self.hs:
            h.remove()


@torch.no_grad()
def losses(model, chunks):
    out = []
    for c in chunks:
        c = c[None].to(DEV)
        out.append(torch.nn.functional.cross_entropy(model(c).logits[0, :-1].float(), c[0, 1:]).item())
    return out


@torch.no_grad()
def block_outputs(model, chunk):
    """블록마다 나온 출력 [토큰, 차원]."""
    got, hs = [], []
    for b in model.model.layers:
        hs.append(b.register_forward_hook(
            lambda m, a, o: got.append((o[0] if isinstance(o, tuple) else o).float().reshape(chunk.numel(), -1))))
    model(chunk[None].to(DEV))
    for h in hs:
        h.remove()
    return got


@torch.no_grad()
def outlier_position(model, chunks, tok):
    """down_proj 입력에서 가장 큰 값이 몇 번째 토큰에 있는지."""
    rec = {i: [] for i in range(len(model.model.layers))}
    hs = []
    for i, b in enumerate(model.model.layers):
        def hook(m, a, i=i):
            t = a[0][0].float().abs().amax(-1)          # 토큰마다 최댓값
            rec[i].append((t.argmax().item(), t.max().item(), t[1:].max().item()))
        hs.append(b.mlp.down_proj.register_forward_pre_hook(hook))
    for c in chunks:
        model(c[None].to(DEV))
    for h in hs:
        h.remove()
    rows = []
    for i, r in rec.items():
        rows.append({"block": i, "first": sum(p == 0 for p, _, _ in r), "max": st.median(m for _, m, _ in r),
                     "max_rest": st.median(m for _, _, m in r), "pos": [p for p, _, _ in r],
                     "tokens": [tok.decode([int(c[p])]) if tok else "" for c, (p, _, _) in zip(chunks, r)]})
    return rows


def run(model, chunks, tok):
    n, L = len(chunks), len(model.model.layers)
    res = {}

    print(f"\n[1] 가장 큰 값은 어느 토큰에 있나 (down_proj 입력, {n}조각, 최대가 큰 블록 6개)")
    pos = res["position"] = outlier_position(model, chunks, tok)
    for r in sorted(pos, key=lambda r: -r["max"])[:6]:
        print(f"  블록 {r['block']:>2}  첫 토큰이 최대인 조각 {r['first']:>2}/{n}  최대 {r['max']:8.1f}  첫 토큰을 빼면 {r['max_rest']:8.1f}")
    print("  조각마다 첫 토큰:", [tok.decode([int(c[0])]) for c in chunks[:8]] if tok else "-")

    print("\n[2] 첫 토큰만 원래 값으로 두면 INT8이 살아나나 (모든 블록)")
    base = losses(model, chunks)
    b0 = sum(base) / n
    res["loss"] = {"bf16": b0}
    print(f"  {'bf16':<22} loss {b0:.4f}  ppl {math.exp(b0):.2f}")
    for kind, mode, name in (("int8", "all", "int8 전체 하나"), ("int8", "skip0", "int8 첫 토큰만 제외"), ("int8", "token", "int8 토큰마다"),
                             ("fp8", "all", "fp8 전체 하나"), ("fp8", "skip0", "fp8 첫 토큰만 제외")):
        with Quant(model, kind, mode):
            v = sum(losses(model, chunks)) / n
        res["loss"][name] = v
        print(f"  {name:<22} loss {v:.4f}  ppl {math.exp(min(v, 50)):.2f}  ({v - b0:+.4f})")

    print("\n[3] 오차가 쌓이는 모습 (모든 블록을 8비트로, 블록 출력의 상대 오차, 4조각 토큰 중앙값)")
    acc = res["accumulate"] = {}
    k = min(4, n)
    ref = [block_outputs(model, c) for c in chunks[:k]]
    for kind, mode in (("int8", "all"), ("int8", "token"), ("fp8", "all")):
        with Quant(model, kind, mode):
            q = [block_outputs(model, c) for c in chunks[:k]]
        acc[f"{kind}_{mode}"] = [torch.cat([(q[c][i] - ref[c][i]).norm(dim=-1) / ref[c][i].norm(dim=-1)
                                            for c in range(k)]).median().item() for i in range(L)]
    print("  블록   int8 전체   int8 토큰마다   fp8 전체")
    for i in sorted({i for i in (0, 1, 2, 3, 4, 5, 8, 12, 16, 20, 24, 25, 26, 27, L - 1) if i < L}):
        print(f"  {i:>3}{acc['int8_all'][i]:>11.1%}{acc['int8_token'][i]:>14.1%}{acc['fp8_all'][i]:>13.1%}")

    print("\n[4] 블록 하나만 8비트로 바꿨을 때 loss 증가 (큰 순서 6개, ±는 조각 간 표준오차)")
    res["single"] = {}
    for kind in ("int8", "fp8"):
        rows = []
        for i in range(L):
            with Quant(model, kind, "all", block=i):
                d = [a - b for a, b in zip(losses(model, chunks), base)]
            rows.append({"block": i, "d": sum(d) / n, "se": st.stdev(d) / math.sqrt(n)})
        res["single"][kind] = rows
        top = sorted(rows, key=lambda r: -r["d"])[:6]
        print(f"  {kind:<5}" + "  ".join(f"{r['block']}번 {r['d']:+.4f}±{r['se']:.4f}" for r in top))
        print(f"       {L}개 블록의 증가를 모두 더하면 {sum(r['d'] for r in rows):+.4f}")
    return res


if __name__ == "__main__":
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(DEV).eval()
    res = run(model, load_chunks(tok), tok)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"model": MODEL, "n_chunk": N_CHUNK, "len": LEN, **res}, open(OUT, "w"), ensure_ascii=False, indent=1)
    print("\n저장:", OUT)
