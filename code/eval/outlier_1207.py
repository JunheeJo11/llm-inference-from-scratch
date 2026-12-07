"""12/7 FP8 대 INT8: 활성값 이상값이 있을 때 어느 쪽이 덜 망가지는지 본다.

가중치는 bf16 그대로 두고, 블록 안 선형층의 "입력(활성값)"만 8비트로 바꿨다가 되돌린다(가짜 양자화).
그래서 속도는 의미가 없고, 오차와 loss만 본다.
  python outlier_1207.py
"""
import json, math, os, statistics as st, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-1.5B-Instruct"
N_CHUNK, LEN = 16, 512
OUT = "compare/quant_1207/outlier.json"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def fake_quant(x, kind, per_token):
    """8비트로 바꿨다가 되돌린 값. 스케일은 최댓값에 맞춘다(대칭, 동적)."""
    x = x.float()
    m = x.abs().amax(-1, keepdim=True) if per_token else x.abs().max()
    m = m.clamp(min=1e-8)
    if kind == "int8":
        s = m / 127                       # 눈금 간격이 어디서나 같음
        return (x / s).round().clamp(-127, 127) * s
    s = m / 448                           # FP8 E4M3의 최댓값 448
    return (x / s).clamp(-448, 448).to(torch.float8_e4m3fn).float() * s


def load_chunks(tok):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tok("".join(ds["text"])[:200000], return_tensors="pt").input_ids[0]
    return ids[: N_CHUNK * LEN].view(N_CHUNK, LEN)


def linears(model):
    return [(n, m) for n, m in model.named_modules()
            if isinstance(m, torch.nn.Linear) and ".layers." in n]


@torch.no_grad()
def mean_loss(model, chunks):
    tot = 0.0
    for c in chunks:
        c = c[None].to(DEV)
        lg = model(c).logits[0, :-1].float()
        tot += torch.nn.functional.cross_entropy(lg, c[0, 1:]).item()
    return tot / len(chunks)


@torch.no_grad()
def layer_stats(model, chunk):
    """원래 활성값에서 층마다 이상값 크기와 8비트 오차를 잰다."""
    rows, hs = [], []

    def make(name):
        def hook(mod, args):
            x = args[0].float()
            a, nz = x.abs(), x != 0
            r = {"name": name, "max": a.max().item(), "median": a.median().item()}
            for k in ("int8", "fp8"):
                q = fake_quant(x, k, False)
                r[k + "_zero"] = ((q == 0) & nz).float().mean().item()
                r[k + "_err"] = ((q - x).abs()[nz] / a[nz]).median().item()
            rows.append(r)
        return hook

    for n, m in linears(model):
        hs.append(m.register_forward_pre_hook(make(n)))
    model(chunk[None].to(DEV))
    for h in hs:
        h.remove()
    return rows


def run(model, chunks):
    rows = layer_stats(model, chunks[0])
    for r in rows:
        r["ratio"] = r["max"] / max(r["median"], 1e-12)
    print("\n[1] 선형층 종류별 (활성값 전체에 스케일 하나, 28층의 중앙값)")
    print(f"{'층 종류':<12}{'최대/중앙값':>12}{'INT8 0된 비율':>15}{'FP8 0된 비율':>14}{'INT8 오차':>11}{'FP8 오차':>10}")
    for kind in ("q_proj", "o_proj", "gate_proj", "down_proj"):
        g = [r for r in rows if r["name"].endswith(kind)]
        f = lambda k: st.median(r[k] for r in g)
        print(f"{kind:<12}{f('ratio'):>14.0f}{f('int8_zero'):>17.1%}{f('fp8_zero'):>16.1%}{f('int8_err'):>13.1%}{f('fp8_err'):>12.1%}")
    print("\n[2] 이상값이 가장 심한 층 5개")
    for r in sorted(rows, key=lambda r: -r["ratio"])[:5]:
        print(f"  {r['name']:<38} 최대 {r['max']:9.1f}  중앙값 {r['median']:.4f}  INT8 0된 비율 {r['int8_zero']:.1%}  FP8 {r['fp8_zero']:.1%}")

    print(f"\n[3] 활성값만 8비트로 했을 때 loss ({len(chunks)}조각 x {chunks.shape[1]}토큰, 낮을수록 좋음)")
    losses = {"bf16": mean_loss(model, chunks)}
    print(f"  {'bf16 (기준)':<24} loss {losses['bf16']:.4f}  ppl {math.exp(losses['bf16']):.2f}")
    for per_token in (False, True):
        for kind in ("int8", "fp8"):
            hs = [m.register_forward_pre_hook(
                lambda mod, a, k=kind, p=per_token: (fake_quant(a[0], k, p).to(a[0].dtype),) + a[1:])
                for _, m in linears(model)]
            v = mean_loss(model, chunks)
            for h in hs:
                h.remove()
            name = f"{kind} {'토큰마다' if per_token else '전체 하나'}"
            losses[name] = v
            print(f"  {name:<24} loss {v:.4f}  ppl {math.exp(min(v, 50)):.2f}  ({v - losses['bf16']:+.4f})")
    return {"layers": rows, "loss": losses}


if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(DEV).eval()
    res = run(model, load_chunks(tok))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"model": MODEL, "n_chunk": N_CHUNK, "len": LEN, **res}, open(OUT, "w"), ensure_ascii=False, indent=1)
    print("\n저장:", OUT)
