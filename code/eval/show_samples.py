"""lm-eval이 남긴 samples_*.jsonl을 사람이 읽기 좋게 풀어 보여 준다.

객관식(multiple_choice) 과제에서 문제 하나마다
  - 모델에 실제로 들어간 프롬프트(context)
  - 보기마다 붙여 넣은 이어 쓰기(continuation)
  - 보기별 log-likelihood, 글자 수, 글자 수로 나눈 값
  - acc가 고른 보기(pred), acc_norm이 고른 보기(pred_norm), 정답(gold)
을 한 화면에 찍는다.

사용법:
  python show_samples.py <samples_*.jsonl 경로> [보여줄 문제 수, 기본 3]
"""

import json
import sys


def to_pair(x):
    """filtered_resps의 한 칸 ["-12.3", "False"]를 (float, bool)로 바꾼다.
    lm-eval은 저장할 때 숫자와 True/False를 전부 문자열로 바꿔 둔다."""
    while isinstance(x, list) and len(x) == 1 and isinstance(x[0], list):
        x = x[0]  # 한 겹 더 싸여 있으면 벗긴다
    return float(x[0]), str(x[1]) == "True"


def main():
    path = sys.argv[1]
    n_show = int(sys.argv[2]) if len(sys.argv) > 2 else 3

    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    print(f"파일: {path}")
    print(f"문제 수: {len(rows)}\n")

    for row in rows[:n_show]:
        args = row["arguments"]  # {"gen_args_0": {"arg_0": 프롬프트, "arg_1": 보기}, ...}
        keys = sorted(args, key=lambda k: int(k.split("_")[-1]))
        context = args[keys[0]]["arg_0"]
        conts = [args[k]["arg_1"] for k in keys]
        pairs = [to_pair(r) for r in row["filtered_resps"]]
        lls = [p[0] for p in pairs]

        # lm-eval은 보기 앞에 붙인 구분자(공백 한 칸)를 빼고 글자 수를 센다
        lens = [len(c[1:]) if c.startswith(" ") else len(c) for c in conts]
        norm = [ll / n for ll, n in zip(lls, lens)]
        pred = max(range(len(lls)), key=lambda i: lls[i])
        pred_norm = max(range(len(norm)), key=lambda i: norm[i])
        gold = int(row["target"]) if str(row["target"]).isdigit() else row["target"]

        print("=" * 70)
        print(f"doc_id {row['doc_id']}   정답(gold) = {gold}")
        print("-" * 70)
        print("[모델에 들어간 프롬프트]")
        print(context)
        print("-" * 70)
        print(f"{'보기':>4} {'loglik':>9} {'글자수':>6} {'loglik/글자':>11}  표시  이어 쓰기")
        for i, (c, ll, n, nm) in enumerate(zip(conts, lls, lens, norm)):
            mark = ""
            mark += "A" if i == pred else " "
            mark += "N" if i == pred_norm else " "
            mark += "*" if i == gold else " "
            print(f"{i:>4} {ll:>9.3f} {n:>6} {nm:>11.4f}  {mark}  {c!r}")
        print(f"acc = {row.get('acc')}   acc_norm = {row.get('acc_norm')}")
        print("(A = acc가 고른 보기, N = acc_norm이 고른 보기, * = 정답)\n")


if __name__ == "__main__":
    main()
