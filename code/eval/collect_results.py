"""lm-eval 결과 파일(results_*.json)을 모아 조건과 점수를 한 표로 찍는다.

한 줄 = (실행 한 번, 과제 하나). 조건 칸(모델, dtype, shot, chat template, 문제 수)을
점수와 같은 줄에 두어서, 일주일 뒤에 봐도 무엇을 잰 건지 알 수 있게 한다.

사용법:
  python collect_results.py <폴더 또는 results 파일> [더 많은 폴더 ...] [--csv 저장경로.csv]
예:
  python collect_results.py eval/base_1204
  python collect_results.py eval/base_1204 eval/fewshot_1204 --csv ~/llm-study/llm-inference-from-scratch/measurements/eval_1204.csv
"""

import csv
import glob
import json
import os
import sys

# 표에 기본으로 보여 줄 과제. mmlu는 하위 과목 57개 대신 묶음 점수만 보여 준다.
MAIN_TASKS = ["arc_easy", "arc_challenge", "hellaswag", "mmlu",
              "mmlu_humanities", "mmlu_social_sciences", "mmlu_stem", "mmlu_other"]


def find_result_files(args):
    files = []
    for a in args:
        if os.path.isdir(a):
            files += glob.glob(os.path.join(a, "**", "results_*.json"), recursive=True)
        else:
            files += glob.glob(a)
    return sorted(files)


def parse_model_args(s):
    """'pretrained=Qwen/X,dtype=bfloat16' 같은 문자열을 사전으로."""
    out = {}
    if isinstance(s, dict):
        return s
    for part in (s or "").split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def n_effective(n_samples, task):
    """n-samples의 한 칸은 {"original": 2376, "effective": 1000} 모양."""
    v = n_samples.get(task)
    if isinstance(v, dict):
        return v.get("effective")
    if isinstance(v, (list, tuple)) and len(v) == 2:
        return v[1]
    return None


def fmt(v, stderr):
    if v is None:
        return "", ""
    try:
        return f"{float(v) * 100:.1f}", (f"{float(stderr) * 100:.1f}" if stderr not in (None, "N/A") else "")
    except (TypeError, ValueError):
        return str(v), ""


def main():
    argv = sys.argv[1:]
    csv_path = None
    if "--csv" in argv:
        i = argv.index("--csv")
        csv_path = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]

    rows = []
    for path in find_result_files(argv):
        with open(path, encoding="utf-8") as f:
            r = json.load(f)
        cfg = r.get("config", {})
        margs = parse_model_args(cfg.get("model_args"))
        model = margs.get("pretrained", "?").split("/")[-1]
        dtype = margs.get("dtype", "?")
        chat = "켬" if r.get("chat_template") else "끔"
        run = os.path.relpath(os.path.dirname(os.path.dirname(path)))

        for task, metrics in r.get("results", {}).items():
            if task not in MAIN_TASKS:
                continue
            acc, acc_se = fmt(metrics.get("acc,none"), metrics.get("acc_stderr,none"))
            nrm, nrm_se = fmt(metrics.get("acc_norm,none"), metrics.get("acc_norm_stderr,none"))
            rows.append({
                "run": run,
                "model": model,
                "dtype": dtype,
                "shot": r.get("n-shot", {}).get(task, ""),
                "chat": chat,
                "task": task,
                "n": n_effective(r.get("n-samples", {}), task) or "",
                "acc": acc, "acc_se": acc_se,
                "acc_norm": nrm, "acc_norm_se": nrm_se,
                "time_s": r.get("total_evaluation_time_seconds", ""),
            })

    if not rows:
        print("results_*.json을 찾지 못했어요. 경로를 확인하세요.")
        return

    rows.sort(key=lambda x: (x["task"], x["run"], x["model"], str(x["shot"]), x["chat"]))

    head = ["run", "model", "dtype", "shot", "chat", "task", "n",
            "acc(%)", "±se", "acc_norm(%)", "±se"]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for x in rows:
        vals = [x["run"], x["model"], x["dtype"], x["shot"], x["chat"], x["task"], x["n"],
                x["acc"], x["acc_se"], x["acc_norm"], x["acc_norm_se"]]
        print("| " + " | ".join(str(v) for v in vals) + " |")
    print("\nn = 실제로 푼 문제 수(mmlu 묶음은 비어 있을 수 있음), ±se = 표준오차(%p)")

    if csv_path:
        os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"CSV 저장: {csv_path}")


if __name__ == "__main__":
    main()
