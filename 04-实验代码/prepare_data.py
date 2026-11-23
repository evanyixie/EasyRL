#!/usr/bin/env python3
"""把 GSM8K转成训练框架要的格式。

两种目标格式：
  --target trl   每行一个 json，字段 prompt / ground_truth，给 TRL 的 GRPOTrainer 用
  --target verl  三个 parquet，字段 prompt / reward_model / data_source / ability，给 verl 用

用法：
    python 04-实验代码/prepare_data.py --dataset gsm8k --target trl  --out 06-实验产物/01-数据/gsm8k_trl
    python 04-实验代码/prepare_data.py --dataset gsm8k --target verl --out 06-实验产物/01-数据/gsm8k_verl
    # 已经有本地原始文件时，加 --raw-dir 避免重复下载
    python 04-实验代码/prepare_data.py --dataset gsm8k --target trl --raw-dir 06-实验产物/01-数据/gsm8k_raw --out 06-实验产物/01-数据/gsm8k_trl
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import sys

# GSM8K 的最终答案写法是 "#### 72"，前面可能带货币符号或千分位逗号
ANSWER_RE = re.compile(r"####\s*([-+]?\$?[\d,]*\.?\d+)")
ANY_NUM_RE = re.compile(r"[-+]?\$?\d[\d,]*\.?\d*")

PROMPT_TEMPLATE = "请逐步思考，最后把最终答案放在 #### 之后。\n\n{question}"


# ---------------------------------------------------------------- 答案提取

def _normalize_number(text: str | None) -> str | None:
    """统一成可以比较的字符串。只处理数字，解析不出来返回 None。"""
    if text is None:
        return None
    s = text.strip().replace(",", "").replace("$", "").replace(" ", "")
    if not s:
        return None
    try:
        value = float(s)
    except ValueError:
        return None
    # 72.0 和 72 视为同一个答案
    if value.is_integer():
        return str(int(value))
    return str(value)


def extract_answer(solution: str) -> str | None:
    """从数据集的 answer 字段里取最终答案。"""
    if not solution:
        return None
    matches = ANSWER_RE.findall(solution)
    if matches:
        return _normalize_number(matches[-1])
    # 少数样本没有 #### 标记，退化成取最后一个数字
    numbers = ANY_NUM_RE.findall(solution)
    if numbers:
        return _normalize_number(numbers[-1])
    return None


# ---------------------------------------------------------------- 数据加载

def load_gsm8k(raw_dir: str | None):
    """优先读本地 parquet，没有就走 HF（记得设 HF_ENDPOINT）。"""
    from datasets import load_dataset

    if raw_dir:
        train_files = sorted(glob.glob(os.path.join(raw_dir, "main", "train*.parquet")))
        test_files = sorted(glob.glob(os.path.join(raw_dir, "main", "test*.parquet")))
        if train_files and test_files:
            return load_dataset(
                "parquet", data_files={"train": train_files, "test": test_files}
            )
        train_files = sorted(glob.glob(os.path.join(raw_dir, "train*.parquet")))
        test_files = sorted(glob.glob(os.path.join(raw_dir, "test*.parquet")))
        if train_files and test_files:
            return load_dataset("parquet", data_files={"train": train_files, "test": test_files})
        raise SystemExit("本地目录必须包含明确的 train/test parquet，或 main 子目录")

    return load_dataset("openai/gsm8k", "main")


# ---------------------------------------------------------------- 记录构造

def build_prompt(question: str) -> list[dict]:
    return [{"role": "user", "content": PROMPT_TEMPLATE.format(question=question.strip())}]


def to_trl_record(question: str, ground_truth: str) -> dict:
    return {"prompt": build_prompt(question), "ground_truth": ground_truth}


def to_verl_record(question: str, ground_truth: str, split: str, index: int) -> dict:
    return {
        "data_source": "gsm8k",
        "prompt": build_prompt(question),
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": ground_truth},
        "extra_info": {"split": split, "index": index},
    }


def convert(split_data, target: str, split_name: str):
    """把一个 split 转成记录列表，顺便丢掉答案提取失败的样本。"""
    records, dropped = [], 0
    for i, row in enumerate(split_data):
        gt = extract_answer(row["answer"])
        if gt is None:
            dropped += 1
            continue
        if target == "trl":
            records.append(to_trl_record(row["question"], gt))
        else:
            records.append(to_verl_record(row["question"], gt, split_name, i))
    if dropped:
        print(f"  {split_name}: 丢弃 {dropped} 条（答案提取失败）", file=sys.stderr)
    return records


# ---------------------------------------------------------------- 输出

def write_trl(records: dict[str, list[dict]], out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    for name, rows in records.items():
        path = os.path.join(out_dir, f"{name}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"  写入 {path}（{len(rows)} 条）")


def write_verl(records: dict[str, list[dict]], out_dir: str):
    from datasets import Dataset

    os.makedirs(out_dir, exist_ok=True)
    names = {"train": "train.parquet", "eval": "val.parquet", "test": "test.parquet"}
    for name, rows in records.items():
        path = os.path.join(out_dir, names.get(name, f"{name}.parquet"))
        Dataset.from_list(rows).to_parquet(path)
        print(f"  写入 {path}（{len(rows)} 条）")


# ---------------------------------------------------------------- 主流程


def split_rows(train, test, train_size, eval_size, seed):
    def unique(rows):
        result = {}
        for row in rows:
            result.setdefault(row["question"].strip(), row)
        return list(result.values())
    test_rows = unique(test)
    held_out = {r["question"].strip() for r in test_rows}
    pool = [r for r in unique(train) if r["question"].strip() not in held_out]
    random.Random(seed).shuffle(pool)
    if eval_size >= len(pool):
        raise ValueError("验证集过大，无法留下训练数据")
    eval_rows, train_rows = pool[:eval_size], pool[eval_size:]
    if train_size:
        train_rows = train_rows[:train_size]
    return train_rows, eval_rows, test_rows

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="gsm8k", choices=["gsm8k"], help="目前只支持 gsm8k")
    ap.add_argument("--target", required=True, choices=["trl", "verl"])
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--raw-dir", default=None, help="本地原始数据目录，给了就不联网")
    ap.add_argument("--train-size", type=int, default=1000, help="训练集条数，0 表示全量")
    ap.add_argument("--eval-size", type=int, default=200, help="从官方 train 留出的验证条数")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.train_size < 0 or args.eval_size < 1:
        ap.error("train-size 必须非负，eval-size 必须为正")

    print(f"加载 {args.dataset} …")
    ds = load_gsm8k(args.raw_dir)
    print(f"  原始规模：train {len(ds['train'])} / test {len(ds['test'])}")

    train_rows, eval_rows, test_rows = split_rows(ds["train"], ds["test"], args.train_size, args.eval_size, args.seed)

    print("转换中 …")
    payload = {
        "train": convert(train_rows, args.target, "train"),
        "eval": convert(eval_rows, args.target, "eval"),
        "test": convert(test_rows, args.target, "test"),
    }

    print(f"写出到 {args.out}")
    if args.target == "trl":
        write_trl(payload, args.out)
    else:
        write_verl(payload, args.out)

    if not all(payload.values()):
        raise SystemExit("转换后出现空划分，请检查答案与数据规模")
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "counts": {k: len(v) for k, v in payload.items()},
                   "split_policy": "eval from official train; official test held out"}, f, ensure_ascii=False, indent=2)
    sample = payload["train"][0]
    print("\n样例（train 第一条）：")
    print(json.dumps(sample, ensure_ascii=False, indent=2)[:600])

    print(
        "\n下一步（仅 TRL JSONL 可使用以下脚本；verl 请读取 train/val/test.parquet）：\n"
        f"  训练  python 04-实验代码/train_grpo.py --model ./models/qwen05 --data {args.out} --output 06-实验产物/02-训练/exp1\n"
        f"  评测  python 04-实验代码/eval.py --data {args.out} --model ./models/qwen05"
    )


if __name__ == "__main__":
    main()
