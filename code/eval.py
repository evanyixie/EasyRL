#!/usr/bin/env python3
"""在自留测试集上算准确率。用来判断「奖励涨了，模型是不是真的变强了」。

这个脚本故意做得简单：直接 transformers 生成，不接 vLLM。
目的不是压测，是给你一个可信的、能重复的评测口径。

用法：
    python code/eval.py --data ./data/gsm8k_trl --model ./models/qwen05 --limit 200
    python code/eval.py --data ./data/gsm8k_trl --model ./runs/exp1/final --samples 4
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rewards import answers_match, extract_final_number  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="含 eval.jsonl 的目录")
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=200, help="测多少条，0 表示全部")
    ap.add_argument("--samples", type=int, default=1, help="每题采几条，多数投票")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out", default=None, help="把逐条结果写到这个 jsonl")
    return ap.parse_args()


def load_eval(path: str, limit: int):
    if not os.path.exists(path):
        raise SystemExit(f"找不到 {path}")
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def majority(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    counts = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    return max(counts.items(), key=lambda kv: kv[1])[0]


def main():
    args = parse_args()
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(f"缺依赖：{exc}")

    rows = load_eval(os.path.join(args.data, "eval.jsonl"), args.limit)
    print(f"测试集 {len(rows)} 条，每题采 {args.samples} 条")

    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype="auto", device_map="auto")
    model.eval()

    results = []
    correct = 0
    total_len = 0

    for start in range(0, len(rows), args.batch_size):
        batch = rows[start : start + args.batch_size]
        texts = [
            tokenizer.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
            for r in batch
        ]
        inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.samples > 1,
                temperature=args.temperature if args.samples > 1 else None,
                num_return_sequences=args.samples,
                pad_token_id=tokenizer.pad_token_id,
            )
        gen = out[:, inputs["input_ids"].shape[1] :]
        decoded = tokenizer.batch_decode(gen, skip_special_tokens=True)

        for i, row in enumerate(batch):
            comps = decoded[i * args.samples : (i + 1) * args.samples]
            preds = [extract_final_number(c) for c in comps]
            pred = majority(preds)
            ok = answers_match(pred, row.get("ground_truth"))
            correct += int(ok)
            total_len += sum(len(c) for c in comps) / len(comps)
            results.append(
                {
                    "question": row["prompt"][-1]["content"][:200],
                    "ground_truth": row.get("ground_truth"),
                    "pred": pred,
                    "correct": ok,
                    "completion": comps[0][:800],
                }
            )
        print(f"  已测 {min(start + args.batch_size, len(rows))}/{len(rows)}", end="\r")

    acc = correct / len(results) if results else 0.0
    print(f"\n\n准确率：{correct}/{len(results)} = {acc:.3f}")
    print(f"平均回答长度：{total_len / max(len(results), 1):.0f} 字符")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"逐条结果写到 {args.out}")

    wrong = [r for r in results if not r["correct"]]
    if wrong:
        print(f"\n答错样例（共 {len(wrong)} 条，展示 2 条）：")
        for r in wrong[:2]:
            print(f"  答案 {r['ground_truth']}，模型给了 {r['pred']}")
            print(f"  {r['completion'][:200]}…\n")

    print("提醒：这个脚本只用于自己做对照。对外报数要说明模型、数据、种子和评测口径。")


if __name__ == "__main__":
    main()
