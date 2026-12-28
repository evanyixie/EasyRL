#!/usr/bin/env python3
"""评估指定数据划分上的准确率，默认 eval 验证集；--split test 用于最终测试。

这个脚本故意做得简单：直接 transformers 生成，不接 vLLM。
目的不是压测，是给你一个可信的、能重复的评测口径。

用法：
    python 04-实验代码/eval.py --data ./06-实验产物/01-数据/gsm8k_trl --model ./models/qwen05 --limit 200
    python 04-实验代码/eval.py --data ./06-实验产物/01-数据/gsm8k_trl --model ./06-实验产物/02-训练/exp1/final --samples 4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import random
import re
import math

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rewards import answers_match, extract_final_number  # noqa: E402
from rewards import format_reward
from experiment_io import metadata, sha256, write_json
from pathlib import Path
from answer_rules import score


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="含 eval.jsonl 的目录")
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=200, help="测多少条，0 表示全部")
    ap.add_argument("--samples", type=int, default=1, help="1=贪心生成一条；大于1=随机采样多条并投票")
    ap.add_argument("--split", choices=["eval", "test"], default="eval")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument('--reward-rule', choices=['v1', 'v2'], default='v2', help='版本化答案与格式规则；旧结果为v1')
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
    # Invalid answers count as a vote category; ties use first occurrence.
    if not values:
        return None
    counts = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    return max(counts.items(), key=lambda kv: kv[1])[0]


def main():
    args = parse_args()
    if not math.isfinite(args.top_p) or not 0 < args.top_p <= 1 or args.top_k < 0:
        raise SystemExit('top-p必须在(0,1]，top-k必须非负')
    if not Path(args.model).is_dir():
        raise SystemExit('请指定已下载的本地模型目录；评估不隐式下载模型')
    if not args.out or Path(args.out).exists() or Path(args.out + '.meta.json').exists():
        raise SystemExit('请通过--out指定尚不存在的结果文件，避免丢失或覆盖实验记录')
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        raise SystemExit("temperature 必须是正有限数")
    if min(args.samples, args.batch_size, args.max_new_tokens) < 1 or args.limit < 0:
        raise SystemExit("samples/batch-size/max-new-tokens 必须为正，limit 不能为负")
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(f"缺依赖：{exc}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rows = load_eval(os.path.join(args.data, f"{args.split}.jsonl"), args.limit)
    if not rows:
        raise SystemExit("评测数据为空")
    split_name = '验证集' if args.split == 'eval' else '最终测试集'
    decode_name = '贪心解码' if args.samples == 1 else '随机采样并投票'
    print(f"{split_name} {len(rows)} 条，每题 {args.samples} 条回答（{decode_name}）")

    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left", local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if not torch.cuda.is_available():
        raise SystemExit('本评估入口需要GPU；无卡时仅检查环境和数据')
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16,
                                               local_files_only=True).to('cuda')
    model.eval()

    results = []
    correct = 0
    total_len = 0
    sample_correct = format_correct = truncated = same_reward_groups = 0

    for start in range(0, len(rows), args.batch_size):
        batch = rows[start : start + args.batch_size]
        texts = [
            tokenizer.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
            for r in batch
        ]
        # apply_chat_template 已添加模型需要的特殊标记，分词时不再重复添加。
        inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=False,
                           add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.samples > 1,
                temperature=args.temperature if args.samples > 1 else None,
                top_p=args.top_p if args.samples > 1 else None,
                top_k=args.top_k if args.samples > 1 else None,
                num_beams=1,
                num_return_sequences=args.samples,
                pad_token_id=tokenizer.pad_token_id,
            )
        gen = out[:, inputs["input_ids"].shape[1] :]
        decoded = tokenizer.batch_decode(gen, skip_special_tokens=True)

        for i, row in enumerate(batch):
            comps = decoded[i * args.samples : (i + 1) * args.samples]
            scored = [score(c, row.get('ground_truth'), args.reward_rule) for c in comps]
            preds = [s['prediction'] for s in scored]
            pred = majority(preds)
            ok = answers_match(pred, row.get("ground_truth"))
            sample_scores = [s['correct'] for s in scored]
            sample_correct += sum(sample_scores)
            format_correct += sum(s['format_ok'] for s in scored)
            same_reward_groups += int(len(set(sample_scores)) == 1)
            # Determine EOS termination from token IDs, not decoded character length.
            eos = model.generation_config.eos_token_id
            eos_ids = [] if eos is None else (eos if isinstance(eos, list) else [eos])
            generated = gen[i * args.samples : (i + 1) * args.samples].tolist()
            eos_detected = [any(t in eos_ids for t in tokens) for tokens in generated]
            truncated += sum(not flag for flag in eos_detected)
            correct += int(ok)
            total_len += sum(len(c) for c in comps) / len(comps)
            results.append(
                {
                    "question": row["prompt"][-1]["content"],
                    "prompt": row["prompt"],
                    "ground_truth": row.get("ground_truth"),
                    "pred": pred,
                    "correct": ok,
                    "completion": comps[0][:800],
                    "completions": comps,
                    "predictions": preds,
                    "sample_correct": sample_scores,
                    "eos_detected": eos_detected,
                    "generated_token_ids": generated,
                    'reward_rule': args.reward_rule,
                    'extraction_details': scored,
                }
            )
        print(f"  已测 {min(start + args.batch_size, len(rows))}/{len(rows)}", end="\r")

    acc = correct / len(results) if results else 0.0
    metric_name = '贪心准确率' if args.samples == 1 else '投票准确率'
    print(f"\n\n{metric_name}：{correct}/{len(results)} = {acc:.3f}")
    print(f"平均回答长度：{total_len / max(len(results), 1):.0f} 字符")
    count = len(results) * args.samples
    single_name = '贪心正确率' if args.samples == 1 else '单条采样正确率'
    print(f"{single_name}：{sample_correct / count:.3f}；格式率：{format_correct / count:.3f}")
    print(f"未检测到 EOS 比例（截断诊断）：{truncated / count:.3f}")
    if args.samples > 1:
        print(f"正确性同分组比例：{same_reward_groups / len(results):.3f}（不含格式奖励）")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"逐条结果写到 {args.out}")
        write_json(args.out + '.meta.json', metadata(args,
            data_sha256=sha256(os.path.join(args.data, f'{args.split}.jsonl')),
            model_path=str(Path(args.model).resolve()),
            generation_config=model.generation_config.to_dict(),
            metrics={'correct': correct, 'total': len(results), 'accuracy': acc,
                     'sample_accuracy': sample_correct/count, 'format_rate': format_correct/count,
                     'no_eos_rate': truncated/count, 'same_reward_group_rate': same_reward_groups/len(results)}))

    wrong = [r for r in results if not r["correct"]]
    if wrong:
        print(f"\n答错样例（共 {len(wrong)} 条，展示 2 条）：")
        for r in wrong[:2]:
            print(f"  答案 {r['ground_truth']}，模型给了 {r['pred']}")
            print(f"  {r['completion'][:200]}…\n")

    print("提醒：这个脚本只用于自己做对照。对外报数要说明模型、数据、种子和评测口径。")


if __name__ == "__main__":
    main()
