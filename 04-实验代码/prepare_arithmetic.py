"""Generate disjoint train/validation/final-test arithmetic prompts, no dependencies."""
import argparse
import json
import random
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', default='06-实验产物/01-数据/arithmetic')
    ap.add_argument('--max-number', type=int, default=40)
    ap.add_argument('--train-size', type=int, default=500)
    ap.add_argument('--eval-size', type=int, default=100)
    ap.add_argument('--test-size', type=int, default=100)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    sizes = [args.train_size, args.eval_size, args.test_size]
    if args.max_number < 1 or min(sizes) < 1:
        ap.error('max-number and split sizes must be positive')
    # Unordered operand pairs remain in one split: a+b and b+a cannot leak.
    pairs = [(a, b) for a in range(args.max_number + 1)
             for b in range(a, args.max_number + 1)]
    if sum(sizes) > len(pairs):
        ap.error(f'need {sum(sizes)} pairs, only {len(pairs)} available; increase max-number')
    random.Random(args.seed).shuffle(pairs)
    root = Path(args.out)
    if any((root / name).exists() for name in ('train.jsonl', 'eval.jsonl', 'test.jsonl', 'manifest.json')):
        ap.error('目标数据已存在；请指定新的--out，避免覆盖已用于对照的数据')
    root.mkdir(parents=True, exist_ok=True)
    offset = 0
    for name, size in zip(['train', 'eval', 'test'], sizes):
        with (root / f'{name}.jsonl').open('w', encoding='utf-8') as f:
            for a, b in pairs[offset:offset + size]:
                row = {'prompt': [{'role': 'user', 'content':
                       f'计算 {a} + {b}。最后把答案写在 #### 后面。'}],
                       'ground_truth': str(a + b)}
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        offset += size
        print(f'{name}: {size}')
    (root / 'manifest.json').write_text(json.dumps(vars(args), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
