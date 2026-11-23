"""Three-action REINFORCE; standard library only, no GPU required."""
import argparse
import csv
import math
import random
from pathlib import Path


def softmax(logits):
    weights = [math.exp(x - max(logits)) for x in logits]
    return [x / sum(weights) for x in weights]


def gradient_stats(probs, rewards, baseline):
    # Score-function gradient, not a derivative through the baseline.
    grads = [[(r - baseline) * (float(a == j) - probs[j])
              for j in range(3)] for a, r in enumerate(rewards)]
    mean = [sum(probs[a] * grads[a][j] for a in range(3)) for j in range(3)]
    variance = sum(probs[a] * sum((grads[a][j] - mean[j]) ** 2
                   for j in range(3)) for a in range(3))
    return grads, mean, variance


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline', choices=['none', 'mean'], default='none')
    ap.add_argument('--rewards', type=float, nargs=3, default=[1., 2., 3.])
    ap.add_argument('--steps', type=int, default=300)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=.1)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', default='06-实验产物/03-结果/bandit.csv')
    args = ap.parse_args()
    if args.steps < 1 or args.batch_size < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        ap.error('steps, batch-size and lr must be positive')
    if not all(math.isfinite(x) for x in args.rewards):
        ap.error('rewards must be finite')
    rng = random.Random(args.seed)
    logits = [0., 0., 0.]
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['step', 'p0', 'p1', 'p2', 'expected_reward', 'grad_variance'])
        for step in range(args.steps + 1):
            probs = softmax(logits)
            expected = sum(p * r for p, r in zip(probs, args.rewards))
            baseline = expected if args.baseline == 'mean' else 0.
            grads, _, variance = gradient_stats(probs, args.rewards, baseline)
            writer.writerow([step, *probs, expected, variance])
            if step % 50 == 0 or step == args.steps:
                print(f'{step:4} probs={[round(p, 4) for p in probs]} '
                      f'expected={expected:.4f} grad_variance={variance:.4f}')
            if step == args.steps:
                break
            actions = rng.choices(range(3), weights=probs, k=args.batch_size)
            estimate = [sum(grads[a][j] for a in actions) / len(actions) for j in range(3)]
            logits = [x + args.lr * g for x, g in zip(logits, estimate)]
    print(f'Saved {path}')


if __name__ == '__main__':
    main()
