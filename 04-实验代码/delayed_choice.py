"""Two-step MDP: take 1 now, or wait for a terminal reward. CPU only."""
import argparse
import csv
import math
import random
from pathlib import Path


def train(steps=400, seed=42, credit='return', gamma=1.0, terminal=3.0):
    rng = random.Random(seed)
    logit = 0.0
    rows = []
    for step in range(steps + 1):
        p_wait = 1 / (1 + math.exp(-logit))
        expected = (1 - p_wait) + p_wait * gamma * terminal
        rows.append((step, p_wait, expected))
        if step == steps:
            break
        gradient = 0.0
        for _ in range(32):
            wait = rng.random() < p_wait
            # State 0: take ends with reward 1; wait gives 0 and enters state 1.
            # State 1 has only one action and ends with reward terminal.
            immediate = 0.0 if wait else 1.0
            return_to_go = gamma * terminal if wait else 1.0
            weight = return_to_go if credit == 'return' else immediate
            gradient += weight * (float(wait) - p_wait)
        logit += .1 * gradient / 32
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--credit', choices=['return', 'immediate'], default='return')
    ap.add_argument('--gamma', type=float, default=1.0)
    ap.add_argument('--terminal', type=float, default=3.0)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--steps', type=int, default=400)
    ap.add_argument('--out', default='06-实验产物/03-结果/delayed.csv')
    args = ap.parse_args()
    if not 0 <= args.gamma <= 1 or not math.isfinite(args.terminal) or args.steps < 1:
        ap.error('gamma must be in [0,1], terminal finite, steps positive')
    rows = train(args.steps, args.seed, args.credit, args.gamma, args.terminal)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['step', 'p_wait', 'expected_discounted_return'])
        writer.writerows(rows)
    for step, p, ret in rows[::50]:
        print(f'step={step} p_wait={p:.4f} expected_return={ret:.4f}')
    print(f'Saved {path}')


if __name__ == '__main__':
    main()
