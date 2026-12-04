"""Fixed-sample analytical policy gradient and finite-difference check; CPU only."""
import argparse
import math
from bandit import softmax


def advantages(rewards):
    mean = sum(rewards) / len(rewards)
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / len(rewards))
    return [(r - mean) / (std + 1e-4) for r in rewards]


def loss(logits, old_prob, advantage):
    return -softmax(logits)[0] / old_prob * advantage


def clipped_surrogate(ratio, advantage, epsilon=0.2):
    """单项PPO/GRPO裁剪目标（待最大化）；不含KL、token聚合或自动求导。"""
    if not all(math.isfinite(x) for x in (ratio, advantage, epsilon)):
        raise ValueError('参数必须为有限数')
    if ratio < 0 or not 0 < epsilon < 1:
        raise ValueError('ratio须非负，epsilon须在(0,1)')
    clipped_ratio = min(max(ratio, 1 - epsilon), 1 + epsilon)
    return min(ratio * advantage, clipped_ratio * advantage)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--advantage', type=float, default=1.)
    args = ap.parse_args()
    if not math.isfinite(args.advantage):
        ap.error('advantage must be finite')
    for rewards in ([1., 0., 0., 1.], [0.] * 4, [1.] * 4):
        print('rewards=', rewards, 'advantages=', advantages(rewards))
    logits = [0.] * 3
    p = softmax(logits)
    # old probability is a fixed constant, so ratio=1 does not mean zero gradient.
    grad = [-args.advantage * (float(j == 0) - p[j]) for j in range(3)]
    numeric = []
    for j in range(3):
        plus, minus = logits.copy(), logits.copy()
        plus[j] += 1e-5
        minus[j] -= 1e-5
        numeric.append((loss(plus, p[0], args.advantage) - loss(minus, p[0], args.advantage)) / 2e-5)
    print('ratio=1; analytical gradient=', grad, 'finite difference=', numeric)
    print('before=', p, 'after=', softmax([x - .1 * g for x, g in zip(logits, grad)]))


if __name__ == '__main__':
    main()
