"""Temperature and sampling at one fixed context; CPU and standard library only."""
import argparse
import math
import random
from collections import Counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--temperature', type=float, default=1.0)
    args = parser.parse_args()
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error('temperature must be finite and greater than zero')

    tokens = ['5', '6', '.']
    # Synthetic logits: at temperature=1 their probabilities are 0.6, 0.3, 0.1.
    logits = [math.log(p) for p in [0.6, 0.3, 0.1]]
    weights = [math.exp((z - max(logits)) / args.temperature) for z in logits]
    probs = [w / sum(weights) for w in weights]
    # log_softmax: log probability from scaled logits, without logging rounded probs.
    log_normalizer = math.log(sum(weights))
    log_probs = [(z - max(logits)) / args.temperature - log_normalizer for z in logits]
    rng = random.Random(42)
    draws = rng.choices(tokens, weights=probs, k=1000)
    counts = Counter(draws)

    print('temperature =', args.temperature)
    print('probs =', dict(zip(tokens, [round(p, 6) for p in probs])))
    print('log_probs =', dict(zip(tokens, [round(p, 6) for p in log_probs])))
    print('counts_in_1000_draws =', {t: counts[t] for t in tokens})


if __name__ == '__main__':
    main()
