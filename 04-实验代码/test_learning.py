"""CPU regression checks for teaching mechanisms and data boundaries."""
import math
import random
import unittest
from bandit import gradient_stats
from core_math import advantages
from delayed_choice import (train, sample_episode, compute_returns,
                            select_gradient_weight, estimate_policy_gradient)
from prepare_data import split_rows
from rewards import accuracy_reward, answers_match, extract_final_number
from eval import majority


class LearningChecks(unittest.TestCase):
    def test_episode_termination_and_returns(self):
        take = sample_episode(.5, random.Random(0), 3.)
        self.assertEqual([t['action'] for t in take], ['take'])
        self.assertTrue(take[-1]['terminated'])
        self.assertEqual(compute_returns(take, 1.), [1.])
        wait = sample_episode(.5, random.Random(1), 3.)
        self.assertEqual([t['action'] for t in wait], ['wait', 'collect'])
        self.assertEqual(wait[0]['next_state'], wait[1]['state'])
        self.assertFalse(wait[0]['terminated'])
        self.assertTrue(wait[1]['terminated'])
        self.assertEqual(compute_returns(wait, 1.), [3., 3.])
        self.assertAlmostEqual(compute_returns(wait, .2)[0], .6)

    def test_weighting_changes_gradient_not_episode(self):
        episode = sample_episode(.5, random.Random(1), 3.)
        returns = compute_returns(episode, 1.)
        immediate = select_gradient_weight(episode, returns, 'immediate')
        full_return = select_gradient_weight(episode, returns, 'return')
        self.assertEqual(immediate, 0.)
        self.assertEqual(full_return, 3.)
        self.assertEqual(estimate_policy_gradient(episode, .5, immediate), 0.)
        self.assertEqual(estimate_policy_gradient(episode, .5, full_return), 1.5)
        self.assertEqual([t['reward'] for t in episode], [0., 3.])

    def test_baseline_preserves_mean_gradient(self):
        p, r = [.2, .3, .5], [1., 2., 3.]
        _, first, _ = gradient_stats(p, r, 0.)
        _, second, _ = gradient_stats(p, r, 2.3)
        for a, b in zip(first, second):
            self.assertAlmostEqual(a, b)

    def test_reward_to_go_and_discount(self):
        for seed in [1, 42, 123]:
            self.assertGreater(train(seed=seed)[-1][1], .9)
            self.assertLess(train(seed=seed, credit='immediate')[-1][1], .1)
            self.assertLess(train(seed=seed, gamma=.2)[-1][1], .2)

    def test_degenerate_advantages(self):
        self.assertEqual(advantages([0.] * 4), [0.] * 4)
        a = advantages([1., 0., 0., 1.])
        self.assertAlmostEqual(sum(a), 0.)
        self.assertTrue(a[0] > 0 and a[1] < 0)

    def test_split_excludes_duplicates_and_test(self):
        rows = [{'question': str(i), 'answer': f'#### {i}'} for i in range(10)]
        parts = split_rows(rows + [rows[0]], [rows[0]], 0, 2, 42)
        keys = [{r['question'] for r in part} for part in parts]
        self.assertEqual([len(k) for k in keys], [7, 2, 1])
        self.assertTrue(all(not keys[i] & keys[j] for i in range(3) for j in range(i)))

    def test_reward_boundaries(self):
        with self.assertRaises(ValueError):
            accuracy_reward(['#### 1', '#### 2'], ['1'])
        self.assertFalse(answers_match('inf', 'inf'))
        self.assertIsNone(extract_final_number('#### ' + '9' * 400))

    def test_invalid_votes_count(self):
        self.assertIsNone(majority([None, None, '1']))
        self.assertEqual(majority(['1', None, '1']), '1')


if __name__ == '__main__':
    unittest.main()
