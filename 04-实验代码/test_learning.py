"""CPU regression checks for teaching mechanisms and data boundaries."""
import math
import unittest
from bandit import gradient_stats
from core_math import advantages
from delayed_choice import train
from prepare_data import split_rows
from rewards import accuracy_reward, answers_match, extract_final_number
from eval import majority


class LearningChecks(unittest.TestCase):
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
