"""真实采样暴露的边界回归，不调用模型。"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from answer_rules import score


class AnswerRuleChecks(unittest.TestCase):
    def test_observed_and_adversarial(self):
        cases = [
            ('#### 18 + 21 = 39', '39', '39', False),
            ('###### 26 + 34 = 60', '60', '60', False),
            ('59\n\n18 + 21 = 39 (7)', '39', None, False),
            ('#### 18 + 21 = 40', '39', '40', False),
            ('#### 39', '39', '39', True),
            ('###### 39', '39', '39', False),
            ('答案是 39', '39', '39', False),
            ('#### 3/4', '3', None, False),
            ('#### 3e4', '3', None, False),
            ('#### 1,234', '1234', '1234', True),
            ('#### 12,34', '1234', None, False),
            ('#### 39\n#### 不知道', '39', None, False),
            ('#### __import__("os").system("echo nope")', '39', None, False),
        ]
        for text, truth, pred, fmt in cases:
            with self.subTest(text=text):
                result = score(text, truth)
                self.assertEqual(result['prediction'], pred)
                self.assertEqual(result['format_ok'], fmt)
        self.assertEqual(score('#### 18+21=39', '39', 'v1')['prediction'], '18')

    def test_rescore_preserves_source(self):
        with tempfile.TemporaryDirectory() as folder:
            source, out = Path(folder)/'source.jsonl', Path(folder)/'new.jsonl'
            row = dict(question='18+21', ground_truth='39', completions=['#### 18+21=39', '#### 39'], correct=False)
            source.write_text(json.dumps(row) + '\n', encoding='utf-8')
            before = source.read_bytes()
            command = [sys.executable, str(Path(__file__).with_name('rescore_results.py')), '--file', str(source), '--out', str(out)]
            self.assertEqual(subprocess.run(command, capture_output=True).returncode, 0)
            self.assertEqual(source.read_bytes(), before)
            result = json.loads(out.read_text(encoding='utf-8'))
            self.assertFalse(result['correct'])
            self.assertTrue(result['rescore']['v2']['correct'])
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)


if __name__ == '__main__':
    unittest.main()
