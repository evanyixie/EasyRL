"""无训练依赖的回归检查：拒绝错误环境、模型文件、奖励错位和覆盖输出。"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from training_checks import check_environment, check_model_files, evidence_reward, EXPECTED


class TrainingChecks(unittest.TestCase):
    def test_platform_and_version_fail_closed(self):
        with patch('training_checks.platform.system', return_value='Windows'):
            with self.assertRaises(SystemExit):
                check_environment()
        with patch('training_checks.platform.system', return_value='Linux'), \
             patch('training_checks.platform.python_version_tuple', return_value=('3', '12', '3')), \
             patch('training_checks.importlib.metadata.version', side_effect=lambda n: EXPECTED[n]):
            check_environment()
        with patch('training_checks.platform.system', return_value='Linux'), \
             patch('training_checks.platform.python_version_tuple', return_value=('3', '12', '3')), \
             patch('training_checks.importlib.metadata.version', return_value='0.0'):
            with self.assertRaises(SystemExit):
                check_environment()

    def test_missing_model_and_reward_alignment(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(SystemExit):
                check_model_files(root)
            reward = evidence_reward(root)
            with self.assertRaises(ValueError):
                reward(['q'], ['#### 5'], [])
            values = reward(['q', 'q'], ['#### 5', '#### 6'], ['5', '5'])
            self.assertEqual(values, [1., 0.])
            rows = [json.loads(s) for s in (Path(root) / 'rollouts.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertEqual([r['completion'] for r in rows], ['#### 5', '#### 6'])
            self.assertFalse(rows[1]['score']['correct'])

    def test_lora_and_resume_rejected_before_import(self):
        script = str(Path(__file__).with_name('train_grpo.py'))
        for extra in (['--use-lora'], ['--resume-from-checkpoint', 'anything']):
            result = subprocess.run([sys.executable, script, '--model', 'missing', '--data', 'missing', *extra],
                                    capture_output=True, encoding='utf-8')
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn('ModuleNotFoundError', result.stderr)

    def test_eos_report_rejects_legacy_and_shows_exact_candidate(self):
        script = str(Path(__file__).with_name('inspect_results.py'))
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'results.jsonl'
            row = dict(question='q', ground_truth='5', completions=['#### 5', 'unfinished'])
            path.write_text(json.dumps(row) + '\n', encoding='utf-8')
            result = subprocess.run([sys.executable, script, '--file', str(path), '--no-eos'],
                                    capture_output=True, encoding='utf-8')
            self.assertNotEqual(result.returncode, 0)
            row['eos_detected'] = [True, False]
            path.write_text(json.dumps(row) + '\n', encoding='utf-8')
            result = subprocess.run([sys.executable, script, '--file', str(path), '--no-eos'],
                                    capture_output=True, encoding='utf-8')
            self.assertEqual(result.returncode, 0, result.stderr)
            output = json.loads(result.stdout)
            self.assertEqual(output['candidate'], 2)
            self.assertEqual(output['completion'], 'unfinished')


if __name__ == '__main__':
    unittest.main()
