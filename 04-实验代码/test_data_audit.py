"""验证数据泄漏、错标和旧文件覆盖的防护，使用临时数据，不涉及GPU。"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from validate_data import validate
from experiment_io import write_json


class DataAuditChecks(unittest.TestCase):
    def test_generation_and_corruption(self):
        with tempfile.TemporaryDirectory() as folder:
            command = [sys.executable, str(Path(__file__).with_name('prepare_arithmetic.py')), '--out', folder]
            self.assertEqual(subprocess.run(command, capture_output=True).returncode, 0)
            self.assertEqual(validate(folder, True)['train']['count'], 500)
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
            train = [sys.executable, str(Path(__file__).with_name('train_grpo.py')),
                     '--model', folder, '--data', folder, '--max-steps', '5']
            self.assertEqual(subprocess.run(train + ['--dry-run'], capture_output=True).returncode, 0)
            self.assertNotEqual(subprocess.run(train, capture_output=True).returncode, 0)
            path = Path(folder) / 'eval.jsonl'
            original = path.read_text(encoding='utf-8')
            rows = [json.loads(line) for line in original.splitlines()]
            rows[0]['ground_truth'] = '-1'
            path.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '算术答案错误'):
                validate(folder, True)
            train_row = json.loads((Path(folder) / 'train.jsonl').read_text(encoding='utf-8').splitlines()[0])
            rows[0] = train_row
            path.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '泄漏'):
                validate(folder, True)

    def test_result_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'result.json'
            write_json(path, {'answer': '46'})
            with self.assertRaises(FileExistsError):
                write_json(path, {'answer': 'wrong'})
            self.assertEqual(json.loads(path.read_text())['answer'], '46')


if __name__ == '__main__':
    unittest.main()
