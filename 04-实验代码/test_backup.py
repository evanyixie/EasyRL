"""备份保护检查：临时仓库、原文保留、遗漏范围、归档校验及拒绝覆盖。"""
from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest
from backup_experiments import backup


class BackupChecks(unittest.TestCase):
    def test_archive(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            def git(*args):
                subprocess.run(['git', '-C', str(root), *args], check=True, capture_output=True)
            git('init')
            (root/'code.py').write_text('print(1)', encoding='utf-8')
            git('add', 'code.py')
            git('-c', 'user.name=BackupTest', '-c', 'user.email=test@example.invalid', 'commit', '-m', 'fixture')
            result = root/'06-实验产物/03-结果/raw.jsonl'
            result.parent.mkdir(parents=True)
            result.write_text('{"回答":"#### 46"}\n', encoding='utf-8')
            secret = root/'untracked-secret'
            secret.write_text('do not include')
            out = root/'backup.tar.gz'
            before = result.read_bytes()
            backup(root, out)
            with tarfile.open(out) as archive:
                self.assertEqual(archive.extractfile('EasyRL/06-实验产物/03-结果/raw.jsonl').read(), before)
                self.assertNotIn('EasyRL/untracked-secret', archive.getnames())
                self.assertIn('backup_manifest.json', archive.getnames())
            self.assertEqual(result.read_bytes(), before)
            with self.assertRaises(FileExistsError):
                backup(root, out)


if __name__ == '__main__':
    unittest.main()
