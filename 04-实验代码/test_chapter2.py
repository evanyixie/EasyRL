"""只用合成记录验收对照与归档，不加载模型。"""
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import chapter2


class ChapterTest(unittest.TestCase):
    def test_collect(self):
        def simulate(root, name, *args):
            if "--config-check" in args:
                return
            if "--out" in args:
                row = dict(question="a", prompt=["a"], ground_truth=1,
                           correct=name == "训练前", pred=1, completions=["1"],
                           eos_detected=[True], reward_rule="v2", extraction_details=[dict(format_ok=True)])
                Path(args[-1]).write_text((json.dumps(row) + "\n") * 100)
                return
            folder = Path(args[args.index("--output") + 1])
            folder.mkdir()
            (folder / "parameter_probe.json").write_text('{"steps":50,"any_probe_changed":true}')
            (folder / "gradient_steps.jsonl").write_text('{"grad_norm":1}\n' * 50)
            (folder / "final").mkdir()
            (folder / "final/config.json").write_text("{}")
            (folder / "rollouts.jsonl").write_bytes(b'{}\n')
            (folder / "final/model.safetensors").touch()
            (folder / "reload_check.json").write_text('{"tokenizer":true}')

        with tempfile.TemporaryDirectory() as temp:
            original = Path.cwd()
            try:
                os.chdir(temp)
                Path("hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/test").mkdir(parents=True)
                data = Path("06-实验产物/01-数据/arithmetic")
                data.mkdir(parents=True)
                for split in ("train", "eval"):
                    (data / f"{split}.jsonl").write_text("abc")
                with (
                    patch.dict(os.environ, HF_HOME=temp, EASYRL_MODEL_REVISION="test"),
                    patch.object(sys, "argv", ["chapter2", "--confirm-gpu-run", "--run", "demo"]),
                    patch.object(chapter2, "run", side_effect=simulate) as runner,
                    patch.object(chapter2, "check_model_files"),
                    patch.object(chapter2, "validate", return_value={"eval": {"count": 100}}),
                    patch.object(chapter2.shutil, "disk_usage") as usage,
                ):
                    usage.return_value.free = 2**38
                    with self.assertRaises(SystemExit):
                        sys.argv.extend(["--stage", "after"])
                        chapter2.main()
                    sys.argv[-1] = "before"
                    chapter2.main()
                    sys.argv[-1] = "train"
                    chapter2.main()
                    sys.argv[-1] = "all"
                    chapter2.main()
                    self.assertEqual(runner.call_count, 4)
                    sys.argv[:] = ["chapter2", "--run", "demo", "--stage", "report"]
                    chapter2.main()
                    self.assertEqual(runner.call_count, 4)
                with tarfile.open(next(Path(".").rglob("*.tar.gz"))) as archive:
                    report = chapter2.STAGES["report"] + "/01-指标.md"
                    self.assertIn("对→错 100 题", archive.extractfile(report).read().decode())
                    self.assertFalse(any("safetensors" in n for n in archive.getnames()))
                    prefix = chapter2.STAGES["train"] + "/模型与日志/"
                    self.assertEqual(archive.extractfile(prefix + "rollouts.jsonl").read(), b"{}\n")
                    self.assertIn(prefix + "gradient_steps.jsonl", archive.getnames())
                    self.assertNotIn(prefix + "final/config.json", archive.getnames())
            finally:
                os.chdir(original)
