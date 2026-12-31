"""第2章单卡实验。复用现有评分、训练和评估入口，独立进程释放显存。"""
import argparse
from collections import Counter
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

from training_checks import check_model_files
from validate_data import validate


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def compare(before, after, output):
    if len(before) != 100 or len(after) != 100:
        raise ValueError("前后必须各有100条验证记录")
    counts = Counter()
    cases = []
    for i, (old, new) in enumerate(zip(before, after), 1):
        if any(old[k] != new[k] for k in ("prompt", "ground_truth", "reward_rule")):
            raise ValueError(f"第{i}题评估条件不一致")
        category = ("对" if old["correct"] else "错") + "→" + ("对" if new["correct"] else "错")
        counts[category] += 1
        lines = [f"## 第{i}题 {category}", old["question"], f"标准答案 {old['ground_truth']}"]
        for name, row in (("训练前", old), ("训练后", new)):
            score = row["extraction_details"][0]
            lines.extend([f"{name} 提取 {row['pred']}，格式 {score['format_ok']}，EOS {row['eos_detected'][0]}",
                          "~~~~", row["completions"][0], "~~~~"])
        cases.append((old["correct"] == new["correct"], "\n\n".join(lines)))
    summary = ["# 第2章验证集对照", "同题贪心解码，格式与正确性分别统计。"]
    for name, group in (("训练前", before), ("训练后", after)):
        correct = sum(r["correct"] for r in group)
        formatted = sum(r["extraction_details"][0]["format_ok"] for r in group)
        missing = sum(not r["eos_detected"][0] for r in group)
        length = sum(len(r["completions"][0]) for r in group) / len(group)
        summary.append(f"{name} 正确 {correct}/100，格式合格 {formatted}/100，未检测到EOS {missing}/100，平均 {length:.2f} 字符")
    summary.extend(f"{key} {counts[key]} 题" for key in ("对→错", "错→对", "错→错", "对→对"))
    summary.append("先读变化题，再读持续答错和答对的样本，至少人工核对10题。")
    (output / "01-指标.md").write_text("\n\n".join(summary), encoding="utf-8")
    cases.sort(key=lambda case: case[0])
    (output / "02-逐题对照.md").write_text("\n\n".join(case for _, case in cases), encoding="utf-8")
    print("\n".join(summary), flush=True)


def run(root, name, *args):
    cmd = [sys.executable, "-u", *map(str, args)]
    print(name, *cmd, flush=True)
    with (root / f"{name}.log").open("x", encoding="utf-8") as log:
        log.write(json.dumps(cmd, ensure_ascii=False) + "\n")
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            if proc.wait():
                raise SystemExit(f"{name} 失败，查看 {log.name}，已保留之前的结果")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm-gpu-run", action="store_true", required=True)
    parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    scripts = Path(__file__).resolve().parent
    data = Path("06-实验产物/01-数据/arithmetic")
    base = Path(os.environ["HF_HOME"]) / "hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots" / os.environ["EASYRL_MODEL_REVISION"]
    if not base.is_dir():
        raise SystemExit("模型缓存缺失，请先运行 remote.sh download 后重试")
    check_model_files(base)
    if validate(data, True)["eval"]["count"] != 100:
        raise SystemExit("需要100道验证题")
    if shutil.disk_usage(".").free < 12 * 1024**3:
        raise SystemExit("项目盘剩余不足12 GiB，先检查空间")
    root = Path("06-实验产物/02-训练") / datetime.now().strftime("chapter2-%Y%m%d-%H%M%S-%f")
    root.mkdir(parents=True, exist_ok=False)
    print("本轮目录", root.resolve(), flush=True)
    training = root / "02-训练"
    train = [scripts / "train_grpo.py", "--model", base, "--data", data, "--output", training,
             "--num-generations", 4, "--batch-size", 4, "--grad-accum", 1,
             "--max-steps", 50, "--max-completion-length", 128, "--learning-rate", "1e-6",
             "--beta", 0, "--format-weight", 0, "--loss-type", "grpo", "--scale-rewards", "group"]
    evaluate = [scripts / "eval.py", "--data", data, "--split", "eval", "--limit", 100,
                "--samples", 1, "--batch-size", 1, "--max-new-tokens", 128, "--reward-rule", "v2"]
    before = root / "01-训练前.jsonl"
    after = root / "03-训练后.jsonl"
    run(root, "00-预检", *train, "--config-check")
    snapshot = root / "00-数据"
    snapshot.mkdir()
    for split in ("train", "eval"):
        shutil.copy2(data / f"{split}.jsonl", snapshot)
    run(root, "01-训练前", *evaluate, "--model", base, "--out", before)
    run(root, "02-训练", *train)
    probe = json.loads((training / "parameter_probe.json").read_text())
    gradients = rows(training / "gradient_steps.jsonl")
    if probe["steps"] != 50 or not probe["any_probe_changed"] or len(gradients) != 50:
        raise SystemExit("步数或参数探针异常，请检查训练记录")
    if not all(math.isfinite(g["grad_norm"]) for g in gradients):
        raise SystemExit("梯度范数异常")
    run(root, "03-训练后", *evaluate, "--model", training / "final", "--out", after)
    if (data / "eval.jsonl").read_bytes() != (snapshot / "eval.jsonl").read_bytes():
        raise SystemExit("验证集已变化，停止比较")
    compare(rows(before), rows(after), root)
    archive = root / "无卡复习.tar.gz"
    with tarfile.open(archive, "x:gz") as tar:
        for folder in (root, snapshot, training):
            for path in sorted(folder.iterdir()):
                if path.is_file() and path.suffix in {".md", ".json", ".jsonl", ".log"}:
                    tar.add(path, arcname=str(path.relative_to(root)))
    with tarfile.open(archive) as tar:
        for member in tar:
            if tar.extractfile(member).read() != (root / member.name).read_bytes():
                raise ValueError(f"归档校验失败 {member.name}")
    print("实验完成，复习包已核对", archive.resolve(), "（不含模型及优化器权重）")


if __name__ == "__main__":
    main()
