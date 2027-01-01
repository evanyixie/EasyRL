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


STAGES = {
    "before": "2.7-前后评估/01-训练前",
    "train": "2.6-正式训练",
    "after": "2.7-前后评估/02-训练后",
    "report": "2.7-前后评估/03-分析",
}


def check_training(training):
    probe = json.loads((training / "parameter_probe.json").read_text())
    gradients = rows(training / "gradient_steps.jsonl")
    if probe["steps"] != 50 or not probe["any_probe_changed"] or len(gradients) != 50:
        raise SystemExit("步数或参数探针异常，请检查训练记录")
    if not all(math.isfinite(g["grad_norm"]) for g in gradients):
        raise SystemExit("梯度范数异常")
    if not all(json.loads((training / "reload_check.json").read_text()).values()):
        raise SystemExit("模型重载检查未通过")


def package(root):
    archive = root / "无卡复习.tar.gz"
    temp = archive.with_suffix(".tmp")
    files = []
    training = root / STAGES["train"] / "模型与日志"
    # 只取训练明细，避免递归收入 final、检查点及失败阶段。
    for folder in (root, root / "00-数据", training, *(root / d for d in STAGES.values())):
        files.extend(path for path in sorted(folder.iterdir())
                     if path.is_file() and path.suffix in {".md", ".json", ".jsonl", ".log"})
    with tarfile.open(temp, "w:gz") as tar:
        for path in files:
            tar.add(path, arcname=path.relative_to(root).as_posix())
    with tarfile.open(temp) as tar:
        if len(tar.getmembers()) != len(files):
            raise ValueError("归档数量异常")
        for member in tar:
            if tar.extractfile(member).read() != (root / member.name).read_bytes():
                raise ValueError(f"归档校验失败 {member.name}")
    temp.replace(archive)
    print("实验完成，复习包已核对", archive.resolve(), "（不含模型及优化器权重）")


def execute(stage, root):
    target = root / STAGES[stage]
    if target.exists():
        print("沿用已完成阶段", target, flush=True)
        return
    before = root / STAGES["before"] / "回答.jsonl"
    training = root / STAGES["train"] / "模型与日志"
    after = root / STAGES["after"] / "回答.jsonl"
    if stage == "after":
        check_training(training)
    if stage == "report":
        target.parent.mkdir(parents=True, exist_ok=True)
        work = root / datetime.now().strftime("report-%Y%m%d-%H%M%S-%f")
        work.mkdir()
        compare(rows(before), rows(after), work)
        work.rename(target)
        return

    os.environ["HF_HUB_OFFLINE"] = "1"
    scripts = Path(__file__).resolve().parent
    data = Path("06-实验产物/01-数据/arithmetic")
    base = Path(os.environ["HF_HOME"]) / "hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots" / os.environ["EASYRL_MODEL_REVISION"]
    snapshot = root / "00-数据"
    audit = validate(data, True)
    if audit["eval"]["count"] != 100:
        raise SystemExit("需要100道验证题")
    manifest = snapshot / "manifest.json"
    revision = os.environ["EASYRL_MODEL_REVISION"]
    if not manifest.exists():
        snapshot.mkdir(exist_ok=True)
        for split in ("train", "eval"):
            shutil.copy2(data / f"{split}.jsonl", snapshot)
        manifest.write_text(json.dumps(dict(revision=revision, audit=audit)), encoding="utf-8")
    if json.loads(manifest.read_text()) != dict(revision=revision, audit=audit):
        raise SystemExit("数据或基础模型版本已变化，请使用新轮次")
    for split in ("train", "eval"):
        if (data / f"{split}.jsonl").read_bytes() != (snapshot / f"{split}.jsonl").read_bytes():
            raise SystemExit("数据与本轮快照不一致")
    if stage != "after":
        if not base.is_dir():
            raise SystemExit("模型缓存缺失，请先运行 remote.sh download 后重试")
        check_model_files(base)
        if shutil.disk_usage(".").free < 12 * 1024**3:
            raise SystemExit("项目盘剩余不足12 GiB，先检查空间")
    target.parent.mkdir(parents=True, exist_ok=True)
    work = root / datetime.now().strftime(f"{stage}-%Y%m%d-%H%M%S-%f")
    work.mkdir()
    print("开始", stage, "中途失败的记录保留在", work, flush=True)
    training = work / "模型与日志"
    train = [scripts / "train_grpo.py", "--model", base, "--data", data, "--output", training,
             "--num-generations", 4, "--batch-size", 4, "--grad-accum", 1,
             "--max-steps", 50, "--max-completion-length", 128, "--learning-rate", "1e-6",
             "--beta", 0, "--format-weight", 0, "--loss-type", "grpo", "--scale-rewards", "group"]
    evaluate = [scripts / "eval.py", "--data", data, "--split", "eval", "--limit", 100,
                "--samples", 1, "--batch-size", 1, "--max-new-tokens", 128, "--reward-rule", "v2"]
    if stage == "before":
        run(work, "预检", *train, "--config-check")
        run(work, "训练前", *evaluate, "--model", base, "--out", work / "回答.jsonl")
    elif stage == "train":
        run(work, "训练", *train)
        check_training(training)
    else:
        run(work, "训练后", *evaluate, "--model", root / STAGES["train"] / "模型与日志/final",
            "--out", work / "回答.jsonl")
    if stage != "train" and len(rows(work / "回答.jsonl")) != 100:
        raise SystemExit("验证记录不足100条")
    work.rename(target)
    print("阶段完成", target, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", *STAGES], default="all")
    parser.add_argument("--run", default=datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    parser.add_argument("--confirm-gpu-run", action="store_true")
    args = parser.parse_args()
    if not args.run or not args.run.replace("-", "").replace("_", "").isalnum():
        parser.error("轮次名仅使用字母、数字、短横线及下划线")
    if args.stage != "report" and not args.confirm_gpu_run:
        parser.error("GPU阶段需要 --confirm-gpu-run")
    root = Path("06-实验产物/第2章") / args.run
    if args.stage not in ("all", "before") and not root.is_dir():
        parser.error("先指定已完成训练前评估的 --run")
    root.mkdir(parents=True, exist_ok=True)
    print("本轮目录", root.resolve(), flush=True)
    with (root / ".lock").open("a") as lock:
        if sys.platform == "linux":
            import fcntl
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit("本轮正在执行，禁止并发写入同一目录")
        for stage, folder in STAGES.items():
            if args.stage in ("all", stage):
                execute(stage, root)
            if not (root / folder).is_dir():
                raise SystemExit(f"请先完成 --stage {stage}")
            if stage == args.stage:
                break
        if args.stage in ("all", "report"):
            package(root)


if __name__ == "__main__":
    main()
