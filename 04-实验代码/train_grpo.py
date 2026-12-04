#!/usr/bin/env python3
"""最小 GRPO 训练脚本。跑通用，不做工程优化。

前置：
    数据基础检查只使用Python标准库，可在本地uv环境运行。
    真正训练需要按实际远程GPU配置依赖，见项目的TRL环境说明。

用法：
    .venv/bin/python 04-实验代码/train_grpo.py --model ./models/qwen05 --data ./06-实验产物/01-数据/gsm8k_trl \
        --output 06-实验产物/02-训练/exp1 --num-generations 8 --max-steps 200

先验证数据不看训练：
    uv run --locked --group tokenizer --group torch-cpu python ./04-实验代码/train_grpo.py \
        --model Qwen/Qwen2.5-0.5B-Instruct --data ./06-实验产物/01-数据/arithmetic --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import math
from dataclasses import fields

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="模型目录或 HF 名字")
    ap.add_argument("--data", required=True, help="prepare_data.py 的输出目录（含 train.jsonl）")
    ap.add_argument("--output", default="06-实验产物/02-训练/exp1")
    ap.add_argument("--num-generations", type=int, default=8, help="组大小 G")
    ap.add_argument("--learning-rate", type=float, default=1e-6)
    ap.add_argument("--batch-size", type=int, default=8, help="每卡训练批大小；生成批量与组大小的整除要求按所用 TRL 版本核对")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-completion-length", type=int, default=512)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--beta", type=float, default=0.0, help="KL 系数，0 表示不加")
    ap.add_argument("--loss-type", choices=['grpo', 'dapo', 'dr_grpo'], default='grpo')
    ap.add_argument("--scale-rewards", choices=['group', 'batch', 'none'], default='group')
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--epsilon-high", type=float, default=None, help="概率比裁剪上界的增量；设置此项不代表启用整套 DAPO")
    ap.add_argument("--format-weight", type=float, default=0.0, help="格式奖励权重，起步关闭")
    ap.add_argument("--resume-from-checkpoint", default=None)
    ap.add_argument("--strict-format", action="store_true", help="用更严的格式奖励")
    ap.add_argument("--use-lora", action="store_true", help="显存紧时开这个")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--report-to", default="none", help="none / swanlab / wandb")
    ap.add_argument("--dry-run", action="store_true", help="检查基础数据格式及部分脚本参数；不验证模型、TRL或GPU")
    return ap.parse_args()


def load_data(data_dir: str):
    train_path = os.path.join(data_dir, "train.jsonl")
    if not os.path.exists(train_path):
        raise SystemExit(f"找不到 {train_path}，先跑 prepare_data.py")

    rows = []
    with open(train_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    if not rows:
        raise SystemExit("训练数据为空")
    missing = {"prompt", "ground_truth"} - set(rows[0].keys())
    if missing:
        raise SystemExit(f"数据缺字段 {missing}，当前字段：{list(rows[0].keys())}")
    return rows


def check_data(rows, num_generations: int):
    """几个能在开跑之前发现的低级错误。"""
    problems = []

    bad_gt = sum(1 for x in rows if x.get("ground_truth") in (None, ""))
    if bad_gt:
        problems.append(f"{bad_gt} 条样本的 ground_truth 为空")

    sample_prompt = rows[0]["prompt"]
    if not isinstance(sample_prompt, (list, dict)):
        problems.append(f"prompt 不是对话格式（{type(sample_prompt)}），检查转换脚本")

    if any(not isinstance(x.get("prompt"), list) or not x["prompt"]
           or any(not isinstance(m, dict) or "role" not in m or "content" not in m
                  for m in x["prompt"]) for x in rows):
        problems.append("prompt 必须为非空消息列表，每条有 role/content")

    fields = sorted(rows[0].keys())
    print(f"数据检查：{len(rows)} 条，字段 {fields}")
    print(f"  第一条 prompt: {json.dumps(sample_prompt, ensure_ascii=False)[:120]}…")
    print(f"  第一条答案: {rows[0]['ground_truth']}")
    if problems:
        for p in problems:
            print(f"  [问题] {p}")
        raise SystemExit("数据处理有问题，先修再跑")
    print("  检查通过")
    return True


def build_config(args):
    from trl import GRPOConfig

    desired = dict(
        output_dir=args.output,
        learning_rate=args.learning_rate,
        num_generations=args.num_generations,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_completion_length=args.max_completion_length,
        max_steps=args.max_steps,
        logging_steps=5,
        save_steps=max(50, args.max_steps // 4),
        save_total_limit=2,
        beta=args.beta,
        seed=args.seed,
        report_to=args.report_to,
        gradient_checkpointing=True,
        loss_type=args.loss_type,
        scale_rewards=False if args.scale_rewards == 'none' else args.scale_rewards,
        temperature=args.temperature,
        top_p=1.0,
        top_k=0,
        use_vllm=False,
    )
    if args.epsilon_high is not None:
        desired["epsilon_high"] = args.epsilon_high

    # 不支持所需字段就停止，避免实验配置被静默改变
    valid = {f.name for f in fields(GRPOConfig)}
    dropped = sorted(set(desired) - valid)
    if dropped:
        raise SystemExit(f"当前 TRL 不支持所需配置：{dropped}，请使用匹配版本")
    return GRPOConfig(**{k: v for k, v in desired.items() if k in valid})


def main():
    args = parse_args()
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        raise SystemExit('temperature必须为正有限数')
    if args.epsilon_high is not None and (not math.isfinite(args.epsilon_high) or args.epsilon_high <= 0):
        raise SystemExit('epsilon-high必须为正有限数')
    if args.resume_from_checkpoint:
        raise SystemExit('断点续训尚未核验，当前不接受此选项，以免混用实验配置')
    if min(args.num_generations, args.batch_size, args.grad_accum, args.max_steps) < 1 or args.num_generations < 2:
        raise SystemExit("组大小至少为 2，批大小/累积/步数必须为正")
    if (args.max_completion_length < 1 or not math.isfinite(args.learning_rate)
            or args.learning_rate <= 0 or not math.isfinite(args.beta) or args.beta < 0
            or not math.isfinite(args.format_weight) or args.format_weight < 0):
        raise SystemExit("长度和学习率须为正；beta 与格式权重须为非负有限数")

    if args.batch_size % args.num_generations != 0:
        print(
            f"[警告] batch-size={args.batch_size} 不能被组大小 {args.num_generations} 整除，"
            "请核对实际版本的全局生成批量（含进程数和生成步数）整除约束；不单凭每卡批量判错"
        )

    # 先查数据，这样在没有 GPU 的机器上也能用 --dry-run 验证数据
    rows = load_data(args.data)
    check_data(rows, args.num_generations)

    print(f"\n模型：{args.model}")
    print(f"组大小 G={args.num_generations}，批 {args.batch_size}，步数 {args.max_steps}")
    print(f"奖励：对错 1.0 ＋ 格式 {args.format_weight}{'（严格）' if args.strict_format else ''}")

    if args.dry_run:
        print("\n--dry-run：基础数据检查通过；未加载模型、未生成回答、未训练。")
        print("上方参数仅作展示；本检查不验证答案正确性、数据拆分、TRL配置或GPU兼容性。")
        return

    # 在训练依赖正式进入锁文件前，不允许临时pip安装后直接开跑。
    import tomllib
    from pathlib import Path
    project = tomllib.loads((Path(__file__).resolve().parent.parent / 'pyproject.toml').read_text(encoding='utf-8'))
    if 'train' not in project.get('dependency-groups', {}):
        raise SystemExit('当前锁文件仅覆盖推理环境。训练候选代码待2.5后锁定train依赖并验证，不执行训练。')
    if not Path(args.model).is_dir():
        raise SystemExit('训练要求已下载的本地模型目录')
    if Path(args.output).exists() and any(Path(args.output).iterdir()):
        raise SystemExit('输出目录非空，请使用新的实验目录')

    try:
        import torch
        from datasets import Dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import GRPOTrainer
    except ImportError as exc:
        raise SystemExit(
            f"缺依赖：{exc}\n停止训练；按已锁定的训练环境入口安装，不临时pip混装。"
        )

    from answer_rules import accuracy_reward_v2 as accuracy_reward, format_reward_v2 as format_reward
    if args.strict_format:
        raise SystemExit('v2不支持历史三行格式启发式，请关闭strict-format')

    config = build_config(args)

    if not torch.cuda.is_available():
        raise SystemExit("没有检测到 GPU，训练未启动")

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side='left')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        local_files_only=True,
    )

    peft_config = None
    if args.use_lora:
        from peft import LoraConfig

        peft_config = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            task_type="CAUSAL_LM",
        )
        print("已开启 LoRA")

    # 不同版本对这个参数叫法不同：新版本 processing_class，旧版本 tokenizer
    import inspect

    sig = inspect.signature(GRPOTrainer.__init__).parameters
    if 'processing_class' not in sig:
        raise SystemExit('TRL接口不匹配：需要processing_class；不自动猜测旧接口')
    tokenizer_key = 'processing_class'

    reward_funcs = [accuracy_reward]
    if args.format_weight > 0:
        reward_funcs.append(format_reward)
        config.reward_weights = [1.0, args.format_weight / 0.2]
    trainer = GRPOTrainer(
        model=model,
        args=config,
        train_dataset=Dataset.from_list(rows),
        reward_funcs=reward_funcs,
        peft_config=peft_config,
        **{tokenizer_key: tokenizer},
    )
    os.makedirs(args.output, exist_ok=True)
    with open(os.path.join(args.output, "experiment_args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)
    config.to_json_file(os.path.join(args.output, "grpo_config.json"))
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(os.path.join(args.output, "final"))
    tokenizer.save_pretrained(os.path.join(args.output, "final"))
    print(f"\n模型已保存到 {args.output}/final")
    print(f"评测：python 04-实验代码/eval.py --data {args.data} --model {args.output}/final")


if __name__ == "__main__":
    main()
