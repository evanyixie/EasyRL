#!/usr/bin/env python3
"""奖励函数。纯 Python，不依赖 trl，可以单独测试。

TRL 的接口约定：
  - 函数接收 completions（可为字符串列表或对话消息列表）和数据集里的额外列
  - 额外列按名字匹配，所以签名里写 ground_truth 就能拿到
  - 返回一个和 completions 等长的浮点数列表

用法：
    from rewards import accuracy_reward, make_rewards
    trainer = GRPOTrainer(..., reward_funcs=[accuracy_reward, format_reward])
"""

from __future__ import annotations

import re
import math

# 模型自己写的答案标记
HASH_RE = re.compile(r"####\s*([-+]?\$?[\d,]*\.?\d+)")
BOXED_RE = re.compile(r"\\boxed\{\s*([-+]?\$?[\d,]*\.?\d+)\s*\}")
ANY_NUM_RE = re.compile(r"[-+]?\$?\d[\d,]*\.?\d*")


def _to_float(text: str | None) -> float | None:
    if text is None:
        return None
    s = text.strip().replace(",", "").replace("$", "").replace(" ", "")
    if not s:
        return None
    try:
        value = float(s)
        return value if math.isfinite(value) else None
    except ValueError:
        return None


def _completion_to_text(completion) -> str:
    """TRL 有时传字符串，有时传对话列表（最后一条是 assistant）。"""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, (list, tuple)):
        for msg in reversed(completion):
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                return msg.get("content", "") or ""
            if isinstance(msg, dict) and "content" in msg:
                return msg.get("content", "") or ""
        return ""
    return str(completion)


def extract_final_number(text: str) -> str | None:
    """从模型输出里取最终答案，按优先级三种写法都认。"""
    text = _completion_to_text(text)
    if not text:
        return None

    for pattern in (HASH_RE, BOXED_RE):
        matches = pattern.findall(text)
        if matches:
            value = _to_float(matches[-1])
            return None if value is None else _fmt(value)

    # 兜底：取最后一个数字
    numbers = ANY_NUM_RE.findall(text)
    if numbers:
        value = _to_float(numbers[-1])
        return None if value is None else _fmt(value)
    return None


def _fmt(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value)


def answers_match(pred: str | None, truth: str | None, tol: float = 1e-4) -> bool:
    p, t = _to_float(pred), _to_float(truth)
    if p is None or t is None:
        return False
    return abs(p - t) <= tol


# ---------------------------------------------------------------- 奖励函数

def accuracy_reward(completions, ground_truth=None, **kwargs):
    """对错奖励：答对 1.0，答错 0.0。"""
    if ground_truth is None:
        raise ValueError("数据集里没有 ground_truth 列，检查转换脚本的输出")
    if len(completions) != len(ground_truth):
        raise ValueError("completions 与 ground_truth 长度不一致")
    rewards = []
    for comp, truth in zip(completions, ground_truth):
        pred = extract_final_number(comp)
        rewards.append(1.0 if answers_match(pred, truth) else 0.0)
    return rewards


def format_reward(completions, **kwargs):
    """格式奖励：答案写在 #### 后面给 0.2 分。

    只在格式存在差异时提供格式学习信号，不代表解题能力提高。
    """
    out = []
    for comp in completions:
        text = _completion_to_text(comp)
        out.append(0.2 if HASH_RE.search(text) else 0.0)
    return out


def strict_format_reward(completions, **kwargs):
    """格式启发式：至少三行，且答案在最后一行；不验证推理正确性。

    只检查额外的文本格式约定；简短的正确答案不应直接称为奖励作弊。
    """
    out = []
    for comp in completions:
        text = _completion_to_text(comp).strip()
        if not HASH_RE.search(text):
            out.append(0.0)
            continue
        lines = [ln for ln in text.splitlines() if ln.strip()]
        has_reasoning = len(lines) >= 3
        ends_with_answer = bool(HASH_RE.search(lines[-1])) if lines else False
        out.append(0.2 if (has_reasoning and ends_with_answer) else 0.05)
    return out


def make_rewards(format_weight: float = 0.2, strict: bool = False):
    """按权重组合好，直接传给 GRPOTrainer。

    format_weight=0 就只用对错奖励。
    """
    base = strict_format_reward if strict else format_reward

    def combined(completions, ground_truth=None, **kwargs):
        acc = accuracy_reward(completions, ground_truth, **kwargs)
        if format_weight <= 0:
            return acc
        fmt = base(completions, **kwargs)
        return [a + format_weight / 0.2 * f for a, f in zip(acc, fmt)]

    combined.__name__ = "combined_reward"
    return combined


if __name__ == "__main__":
    demo = [
        "先算 48/2=24，再算 48+24=72。\n#### 72",
        "答案是 72",
        "#### 1,234",
        "完全没给答案的一段话",
    ]
    print("提取结果：", [extract_final_number(d) for d in demo])
    print("对错奖励：", accuracy_reward(demo, ["72", "72", "1234", "5"]))
    print("格式奖励：", format_reward(demo))
    print("组合奖励：", make_rewards()(demo, ["72", "72", "1234", "5"]))
