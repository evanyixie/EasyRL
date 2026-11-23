#!/usr/bin/env python3
"""奖励函数和数据处理的单元测试。不需要 GPU，不需要 trl。

跑法：
    python 04-实验代码/test_rewards.py

任何一条不通过都会直接报错。改奖励函数之后先跑这个，再上卡。
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rewards import (  # noqa: E402
    accuracy_reward,
    answers_match,
    extract_final_number,
    format_reward,
    make_rewards,
    strict_format_reward,
)

failures = []


def check(name, got, expected):
    ok = got == expected
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not ok:
        print(f"      期望 {expected!r}，实际 {got!r}")
        failures.append(name)


# ---------------------------------------------------------------- 答案提取

def test_extract():
    cases = [
        ("先算 48/2=24，再 48+24=72。\n#### 72", "72"),
        ("#### 1,234", "1234"),
        ("答案是 72", "72"),
        ("\\boxed{73}", "73"),
        ("#### 72.0", "72"),
        ("#### $5", "5"),
        ("", None),
        ("没有数字的一段话", None),
        (None, None),
    ]
    for text, expected in cases:
        check(f"extract({text!r})", extract_final_number(text), expected)

    # 多次出现 #### 时取最后一个
    check("多个 #### 取最后", extract_final_number("#### 3\n再算一遍\n#### 4"), "4")

    # 对话格式的输入
    dialog = [
        {"role": "user", "content": "1+1?"},
        {"role": "assistant", "content": "等于 2。\n#### 2"},
    ]
    check("对话格式", extract_final_number(dialog), "2")


def test_match():
    check("72 vs 72", answers_match("72", "72"), True)
    check("72 vs 72.0", answers_match("72", "72.0"), True)
    check("1234 vs 1,234", answers_match("1234", "1,234"), True)
    check("72 vs 73", answers_match("72", "73"), False)
    check("None vs 72", answers_match(None, "72"), False)


# ---------------------------------------------------------------- 奖励函数

def test_accuracy():
    comps = ["#### 72", "答案是 72", "#### 73", "不会"]
    truths = ["72", "72", "72", "72"]
    check("对错奖励", accuracy_reward(comps, truths), [1.0, 1.0, 0.0, 0.0])


def test_format():
    comps = ["推导若干\n#### 72", "答案是 72"]
    check("格式奖励", format_reward(comps), [0.2, 0.0])


def test_strict_format():
    good = "第一步 48/2=24\n第二步 48+24=72\n所以结果如下\n#### 72"
    only_answer = "#### 72"
    check("严格格式：合格", strict_format_reward([good]), [0.2])
    check("严格格式：只有答案", strict_format_reward([only_answer]), [0.05])


def test_combined():
    comps = ["推导\n#### 72", "#### 73"]
    truths = ["72", "72"]
    combined = make_rewards(0.2)
    check("组合奖励", combined(comps, truths), [1.2, 0.2])

    no_format = make_rewards(0.0)
    check("关掉格式", no_format(comps, truths), [1.0, 0.0])


def test_length():
    comps = ["#### 72"]
    check("长度一致性", len(accuracy_reward(comps, ["72"])), len(comps))


def test_missing_ground_truth():
    try:
        accuracy_reward(["#### 72"], None)
    except ValueError:
        check("缺 ground_truth 时报错", True, True)
    else:
        check("缺 ground_truth 时报错", False, True)


if __name__ == "__main__":
    print("== 答案提取 ==")
    test_extract()
    print("\n== 答案比对 ==")
    test_match()
    print("\n== 奖励函数 ==")
    test_accuracy()
    test_format()
    test_strict_format()
    test_combined()
    test_length()
    test_missing_ground_truth()

    print()
    if failures:
        print(f"{len(failures)} 项失败：{failures}")
        raise SystemExit(1)
    print("全部通过")
