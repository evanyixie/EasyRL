#!/usr/bin/env python3
"""奖励函数的单元测试。不需要 GPU，不需要 trl。

跑法：
    uv run --locked --group tokenizer --group torch-cpu python ./04-实验代码/test_rewards.py

使用人工编写的输入及预期结果检查 rewards.py，不调用模型或训练。
打印输入、预期检查结果、实际检查结果。失败项汇总后以非零状态退出。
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


def check(name, got, expected, *, inputs=None):
    ok = got == expected
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if inputs is not None:
        print(f"      输入：{inputs!r}")
    print(f"      预期检查结果：{expected!r}")
    print(f"      实际检查结果：{got!r}")
    if not ok:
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
        check(f"extract({text!r})", extract_final_number(text), expected,
              inputs={"完整回答": text})

    # 多次出现 #### 时取最后一个
    text = "#### 3\n再算一遍\n#### 4"
    check("多个 #### 取最后", extract_final_number(text), "4", inputs={"完整回答": text})

    # 对话格式的输入
    dialog = [
        {"role": "user", "content": "1+1?"},
        {"role": "assistant", "content": "等于 2。\n#### 2"},
    ]
    check("对话格式", extract_final_number(dialog), "2", inputs={"消息列表": dialog})


def test_match():
    cases = [("72", "72", True), ("72", "72.0", True),
             ("1234", "1,234", True), ("72", "73", False), (None, "72", False)]
    for pred, truth, expected in cases:
        check(f"{pred} vs {truth}", answers_match(pred, truth), expected,
              inputs={"提取答案": pred, "标准答案": truth})


# ---------------------------------------------------------------- 奖励函数

def test_accuracy():
    comps = ["#### 72", "答案是 72", "#### 73", "不会"]
    truths = ["72", "72", "72", "72"]
    check("对错奖励", accuracy_reward(comps, truths), [1.0, 1.0, 0.0, 0.0],
          inputs={"完整回答列表": comps, "标准答案列表": truths})


def test_format():
    comps = ["推导若干\n#### 72", "答案是 72"]
    check("格式奖励", format_reward(comps), [0.2, 0.0], inputs={"完整回答列表": comps})


def test_strict_format():
    good = "第一步 48/2=24\n第二步 48+24=72\n所以结果如下\n#### 72"
    only_answer = "#### 72"
    check("严格格式：合格", strict_format_reward([good]), [0.2],
          inputs={"完整回答列表": [good]})
    check("严格格式：只有答案", strict_format_reward([only_answer]), [0.05],
          inputs={"完整回答列表": [only_answer]})


def test_combined():
    comps = ["推导\n#### 72", "#### 73"]
    truths = ["72", "72"]
    combined = make_rewards(0.2)
    check("组合奖励", combined(comps, truths), [1.2, 0.2],
          inputs={"完整回答列表": comps, "标准答案列表": truths, "format_weight": 0.2})

    no_format = make_rewards(0.0)
    check("关掉格式", no_format(comps, truths), [1.0, 0.0],
          inputs={"完整回答列表": comps, "标准答案列表": truths, "format_weight": 0.0})


def test_length():
    comps = ["#### 72"]
    check("长度一致性：每条回答对应一个奖励", len(accuracy_reward(comps, ["72"])), len(comps),
          inputs={"完整回答列表": comps, "标准答案列表": ["72"]})


def test_missing_ground_truth():
    try:
        accuracy_reward(["#### 72"], None)
    except ValueError:
        check("缺 ground_truth：是否抛出 ValueError", True, True,
              inputs={"完整回答列表": ["#### 72"], "ground_truth": None})
    else:
        check("缺 ground_truth：是否抛出 ValueError", False, True,
              inputs={"完整回答列表": ["#### 72"], "ground_truth": None})


if __name__ == "__main__":
    print("本脚本用人工编写的样例检查 rewards.py；不调用模型、不训练、不更新参数。")
    print("预期结果由测试作者预先填写；实际结果由本次运行计算。")
    print("PASS/FAIL 表示实际检查结果是否符合预期，不表示模型答案是否正确。")
    print("列表按相同位置对应；字符串里的 \\n 表示同一条回答内部的换行。")
    print("严格格式是可选规则测试，不表示当前训练已启用该规则。\n")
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
    print("全部通过：已有测试样例的检查结果符合预期；未验证所有可能的回答表达。")
