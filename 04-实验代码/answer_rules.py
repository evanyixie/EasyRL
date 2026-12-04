"""版本化的小数值任务答案规则；不执行模型文本中的代码或表达式。

v1保持历史行为。v2读取明确答案或完整简单等式的右值，歧义返回None。
表达式仅支持两个数的四则等式；取其声称结果，不替模型计算答案。
"""
import re
from rewards import _completion_to_text, _to_float, _fmt, extract_final_number, format_reward, answers_match

NUMBER = r'[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?'
SCALAR = re.compile(rf'\$?({NUMBER})')
EQUATION = re.compile(rf'\$?{NUMBER}\s*[+\-*/×÷]\s*\$?{NUMBER}\s*=\s*\$?({NUMBER})')
MARKER = re.compile(r'^(#{4,})[ \t]*(.*)$')


def parse_payload(payload):
    for pattern, reason in ((SCALAR, 'scalar'), (EQUATION, 'equation_rhs')):
        match = pattern.fullmatch(payload.strip())
        if match:
            value = _to_float(match.group(1))
            if value is not None:
                return {'prediction': _fmt(value), 'reason': reason}
    return {'prediction': None, 'reason': 'ambiguous_or_unsupported'}


def extract_v2(completion):
    lines = [line.strip() for line in _completion_to_text(completion).splitlines() if line.strip()]
    if not lines:
        return {'prediction': None, 'reason': 'empty'}
    marked = [MARKER.fullmatch(line) for line in lines]
    marked = [match for match in marked if match]
    if marked:
        # 保持明确标记优先，最后一个标记决定答案；非法时不猜其他数字。
        return parse_payload(marked[-1].group(2))
    last = lines[-1]
    boxed = re.fullmatch(r'\\boxed\{(.*)\}', last)
    if boxed:
        last = boxed.group(1)
    else:
        last = re.sub(r'^(?:答案是|答案[:：]|结果[:：])\s*', '', last)
    return parse_payload(last)


def score(completion, truth, rule='v2'):
    if rule == 'v1':
        result = {'prediction': extract_final_number(completion), 'reason': 'legacy_v1'}
        formatted = format_reward([completion])[0] > 0
    elif rule == 'v2':
        result = extract_v2(completion)
        lines = [line.strip() for line in _completion_to_text(completion).splitlines() if line.strip()]
        # 严格四井号，最终非空行只含最终数字；不奖励等式或六井号格式。
        formatted = bool(lines and re.fullmatch(rf'####[ \t]+\$?{NUMBER}', lines[-1]))
    else:
        raise ValueError(f'未知规则版本：{rule}')
    return dict(result, correct=answers_match(result['prediction'], truth), format_ok=formatted)


def accuracy_reward_v2(completions, ground_truth=None, **kwargs):
    if ground_truth is None or len(completions) != len(ground_truth):
        raise ValueError('需要与completions等长的ground_truth')
    return [float(score(c, t)['correct']) for c, t in zip(completions, ground_truth)]


def format_reward_v2(completions, **kwargs):
    return [0.2 if score(c, None)['format_ok'] else 0.0 for c in completions]
