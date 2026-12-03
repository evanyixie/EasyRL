"""CPU数据审计：检查全部划分结构、重复/泄漏；加法模式还核对每条答案。"""
import argparse
import hashlib
import json
import re
from pathlib import Path


def validate(root, arithmetic=False):
    seen = {}
    report = {}
    for split in ('train', 'eval', 'test'):
        path = Path(root) / f'{split}.jsonl'
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        if not rows:
            raise ValueError(f'{split}为空')
        for number, row in enumerate(rows, 1):
            location = f'{split}:{number}'
            prompt = row.get('prompt')
            if (not isinstance(prompt, list) or not prompt or
                any(not isinstance(m, dict) or m.get('role') not in ('system', 'user', 'assistant')
                    or not isinstance(m.get('content'), str) or not m['content'].strip() for m in prompt)
                or prompt[-1]['role'] != 'user'):
                raise ValueError(f'{location}: prompt必须为消息列表且最后一条为user')
            if not isinstance(row.get('ground_truth'), str) or not row['ground_truth'].strip():
                raise ValueError(f'{location}: ground_truth必须为非空字符串')
            key = json.dumps(prompt, sort_keys=True, ensure_ascii=False)
            if arithmetic:
                match = re.fullmatch(r'计算 (\d+) \+ (\d+)。最后把答案写在 #### 后面。', prompt[-1]['content'])
                if not match:
                    raise ValueError(f'{location}: 不符合当前加法模板')
                a, b = map(int, match.groups())
                key = str(tuple(sorted((a, b))))
                if row['ground_truth'] != str(a + b):
                    raise ValueError(f'{location}: 算术答案错误')
            if key in seen:
                raise ValueError(f'{location}: 与{seen[key]}重复或跨划分泄漏')
            seen[key] = location
        report[split] = {'count': len(rows), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--arithmetic', action='store_true')
    args = parser.parse_args()
    print(json.dumps(validate(args.data, args.arithmetic), ensure_ascii=False, indent=2))
    print('检查通过。通用模式不验证语义去重及答案数学正确性；加法模式核对当前模板全部答案。')


if __name__ == '__main__':
    main()
