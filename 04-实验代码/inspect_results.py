"""读取已保存的评估JSONL并展示错题，不加载模型、不使用GPU。"""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--file', required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.file).read_text(encoding='utf-8').splitlines() if line.strip()]
    wrong = [(i, row) for i, row in enumerate(rows, 1) if row['correct'] is False]
    print(f'已保存结果：{len(rows)}题；程序判错：{len(wrong)}题。以下按原文件顺序展示全部错题。')
    for index, row in wrong:
        print(f'\n=== 原文件第{index}题 ===')
        print('问题:', row['question'])
        print('标准答案:', row['ground_truth'])
        print('程序提取:', row['pred'])
        print('完整候选回答（JSON列表，各元素是一条完整回答）:')
        print(json.dumps(row['completions'], ensure_ascii=False, indent=2))
    print('\n请人工核对计算、提取与评分；这里仅展示程序原判定，不自动修正结果。')


if __name__ == '__main__':
    main()
