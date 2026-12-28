"""读取已保存的评估JSONL并展示错题，不加载模型、不使用GPU。"""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--file', required=True)
    parser.add_argument('--unparsed', action='store_true', help='按v2重新检查，只展示无法提取的原回答')
    parser.add_argument('--no-eos', action='store_true', help='展示保存了token终止信息且未检测到EOS的回答')
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.file).read_text(encoding='utf-8').splitlines() if line.strip()]
    if args.no_eos:
        if any('eos_detected' not in row for row in rows):
            raise SystemExit('旧文件未保存逐条EOS信息，不能凭文本猜测；保留旧文件，需新采样诊断。')
        for index, row in enumerate(rows, 1):
            for candidate, (text, ended) in enumerate(zip(row['completions'], row['eos_detected']), 1):
                if not ended:
                    print(json.dumps(dict(question_number=index, candidate=candidate,
                                          question=row['question'], ground_truth=row['ground_truth'],
                                          completion=text), ensure_ascii=False))
        return
    if args.unparsed:
        from answer_rules import score
        count = 0
        for index, row in enumerate(rows, 1):
            for candidate, completion in enumerate(row['completions'], 1):
                result = score(completion, row['ground_truth'], 'v2')
                if result['prediction'] is None:
                    count += 1
                    print(f'\n=== 原文件第{index}题 / 候选{candidate} ===')
                    print('问题:', row['question'])
                    print('标准答案:', row['ground_truth'])
                    print('v2原因:', result['reason'])
                    print('完整回答（JSON字符串，\\n表示回答内换行）:')
                    print(json.dumps(completion, ensure_ascii=False))
        print(f'\n共{count}条无法提取；需要人工判断，不能直接当成数学内容错误。')
        return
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
