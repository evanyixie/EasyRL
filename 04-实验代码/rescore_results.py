"""离线重评分：保留原始回答，比较两版规则，不运行模型、不覆盖旧文件。"""
import argparse
import json
from pathlib import Path
from answer_rules import score
from eval import majority
from rewards import answers_match
from experiment_io import metadata, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--file', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    output = Path(args.out)
    if output.exists() or Path(args.out + '.meta.json').exists():
        parser.error('目标结果或元数据文件已存在，请使用新路径')
    rows = [json.loads(line) for line in Path(args.file).read_text(encoding='utf-8').splitlines() if line.strip()]
    if not rows:
        parser.error('源文件为空')
    totals = {rule: dict(samples=0, correct=0, formatted=0, vote_correct=0, same=0, unparsed=0) for rule in ('v1', 'v2')}
    changed = []
    for index, row in enumerate(rows, 1):
        evaluated = {}
        for rule in totals:
            scores = [score(c, row['ground_truth'], rule) for c in row['completions']]
            preds = [s['prediction'] for s in scores]
            pred = majority(preds)
            correct = answers_match(pred, row['ground_truth'])
            total = totals[rule]
            total['samples'] += len(scores)
            total['correct'] += sum(s['correct'] for s in scores)
            total['formatted'] += sum(s['format_ok'] for s in scores)
            total['vote_correct'] += correct
            total['same'] += len({s['correct'] for s in scores}) == 1
            total['unparsed'] += sum(s['prediction'] is None for s in scores)
            evaluated[rule] = dict(scores=scores, pred=pred, correct=correct)
        if evaluated['v1']['scores'] != evaluated['v2']['scores']:
            # reason不同本身不算内容变化。
            if any((a['prediction'], a['format_ok']) != (b['prediction'], b['format_ok'])
                   for a, b in zip(evaluated['v1']['scores'], evaluated['v2']['scores'])):
                changed.append(index)
        row['rescore'] = evaluated
        if index in changed:
            print(f"第{index}题：{row['question']}")
            for rule in evaluated:
                print(rule, evaluated[rule])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + '\n')
    for rule, total in totals.items():
        print(f"{rule}: 单条正确{total['correct']}/{total['samples']}；投票正确{total['vote_correct']}/{len(rows)}；"
              f"格式合格{total['formatted']}/{total['samples']}；同分组{total['same']}/{len(rows)}；未能提取{total['unparsed']}")
    write_json(args.out + '.meta.json', metadata(args, source_sha256=sha256(args.file),
        totals=totals, changed_rows=changed, rules=['v1', 'v2']))
    print('新文件:', output, '；旧文件未修改。评分变化不是模型改善。')


if __name__ == '__main__':
    main()
