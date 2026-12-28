"""训练版本检查及真实运行证据；导入本模块不加载训练依赖。"""
import importlib.metadata
import json
import math
import platform
from pathlib import Path


EXPECTED = {'trl': '1.20.0', 'torch': '2.12.1+cu130',
            'transformers': '5.24.1', 'accelerate': '1.16.0', 'datasets': '5.2.0'}


def check_environment():
    if platform.system() != 'Linux' or platform.python_version_tuple()[:2] != ('3', '12'):
        raise SystemExit('训练入口要求Linux/Python3.12，不修改当前环境')
    for name, wanted in EXPECTED.items():
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            raise SystemExit(f'缺少{name}：先按已推送入口安装train组，不临时pip补包') from None
        print(f'{name}: {actual}')
        if actual != wanted:
            raise SystemExit(f'{name}版本不符：期望{wanted}；先核对环境，不临时安装')


def check_model_files(root):
    root = Path(root)
    required = ('config.json', 'tokenizer_config.json', 'tokenizer.json')
    if not all((root / f).is_file() for f in required) or not list(root.glob('*.safetensors')):
        raise SystemExit('模型文件不完整，先通过统一下载入口恢复；不隐式联网')


def evidence_reward(output):
    from answer_rules import score
    def reward(prompts, completions, ground_truth=None, **kwargs):
        if (ground_truth is None or len(completions) != len(ground_truth)
                or len(prompts) != len(completions)):
            raise ValueError('奖励需要逐条对应的ground_truth')
        scores = [score(c, truth, 'v2') for c, truth in zip(completions, ground_truth)]
        with (Path(output) / 'rollouts.jsonl').open('a', encoding='utf-8') as file:
            for p, c, truth, s in zip(prompts, completions, ground_truth, scores):
                file.write(json.dumps(dict(prompt=p, completion=c, ground_truth=truth,
                                           score=s), ensure_ascii=False) + '\n')
        return [float(s['correct']) for s in scores]
    return reward


def evidence_callback(model, output):
    import torch
    from transformers import TrainerCallback
    parameters = dict(model.named_parameters())
    # 固定几个参数片段，降低复制开销；不是完整参数相等性证明。
    names = list(parameters)[:3]
    before = {n: parameters[n].detach().flatten()[:4096].cpu().clone() for n in names}
    class Evidence(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            norm2 = sum(p.grad.detach().float().square().sum() for p in model.parameters()
                        if p.grad is not None)
            norm = math.sqrt(float(norm2))
            if not math.isfinite(norm):
                raise RuntimeError('梯度非有限值，停止短跑')
            with (Path(output) / 'gradient_steps.jsonl').open('a') as f:
                f.write(json.dumps(dict(step=state.global_step + 1, grad_norm=norm)) + '\n')

        def on_train_end(self, args, state, control, **kwargs):
            changed = {n: not torch.equal(v, parameters[n].detach().flatten()[:4096].cpu())
                       for n, v in before.items()}
            (Path(output) / 'parameter_probe.json').write_text(
                json.dumps(dict(steps=state.global_step, changed=changed,
                                cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                any_probe_changed=any(changed.values())), indent=2), encoding='utf-8')
    return Evidence()
