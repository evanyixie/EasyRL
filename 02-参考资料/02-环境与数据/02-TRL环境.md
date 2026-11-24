# TRL 环境：用到再安装
更新：2026-11-24。第 0 章和 1.1–1.6 的标准库练习不需此环境；2.2 的自动求导练习先安装适用的 PyTorch。
GPU 实验建议独立 Linux CUDA 环境。结合实际卡型、驱动和 torch 构建确认兼容，不用“CUDA 大于某值”保证全部依赖兼容。先检查卡与 Python，再安装：
```bash
pip install -r requirements.txt
python -c "import torch, trl, transformers; print(torch.__version__, trl.__version__, transformers.__version__); print(torch.cuda.is_available())"
pip freeze > environment-lock.txt
```
此清单尚无 GPU 验证，首次短跑成功后保存锁文件和镜像信息，再复用；不要在学习中途随意升级。项目自定义数字奖励不依赖 math_verify；只有使用官方数学验证器才安装对应 extra。
先不安装 vLLM、FlashAttention、verl；它们增加兼容面。需要时单独处理。
```bash
python -c "from trl import GRPOConfig; c=GRPOConfig(output_dir='06-实验产物/02-训练/config-check'); print(c)"
```
记录真实默认值和最终训练配置，尤其 loss_type、scale_rewards、beta、num_iterations。选 dapo 损失不等于启用全部 DAPO 方法。beta=0 时无参考 KL 指标是正常的。dry-run 主要查数据，不查模型/GPU/依赖兼容。
参考：[官方安装文档](https://huggingface.co/docs/trl/installation)、[GRPO](https://huggingface.co/docs/trl/grpo_trainer)。按安装版本切换文档。
