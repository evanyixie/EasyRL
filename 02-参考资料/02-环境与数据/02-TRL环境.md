# Python 与 TRL 环境：使用 uv，按需安装
更新：2026-11-27。第 0 章和 1.1–1.6 的标准库练习无需第三方依赖。

## 工具与文件
uv 能管理 Python 版本、虚拟环境、依赖和锁文件；不是只能安装包。`.venv` 仍是虚拟环境，只是交由 uv 管理。

| 文件 | 分工 |
|---|---|
| `pyproject.toml` | 当前 Python 范围与依赖组 |
| `uv.lock` | 自动生成的依赖锁，提交到仓库，不手改 |
| `.python-version` | 本地默认 Python 次版本，当前 3.14 |
| `.venv/` | 本机环境，不提交、不复制到远程 |
| `requirements.txt` | 历史 GPU 候选清单，不是当前安装入口 |

项目按脚本集合管理，不安装项目自身。基础依赖为空，tokenizer 单独成组。锁文件固定解析结果，不能保证硬件兼容；Python 声明范围也不是所有版本已实测的声明。

## 2.1 本地 tokenizer 环境
本组显式包含 Transformers 和 Jinja2：前者提供 tokenizer 接口，后者渲染对话模板。当前 Transformers 5.24.1 的 apply_chat_template 要求 Jinja2>=3.1.6，项目限定 <4 并由 uv.lock 固定实际解析版本。仅编码解码成功，不代表模板渲染的可选依赖已经齐全。依赖更新后重新执行以下同步命令，不根据异常中的通用 pip 提示绕过 uv 声明。

已确认用户 Python 3.14.3、uv 0.13.1。在项目根目录 Git Bash 逐条执行：

```bash
uv sync --locked --group tokenizer
uv run --locked --group tokenizer python -c "import sys, transformers, tokenizers; print('Python:', sys.version.split()[0]); print('transformers:', transformers.__version__); print('tokenizers:', tokenizers.__version__)"
```

`sync` 同步 `.venv`；`--group tokenizer` 选择本节依赖；`--locked` 在配置与锁不一致时停止；`uv run` 使用项目环境，无需手动激活。缺少指定解释器时 uv 可能下载 Python，同步依赖需要联网。某条失败就停止并提交错误。验收为三行版本输出，不等于已掌握 tokenizer。

这一步不安装 PyTorch/CUDA、不下载模型权重。后续 tokenizer 命令也带上该依赖组，避免同步时移除它。新增依赖由导师通过 `uv add --group 组名 包名` 维护声明与锁；不混用手工 pip 安装和项目同步。

## 2.2 CPU PyTorch 与 2.4 起远程 GPU
PyTorch 到 2.2 再按运行位置新增；2.4 模型生成建议远程 GPU，2.6 正式训练使用远程 GPU。2.1 实际模型生成部分待设备就绪回做。远程重新创建环境，不复制 Windows `.venv`；Python 版本结合训练栈核对，不强制沿用本地 3.14。

GPU 依赖组、PyTorch 索引与必要的 Python 限定，待实际系统/GPU/驱动确定后配置和锁定，当前尚未创建或验证 GPU 依赖组。先提交设备输出，导师再给该轮适配命令。

GPU 实验建议独立 Linux CUDA 环境。结合实际卡型、驱动和 torch 构建确认兼容，不用“CUDA 大于某值”保证全部依赖兼容。先检查卡与 Python，再安装：
```bash
nvidia-smi
```
此清单尚无 GPU 验证，首次短跑成功后保存锁文件和镜像信息，再复用；不要在学习中途随意升级。项目自定义数字奖励不依赖 math_verify；只有使用官方数学验证器才安装对应 extra。
先不安装 vLLM、FlashAttention、verl；它们增加兼容面。需要时单独处理。
```bash
# 训练依赖配置后，再由导师提供 uv run 版本的 GRPOConfig 检查命令。
```
记录真实默认值和最终训练配置，尤其 loss_type、scale_rewards、beta、num_iterations。选 dapo 损失不等于启用全部 DAPO 方法。beta=0 时无参考 KL 指标是正常的。dry-run 主要查数据，不查模型/GPU/依赖兼容。
uv 依据：[项目工作流](https://docs.astral.sh/uv/guides/projects/)、[依赖组](https://docs.astral.sh/uv/concepts/projects/dependencies/)、[PyTorch 配置](https://docs.astral.sh/uv/guides/integration/pytorch/)。这是本课程按阶段安装的方案，不宣称为所有项目唯一最佳实践。
参考：[官方安装文档](https://huggingface.co/docs/trl/installation)、[GRPO](https://huggingface.co/docs/trl/grpo_trainer)。按安装版本切换文档。
