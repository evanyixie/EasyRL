# TRL 环境：装什么，怎么装，默认值是什么

> 用途：阶段 1 到 3 的环境页。装不上、报 import 错、想确认某个默认值，看这里。
> 版本基准：TRL 1.18.x（2026-11-20 查，最新 1.18.2）。

---

## 一、要求

| 项 | 要求 | 说明 |
|---|---|---|
| Python | 3.11 或 3.12 | TRL 1.18 在 PyPI 上要求 ≥3.11。选 3.10 的镜像会装不上 |
| CUDA | 12.1 以上 | 跟镜像走就行，不用自己装 |
| GPU | 单卡 24G | 0.5B 模型跑 GRPO 够用 |
| 磁盘 | 30G 以上 | 模型权重加数据加缓存 |

AutoDL 上选 PyTorch 现成镜像（Python 3.11 或 3.12、CUDA 12.x），别从零配环境。

---

## 二、安装

```bash
export HF_ENDPOINT=https://hf-mirror.com      # 国内必设

pip install "trl[math_verify]" "transformers" "datasets" "accelerate" "peft"
```

三个要点：

**`[math_verify]` 这个 extra 不能漏。** 内置的 `accuracy_reward` 依赖 math-verify 包，漏了会在 import 时报缺包。

**不要把版本钉死在 1.8.0。** 那是 2026 年 7 月的版本，和现在差了十个小版本。要么装最新的，要么明确写下你装的版本号，方便以后查默认值。

**如果要 vLLM 加速生成**，再加一个 extra：

```bash
pip install "trl[vllm]"
```

单卡入门可以不装。装了会让生成快不少，但多一层版本兼容的麻烦。先用默认的生成方式跑通，再考虑加速。

验证：

```bash
python -c "import trl; print(trl.__version__)"
python -c "from trl.rewards import accuracy_reward; print('ok')"
```

两行都能过，环境就对了。

---

## 三、必须知道的默认值

这些默认值直接决定你跑出来的是什么，不问清楚容易得出错误结论。

| 参数 | 默认值 | 意味着什么 |
|---|---|---|
| `loss_type` | `dapo` | 你跑的已经是 DAPO 补丁版，不是原版 GRPO |
| `beta` | 0.0 | 默认不加 KL 惩罚 |
| `num_generations` | 8 | 组大小 8 |
| `epsilon` | 0.2 | 裁剪范围 1±0.2 |
| `epsilon_high` | 未设 | DAPO 的 clip-higher 要手动开，常用 0.28 |
| `mask_truncated_completions` | False | 被截断的回答默认还留在损失里，要手动开 |
| `scale_rewards` | `group` | 优势除以组内标准差。改成 `none` 就是 Dr. GRPO 的做法 |

改默认值有两种方式：命令行加 `--loss_type grpo` 这类参数，或者在 Python 里传给 `GRPOConfig`。

**换版本后要重新确认这张表。** 默认值在小版本之间会变，特别是 `beta` 和 `epsilon_high`。

---

## 四、手动安装最容易翻车的四处

**1. torch 要指定 CUDA 版本的源**，否则可能装成 CPU 版：

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
```

**2. vLLM 会强行降级 torch。** 顺序是先装指定版本的 torch，再装 vLLM。

**3. FlashAttention 能跳就跳。** 源码编译半小时以上，还要求版本完全对齐，是新手最大的卡点。多数框架把它列为可选。真要装就下预编译包。

**4. 装完清缓存。** 失败的残留包会一直占系统盘：

```bash
pip cache purge && conda clean -all -y
```

---

## 五、TRL 的结构：哪些能碰，哪些别碰

TRL v1.0 起分成两层：

- **稳定层**（会遵循语义化版本，接口不乱变）：SFT、DPO、Reward、RLOO、GRPO，KTO 在 1.8.0 也进了稳定层。入门只用 GRPO。
- **实验层**（`trl.experimental`，接口随时可能改）：PPO、ORPO、OnlineDPO、NashMD 等。

一个具体提示：PPOTrainer 已经不在稳定层，找它要进 experimental。所以「PPO 概念必学、实现可跳」不只是建议，实际去写也会碰到接口不稳的问题。

`trl.experimental` 里的东西不要在正式实验里用。文档明确说了，那里可能在任何版本被改或被删。

---

## 六、CLI 还是 Python 脚本

两种都有，用途不同。

**CLI 适合第一次跑通。** 命令行一行起，不用写代码，能快速确认链路通不通。

```bash
trl grpo \
  --model_name_or_path Qwen/Qwen2.5-0.5B-Instruct \
  --dataset_name trl-lib/DeepMath-103K \
  --reward_funcs accuracy_reward \
  --num_generations 8
```

注意 `--reward_funcs accuracy_reward` 这一项不能漏。CLI 的每个官方示例都带着它，没有它就没有打分函数。

**Python 脚本适合改东西。** 要自定义奖励、要改配置、要加回调，都得写脚本。模板在 `code/train_grpo.py`，直接改。

CLI 还有一个容易忽略的限制：它只能吃「已经带 `prompt` 列」的数据集。GSM8K 原始数据只有 `question` 和 `answer`，直接喂会报错。转格式的方法在 `03-数据/02-GSM8K与格式转换.md`。

---

## 七、快速自检清单

开跑之前过一遍，能省掉大部分低级错误：

- [ ] `nvidia-smi` 能看到卡，显存基本空着
- [ ] `python -c "import torch; print(torch.cuda.is_available())"` 输出 True
- [ ] `trl.__version__` 打出版本号，记下这个号
- [ ] `from trl.rewards import accuracy_reward` 不报错
- [ ] `HF_ENDPOINT` 已设，`hf download` 能拉到文件
- [ ] 数据集里确认有 `prompt` 列，且答案能正常提取

---

## 八、相关文档

- 网络与下载：`04-国内网络.md`
- 数据结构与转换脚本：`03-数据/02-GSM8K与格式转换.md`
- 报错怎么办：`05-排错/01-症状速查.md`
- 官方文档：<https://huggingface.co/docs/trl/>
