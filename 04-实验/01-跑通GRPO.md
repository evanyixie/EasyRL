# 实验一：今天就把 GRPO 跑起来

> 时间：约两小时，加一次模型下载的时间。
> 目标：看到一条会动的奖励曲线。不需要懂原理，不需要写算法。
> 做完标志：终端在滚 reward，你能说出改了哪个参数、曲线变成什么样。

---

## 开跑之前

你需要三样东西：一张按小时计费的 4090、一个能上网的终端、两个小时。

不要做的事：不要先读论文，不要先配一个完美的环境，不要想着一次跑出好结果。这一轮的目的是把链路走通。

---

## 0–20 分　开卡

去 AutoDL 开一台单卡 **RTX 4090（24G）**，¥1.88/小时。

镜像选 PyTorch 现成环境，要求两个：**Python 3.11 或 3.12**、**CUDA 12.1 以上**。

Python 版本这里容易选错。选 3.10 的镜像装最新 TRL 会直接被拒，因为 TRL 1.18 要求 ≥3.11。

**做完标志**：`nvidia-smi` 能看到一张 4090，24G 显存基本空着。

---

## 20–40 分　装库

```bash
export HF_ENDPOINT=https://hf-mirror.com
echo 'export HF_ENDPOINT=https://hf-mirror.com' >> ~/.bashrc

pip install "trl[math_verify]" "transformers" "datasets" "accelerate" "peft"
```

`[math_verify]` 这个 extra 不能漏。内置的 `accuracy_reward` 依赖它，漏了会在 import 时报缺包。

验证两行：

```bash
python -c "import trl; print(trl.__version__)"      # 打出版本号，记下来
python -c "from trl.rewards import accuracy_reward; print('ok')"
```

**做完标志**：两行都过。把版本号记在实验记录里，以后查默认值要用。

---

## 40–60 分　下数据和模型

```bash
# 模型：Qwen 是国产模型，走魔搭更快
pip install modelscope
modelscope download --model Qwen/Qwen2.5-0.5B-Instruct --local_dir ./models/qwen05

# 数据：GSM8K
hf download --repo-type dataset openai/gsm8k --local-dir ./data/gsm8k_raw
```

如果魔搭也慢，模型走 HF 镜像：`hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir ./models/qwen05`。

**做完标志**：两个目录里有文件，模型目录下能看到 `config.json` 和权重文件。

---

## 60–90 分　跑起来

建议两条路都走一遍：先用命令行确认链路通，再用脚本跑正式训练。

### 路线 A：命令行（5 分钟，确认链路）

```bash
trl grpo \
  --model_name_or_path Qwen/Qwen2.5-0.5B-Instruct \
  --dataset_name trl-lib/DeepMath-103K \
  --reward_funcs accuracy_reward \
  --num_generations 8
```

三个地方不要改错：

- `--reward_funcs accuracy_reward` 不能漏。没有它就没有打分函数，训练起不来。这是最容易漏的一项。
- 数据集用 `trl-lib/DeepMath-103K`，它带答案列，能直接配 `accuracy_reward`。**不要换成 `openai/gsm8k`**，GSM8K 只有 `question` 和 `answer` 两列，没有 `prompt` 列，会直接报错。
- `--num_generations 8` 是组大小，显存不够就往下调。

看到 step 和 reward 开始滚动，链路就通了。按 Ctrl+C 停掉，进路线 B。

### 路线 B：脚本（正式训练）

先把 GSM8K 转成 TRL 要的格式：

```bash
python code/prepare_data.py --dataset gsm8k --target trl \
    --out ./data/gsm8k_trl --train-size 1000 --eval-size 200
```

然后跑：

```bash
python code/train_grpo.py \
    --model ./models/qwen05 \
    --data ./data/gsm8k_trl \
    --output ./runs/exp1 \
    --num-generations 8 \
    --max-steps 200
```

脚本里有四样东西值得先看一遍：奖励函数长什么样、`GRPOConfig` 里改了哪些默认值、监控指标怎么打、检查点怎么存。

**做完标志**：训练跑过 50 步没有崩，日志里 reward 有起伏。

---

## 90–120 分　看曲线，改一处，再跑

### 先挂监控

```bash
pip install swanlab
swanlab login
python code/train_grpo.py ... --report-to swanlab
```

wandb 也行，看你习惯。不挂监控就只能在终端看数字，看不出趋势。

### 盯五个量

| 量 | 正常 | 异常信号 |
|---|---|---|
| 奖励 | 缓慢上升，有抖动 | 一直不变、突然暴涨 |
| 回答长度 | 稳定或小幅上升 | 翻倍增长而正确率不动 |
| 熵 | 缓慢下降 | 几步之内掉到接近零 |
| KL | 小幅波动 | 持续单向漂移 |
| 零梯度批次占比 | 低于 30% | 超过一半 |

### 只改一处，再跑一次

最值得先试的三个改动：

1. `--num-generations 4`：组变小，看曲线是不是更抖。
2. 奖励里格式权重从 0.2 改成 0.5：看正确率会不会被格式分盖住。
3. 换一批更简单的题（`--train-size 200` 且只用前 200 条）：看奖励是不是涨得更快。

一次只改一处。改两处，就说不清是哪个起的作用。

**做完标志**：你能说出「改了这个，曲线变成这样」。这一句就是今天的收获，比背十个公式有用。

---

## 一天结束时你该有

- 一条会动的奖励曲线，截图存下来
- 一份改过参数的对照记录，哪怕只有两行
- 一串具体报错和对应的解决办法

带着这些问题去读 `01-理论/01-两小时速览.md`，两小时足够把用到的道理串起来。

---

## 一个实际提醒

0.5B 的模型只够跑通流程，别指望它突然变聪明。

TinyZero 的仓库里写得很直接：Qwen2.5-0.5B 这个基座学不会推理；能自己长出自我验证和搜索行为的是 3B。1.5B 处在中间，能不能出效果看任务。

今天的目标是「链路通、曲线动」，不是「模型变强」。想看后者，等流程熟了再换 1.5B 或 3B。

---

## 出问题去哪查

| 症状 | 去哪 |
|---|---|
| 装不上库、import 报错 | `05-排错/01-症状速查.md` |
| 显存不够 | 先降 `num_generations` 和 `max_completion_length`，再考虑开梯度检查点 |
| 奖励一直是 0 | 先查数据格式，再看 `03-数据/02-GSM8K与格式转换.md` |
| 曲线不动 | `05-排错/01-症状速查.md` 的「奖励不涨」一行 |
| 想看每个参数干什么 | `02-改参数.md` |
