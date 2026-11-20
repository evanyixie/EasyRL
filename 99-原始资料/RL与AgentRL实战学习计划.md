# RL 与 AgentRL 实战学习计划（工程导向 · 岔路规避版）

> **适用对象**：有多年工程经验、做过 SFT / code agent、目标转向 LLM post-training 与 Agent RL 方向的工程师。
> **使用方法**：本文档按"先实践、理论按需回填"的原则组织。第二章的岔路识别请先通读一遍，之后按第四至第七章的实战顺序执行，卡住时回到第三章和第八章索引对应资料。所有外部资源均在正文中以内联链接给出，可按目录跳转查阅。
> **版本**：2026 年 11 月。本领域迭代极快，文中框架版本号和价格请在执行时以官方页面为准。

## 目录

- 一、总览：学习路线与预算
- 二、岔路识别：不要投入时间的技术清单
- 三、第 0 天：理论速成（3–5 小时）
- 四、实战 1：TRL + GRPO + GSM8K（第 1–2 周）
- 五、实战 2：verl + 代码 RLVR（第 3–7 周）
- 六、实战 3：Agent RL 多轮工具调用（第 8–13 周）
- 七、实战 4：作品集项目（第 10–16 周，与实战 3 并行）
- 八、资源索引（数据集 / 模型 / 框架文档 / 中文资料 / 算力平台）
- 九、常见坑清单
- 十、附录：16 周执行表

---

## 一、总览：学习路线与预算

整个计划只用一天时间学理论，其余全部是实战。主线是四个层层递进的实战项目：**单轮 GRPO（TRL）→ 工业级框架（verl）→ 多轮 Agent RL → 自主作品集项目**。选择这条主线的原因在于当前行业共识：LLM 后训练的奖励信号已经从"人类偏好"整体迁移到"可验证正确性"，即 RLVR（Reinforcement Learning with Verifiable Rewards）范式，它驱动了 DeepSeek-R1、OpenAI o 系列、GPT-5 等推理模型 ([State of RL 2025](https://www.turingpost.com/p/stateofrl2025), [2026 面向 LLM 的 RL 方法总结](https://cloud.tencent.com/developer/article/2671456))。因此实战任务全部选取可程序化验证奖励的场景（数学答案、单元测试、任务成功率），不碰需要训练奖励模型的传统 RLHF 路线。

![LLM 强化学习演进时间线](images/rl_timeline.png)

时间线揭示了"删繁就简"的演进逻辑：PPO+RLHF（2022）需要奖励模型和 Critic；DPO（2023）删掉奖励模型；GRPO+RLVR（2024–2025）再删掉 Critic；DAPO/GSPO（2025）转向训练稳定性；2025 下半年起主战场转向 Agentic RL ([从 PPO 到 GRPO 再到 DAPO/GSPO 的选型地图](https://gitcode.csdn.net/6a26c1c3662f9a54cb7b5b9f.html))。学习计划严格跟随这条主线，左侧两条岔路（经典 RL、对齐时代的深入挖掘）在第二章详细说明为什么跳过。

![16 周学习路线甘特图](images/learning_gantt.png)

算力全部通过租用获得，总预算约 **5000–12000 元**（按 16 周、每阶段做 3–5 轮完整实验估算）。参考 2026 年年中价格：AutoDL 的 RTX 4090 约 2.19 元/卡时、A100 40G 约 3.45 元/卡时 ([晨涧云与 AutoDL 价格实测对比](https://www.mornai.cn/news/gpu/mornai-and-autodl-gpu-rent-price-comparison-2026-07/))，A100 80G 约 12.8 元/卡时 ([算力海价格对比](https://suanlihai.com/))。省钱的核心纪律是：所有逻辑先在单卡小模型上跑通，再租大卡做正式训练；所有训练脚本必须支持 checkpoint 断点续训。

![各阶段算力预算](images/compute_budget.png)

---

## 二、岔路识别：不要投入时间的技术清单

这一章是整个计划的地基。RL 领域有 30 年历史，其中绝大多数内容与"给大模型做 RL"无关；LLM RL 本身也迭代了三代，很多 2023 年之前的教程讲的做法已被淘汰。下面按"完全跳过 / 只读概念 / 暂缓"三档给出清单和理由。

### 2.1 完全跳过的岔路（投入产出比极低）

| 岔路 | 为什么跳过 |
|---|---|
| **经典 value-based RL**：Q-learning、DQN 及其变体（Double/Dueling/PER）、Sarsa、TD 学习深入推导 | RL 分基于价值和基于策略两条路线，大模型对齐走的是策略路线（REINFORCE→PPO），DQN 这条线训练的是价值网络、反推策略，与 LLM RL 的算法内核无关 ([Hands-on Modern RL](https://walkinglabs.github.io/hands-on-modern-rl/preface/introduction)) |
| **Atari / MuJoCo / 倒立摆等 Gym 经典环境实战** | 动作空间、状态表示、奖励密度与 LLM 场景完全不同，练手形成不了可迁移直觉 |
| **DDPG / TD3 / SAC 等连续控制算法** | 面向机器人连续动作空间，LLM 动作空间是离散词表 |
| **AlphaGo/AlphaStar 式 MCTS + self-play 深入** | 概念上知道"自我对弈"即可，工程栈完全不同；语言版 AlphaZero 是前沿实验室的方向，不是个人租卡能复现的 ([2026 面向 LLM 的 RL 方法总结](https://cloud.tencent.com/developer/article/2671456)) |
| **多智能体 RL（MARL）** | 2026 年仍是研究前沿，工业界 Agent RL 岗位的核心是单智能体 + 工具/环境交互 |
| **自己从零写 RL 训练框架** | 2026 年开源栈（TRL/verl/OpenRLHF/SkyRL）已高度成熟，前沿实验室与开源团队的能力差距在现代深度学习里少见地小 ([2026 面向 LLM 的 RL 方法总结](https://cloud.tencent.com/developer/article/2671456))。自研框架是重复造轮子，且面试不认 |

### 2.2 只读概念、不做实践的岔路

| 主题 | 给多少时间 | 理由 |
|---|---|---|
| **传统 RLHF 三阶段（奖励模型训练 + PPO）** | 1 小时读概念 | 奖励模型路线噪声大、成本高，推理任务上已被 RLVR 取代；RLHF 正退化为只做风格/拒答的"薄薄一层专门化" ([2026 面向 LLM 的 RL 方法总结](https://cloud.tencent.com/developer/article/2671456))。面试会问原理，但不需要亲手训练奖励模型 |
| **DPO 及其变体（KTO/ORPO）** | 30 分钟 | DPO 本质是离线偏好对的监督损失，不做探索，严格说不算 RL；在数学、代码、Agent 轨迹这类需要自主发现路径的任务上很快触顶 ([2026 面向 LLM 的 RL 方法总结](https://cloud.tencent.com/developer/article/2671456))。知道它解决什么问题、为什么不适用你的目标即可 |
| **PPO 的完整数学推导与调参细节** | 1 小时 | PPO 仍是 RLHF 场景的常用基线，但你要实战的是 GRPO；理解"clip 防止策略更新过大 + GAE 估计优势"一句话即可，深入推导等用到再补 ([State of RL 2025](https://www.turingpost.com/p/stateofrl2025)) |
| **MDP / 贝尔曼方程严格推导** | 30 分钟 | Agent RL 文献用 MDP 语言描述问题，看得懂符号即可，不需要会证明收敛性 |

### 2.3 暂缓学习（学到后面再回头看）

**大规模分布式训练基建（Megatron-LM 并行策略、流水线并行、MoE 训练）** 值得暂缓。7B 以下模型用 FSDP 后端足够，Megatron 在 verl 里是一个可换的后端选项，遇到 30B+ 模型或 MoE 训练需求时再深入不迟 ([verl-rl-training 技能说明](https://github.com/KalarisLabs/research-agent-skills/blob/main/skills/verl-rl-training/SKILL.md))。**RL 算法的前沿变体（DAPO、GSPO、BAPO、F-GRPO、POPO 等）** 也暂缓：GRPO 仍是开源推理 RL 的重要默认基线，但已不能再称为"最先进算法"，2025 年后的主线是更稳定、更高效地做大规模 rollout 和策略更新 ([选型地图](https://gitcode.csdn.net/6a26c1c3662f9a54cb7b5b9f.html))。先把 GRPO 练到能独立调通，变体都是在此之上的增量改进，届时每篇论文 1–2 小时就能吸收。

### 2.4 中文资料的"章节级"取舍

如果看 DataWhale 的《Easy RL 强化学习教程》（蘑菇书，免费在线版 ([蘑菇书 EasyRL](https://datawhalechina.github.io/easy-rl/))），**只读第 1、2、4、5、9 章**（RL 基础、MDP、策略梯度、PPO、Actor-Critic），跳过第 3 章（表格型方法）、6–8 章（DQN 三章）、11–12 章（模仿学习、DDPG）。第 10 章"稀疏奖励"值得翻一遍，因为 Agent RL 的奖励稀疏问题是真实痛点。蘑菇书的优势是中文、有面试题、公式推导详细，缺点是内容截至经典 RL，不包含任何 LLM RL——所以它只用来补第 0 天的理论基础，不要当成主线教材。

---

## 三、第 0 天：理论速成（3–5 小时）

目标只有一个：能看懂 GRPO 的训练循环和损失函数，能跟面试官讲清"SFT 和 RL 的本质区别"。不追求数学严格性，不扩展阅读。

### 3.1 最小理论清单（按顺序过一遍）

1. **RL 基本设定（30 分钟）**：状态、动作、策略、轨迹、奖励、回报。在 LLM 语境下：状态是 prompt（或对话历史），动作是生成的 token/response，奖励由验证器给出 ([State of RL 2025](https://www.turingpost.com/p/stateofrl2025))。
2. **策略梯度直觉（45 分钟）**：好动作概率调高、坏动作概率调低；REINFORCE 是源头。看蘑菇书第 4 章 ([蘑菇书 EasyRL](https://datawhalechina.github.io/easy-rl/))。
3. **PPO 一页纸（60 分钟）**：重要性采样比率、clip 机制（防止更新步子太大）、GAE 优势估计的存在即可。看蘑菇书第 5 章。
4. **GRPO 一页纸（90 分钟，全天重点）**：同一 prompt 采样 G 个回答，用组内均值和标准差做归一化得到相对优势 A_i = (r_i − μ_group) / σ_group，从而**不需要 Critic 网络，也不需要奖励模型**；KL 惩罚防止策略漂移 ([选型地图](https://gitcode.csdn.net/6a26c1c3662f9a54cb7b5b9f.html))。读 DeepSeekMath 论文（arXiv:2402.03300）第 4 节 + DeepSeek-R1 论文（arXiv:2501.12948）的训练部分。
5. **RLVR 范式（30 分钟）**：奖励来自程序化验证（数学答案比对、单测通过、格式检查），而非人类偏好。这是当前推理模型训练的主导范式 ([State of RL 2025](https://www.turingpost.com/p/stateofrl2025))。
6. **SFT 与 RL 的区别（15 分钟）**：SFT 逐 token 模仿标准答案，RL 对整个 response 按结果优化；前者受限于数据上限，后者允许模型自主探索出数据里没有的解法。

### 3.2 自测题（答不出就回炉对应条目）

- GRPO 相对 PPO 删掉了什么组件？代价是什么？（答：Critic 价值网络；代价是需要每个 prompt 采样一组回答，rollout 成本上升）
- 一组回答全对或全错时 GRPO 会发生什么？（答：组内标准差为 0，优势无法计算，需要过滤这些组或加 ε ([选型地图](https://gitcode.csdn.net/6a26c1c3662f9a54cb7b5b9f.html))）
- 为什么 RL 训练的学习率比 SFT 低一个数量级？（典型范围 1e-6 ~ 5e-6 ([选型地图](https://gitcode.csdn.net/6a26c1c3662f9a54cb7b5b9f.html))）
- reward hacking 是什么？举一个代码任务里的例子。（答：模型钻奖励函数的空子，比如背下单测用例或只输出 `#### 42` 格式的假答案；必须做 held-out 评测 + 人工抽检 ([选型地图](https://gitcode.csdn.net/6a26c1c3662f9a54cb7b5b9f.html))）

**产出**：一张 A4 笔记，手写 GRPO 训练循环伪代码（采样→算 reward→组内归一化→clip 更新→KL 约束），贴在工位上。此后不再安排整块理论时间，全部在实战中按需回填。

---

## 四、实战 1：TRL + GRPO + GSM8K（第 1–2 周）

**目标**：把"数据→采样→奖励→优势→更新"的完整 RL 训练循环在小模型上亲手跑通，建立读曲线、查问题的工程直觉。这一阶段不求效果，求"每个环节都摸过一遍"。

### 4.1 为什么用 TRL 入门

TRL 是 HuggingFace 的后训练库，2026 年 3 月发布 v1.0 主线，GRPOTrainer 是其在线方法的核心组件 ([TRL 库指南](https://www.aquanode.io/blog/trl-library-guide))。它把 rollout、reward、advantage、更新全部封装好，几十行代码就能跑通，适合建立端到端概念；代价是抽象层级高、不适合生产——这正是实战 2 换 verl 的原因。TRL 与 HuggingFace 生态（transformers/datasets/accelerate）无缝衔接，你已有的工程经验可以直接复用。

### 4.2 环境配置

| 项目 | 配置 |
|---|---|
| 算力 | 单张 RTX 4090（24GB），AutoDL 约 2 元/卡时 ([价格实测](https://www.mornai.cn/news/gpu/mornai-and-autodl-gpu-rent-price-comparison-2026-07/))；阶段总预算 100–300 元 |
| 镜像 | AutoDL 官方 PyTorch 镜像（PyTorch 2.x + CUDA 12.x）即可，无需自己装 CUDA |
| 安装 | `pip install trl[vllm] datasets accelerate`，TRL 的 GRPO 生成阶段集成 vLLM ([TRL 库指南](https://www.aquanode.io/blog/trl-library-guide)) |
| 模型 | Qwen/Qwen2.5-0.5B-Instruct 起步，跑通后可换 1.5B；国内服务器用 ModelScope 下载（见 8.3） |

vLLM 版本兼容是最容易卡住的地方：vLLM 官方提供针对不同 CUDA 版本的预编译 wheel，安装时 PyTorch、CUDA、vLLM 三者版本必须一致 ([vLLM 中文站安装文档](https://vllm.hyper.ai/docs/getting-started/installation/gpu/))。在 AutoDL 这类平台上最简单的做法是选一个社区里验证过的"vLLM + PyTorch"现成镜像，避免自己编译。TRL 的 vLLM 有两种模式：colocate（默认，vLLM 与训练共享 GPU，`vllm_gpu_memory_utilization` 默认 0.3）和 server（vLLM 独占 GPU 跑独立进程）([TRL 库指南](https://www.aquanode.io/blog/trl-library-guide))。单卡入门用 colocate 即可。

### 4.3 数据下载与格式

GSM8K 是小学数学应用题数据集，训练集 7473 条、测试集 1319 条 ([verl GSM8K 示例文档](https://verl.readthedocs.io/en/v0.4.0/examples/gsm8k_example.html))，HuggingFace 地址 `openai/gsm8k` ([GSM8K 数据集](https://huggingface.co/datasets/gsm8k))。数据字段为 `question` 和 `answer`，答案最后一行以 `####` 开头给出最终数字，例如 `#### 42` ([数学数据集介绍](https://www.cnblogs.com/moonout/p/19611573))。

国内服务器直接访问 HuggingFace 可能失败，两种解法：设环境变量 `HF_ENDPOINT=https://hf-mirror.com` 走镜像站，或先用 `modelscope download` 把数据集拉到本地再 `load_dataset` 本地路径 ([verl 快速入门实践](https://blog.csdn.net/2201_75464249/article/details/148879767))。预处理要做的只有一件事：从 `answer` 里正则提取 `####` 后的数字作为 `ground_truth` 列。

### 4.4 最小可跑代码

TRL 官方 quickstart 的骨架如下（配合自定义 reward 函数使用）([TRL 库指南](https://www.aquanode.io/blog/trl-library-guide))：

```python
from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer
import re

dataset = load_dataset("openai/gsm8k", "main", split="train")
dataset = dataset.map(lambda x: {"ground_truth": x["answer"].split("####")[-1].strip(),
                                 "prompt": x["question"]})

def reward_accuracy(completions, ground_truth, **kwargs):
    # 从回答中提取 #### 后的数字，与标准答案比对
    rewards = []
    for comp, gt in zip(completions, ground_truth):
        m = re.search(r"####\s*([\d,\.]+)", comp)
        rewards.append(1.0 if m and m.group(1).replace(",", "") == gt.replace(",", "") else 0.0)
    return rewards

def reward_format(completions, **kwargs):
    # 格式奖励：鼓励模型输出 #### 标记
    return [0.2 if "####" in c else 0.0 for c in completions]

config = GRPOConfig(
    output_dir="./grpo_gsm8k",
    learning_rate=1e-6,
    num_generations=8,        # GRPO 组大小 G，显存允许再加大
    max_completion_length=512,
    per_device_train_batch_size=8,
    use_vllm=True,            # 需要 pip install trl[vllm]
    logging_steps=5,
    save_steps=100,
)
trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    args=config,
    reward_funcs=[reward_accuracy, reward_format],
    train_dataset=dataset,
)
trainer.train()
```

### 4.5 关键超参与验收标准

GRPO 实战中社区验证过的关键参数范围 ([选型地图](https://gitcode.csdn.net/6a26c1c3662f9a54cb7b5b9f.html))：

| 参数 | 推荐范围 | 说明 |
|---|---|---|
| 组大小 G（num_generations） | 8–64 | 越大优势估计方差越低，rollout 成本线性增加；入门用 8 |
| KL 系数 β | 0.001–0.04 | 控制策略漂移；训练初期可偏大保稳定 |
| 学习率 | 1e-6 ~ 5e-6 | 比 SFT 低一个数量级 |
| 奖励设计 | 0/1 二元 + 小权重格式奖励 | 最简单可行，但警惕 reward hacking |

**验收标准**：(1) 训练能稳定跑 200+ step 不崩；(2) `reward/accuracy` 曲线相对 base 有可见上升（0.5B 模型从个位数准确率升到 20–40% 量级即正常）；(3) 能解释日志里 reward、KL、completion 长度三条曲线各自的变化原因；(4) 抽样读 20 条模型输出，确认模型不是靠背格式钻空子。

### 4.6 理论回填触发器（卡住时看这里）

- **训练早期就崩 / reward 归零** → 回去查"组内标准差为 0 的退化组"问题（3.2 自测题第 2 条）。
- **reward 不涨且 KL 飙升** → 回去看 KL 系数的作用，尝试调大 β。
- **显存爆** → 减小 `num_generations` 或 `max_completion_length`，或调低 `vllm_gpu_memory_utilization` ([TRL 库指南](https://www.aquanode.io/blog/trl-library-guide))。
- **想深究为什么 relative reward 有效** → 读 DeepSeekMath 论文对 GRPO 优势的推导。

---

## 五、实战 2：verl + 代码 RLVR（第 3–7 周）

**目标**：掌握工业界真实在用的 RL 训练栈，把任务从数学切换到代码生成（可验证奖励 = 单元测试通过率），理解 rollout 与 training 分离的系统架构。这是整个计划中含金量最高的阶段，也是 Agent post-training 岗位面试的核心。

### 5.1 为什么是 verl

verl 是字节跳动 Seed 团队开源的生产级 RL 训练库，实现 HybridFlow 架构（EuroSys 2025），支撑过豆包 1.5 Pro 的训练，验证过 0.5B 到 671B 的规模；训练后端可换 FSDP/FSDP2/Megatron-LM，rollout 引擎可换 vLLM/SGLang，算法覆盖 PPO、GRPO、DAPO、RLOO、REINFORCE++ 等 ([verl-rl-training 技能说明](https://github.com/KalarisLabs/research-agent-skills/blob/main/skills/verl-rl-training/SKILL.md))。在 2026 年的框架全景中，它是"吞吐最高、生产广度最大"的选项 ([Agent 全栈工程师技术手册](https://ai-ear.cn/cloud-ops/ai-agent/Agent%E5%85%A8%E6%A0%88%E5%B7%A5%E7%A8%8B%E5%B8%88%E6%8A%80%E6%9C%AF%E6%89%8B%E5%86%8C.html))。学会 verl 意味着你看懂了大厂后训练系统的通用架构：rollout 引擎负责高吞吐采样，训练引擎负责梯度更新，两者通过权重同步机制串联。

### 5.2 环境配置（Docker 路线，强烈推荐）

verl 对环境非常挑剔（CUDA、flash-attn、apex 等原生依赖），**强烈建议直接用官方 Docker 镜像**，不要徒手配环境 ([veRL 介绍](https://meetcoding.cn/verl/introduction.html))：

```bash
# 1. 拉取并启动容器（镜像 tag 按"推理引擎+训练栈"组织，以 DockerHub verlai/verl 页面为准）
docker create --runtime=nvidia --gpus all --net=host --shm-size="10g" \
  --cap-add=SYS_ADMIN -v .:/workspace/verl --name verl \
  verlai/verl:vllm011.latest sleep infinity
docker start verl && docker exec -it verl bash

# 2. 镜像内依赖已齐全，只装 verl 本体
git clone https://github.com/verl-project/verl && cd verl
pip3 install --no-deps -e .
```

AutoDL 上部分实例不开放 Docker 权限，替代方案是选社区的 verl 预装镜像，或按官方文档从源码 `pip install -e .[vllm]` 安装（Python 3.10+、Linux）([verl-rl-training 技能说明](https://github.com/KalarisLabs/research-agent-skills/blob/main/skills/verl-rl-training/SKILL.md))。另有官方 uv 路线可从锁文件一键构建环境 ([Megatron-FSDP 示例文档](https://verl.org.cn/en/latest/examples/megatron_fsdp_example.html))。

### 5.3 先复现官方 GSM8K 热身（第 3 周）

不要跳过这一步：用官方 quickstart 在 verl 上重跑一遍 GSM8K，目的是熟悉 verl 的配置体系（Hydra 风格命令行参数）和数据格式，为代码任务铺路。

```bash
# 数据预处理：自动下载 GSM8K 并转成 verl 要求的 parquet 格式
python3 examples/data_preprocess/gsm8k.py --local_save_dir ~/data/gsm8k

# GRPO 训练（单卡 24GB 可跑 0.5B）
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=~/data/gsm8k/train.parquet \
    actor_rollout_ref.model.path=Qwen/Qwen2.5-0.5B-Instruct \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.actor.use_kl_loss=True \
    trainer.n_gpus_per_node=1
```

verl 的 parquet 数据每行需要三个关键字段：`prompt`（输入文本）、`reward_model.ground_truth`（标准答案）、`data_source`（来源标识，用于日志分组）([Hands-on Modern RL 的 verl 章节](https://walkinglabs.github.io/hands-on-modern-rl/chapter15_rlhf/verl-ppo-gsm8k))。模型下载走 ModelScope：设置 `VERL_USE_MODELSCOPE=True` 后可直接在配置里写 ModelScope 模型名 ([verl GSM8K 示例文档](https://verl.readthedocs.io/en/v0.4.0/examples/gsm8k_example.html))。

### 5.4 主线任务：代码生成 RLVR（第 4–6 周）

把任务换成代码生成：模型生成函数实现，奖励 = 沙箱中跑单元测试的通过率。推荐数据集（带单元测试、规模适中）：

| 数据集 | 规模 | 特点 | 地址 |
|---|---|---|---|
| KodCode-V1 | 44.7 万题 | 2025 年发布，多样性高、难度分层、题题带单测和验证过的参考解，当前代码 RLVR 的首选 ([KodCode 论文](https://arxiv.org/html/2503.02951v1)) | huggingface.co/datasets/KodCode/KodCode-V1 |
| TACO | 2.6 万题 | 竞赛难度，带单测，被大量代码 RL 工作使用 ([KodCode 论文对比表](https://arxiv.org/html/2503.02951v1)) | huggingface.co/datasets/BAAI/TACO |
| APPS | 1 万题 | 经典基准，偏难 | huggingface.co/datasets/codeparrot/apps |

建议从 KodCode 的入门子集开始。工程上最重要的三件事：

1. **奖励沙箱**：单测必须在隔离环境里执行（Docker 容器或 sandbox-fusion 这类服务），模型生成的代码可能含危险操作，直接在训练机上 `exec` 是安全事故的标配剧本。verl 生态里有现成的 sandbox 集成（ReTool recipe 使用 sandbox-fusion）([verl 技术分享](https://qingkeai.online/upload/pdf/20250824/verl.pdf))。
2. **模型选择**：Qwen2.5-Coder-7B-Instruct，代码基座比通用基座起点高得多。
3. **规模与算力**：7B 全参 GRPO 建议 4×A100(80G) 或 8×4090；verl 支持 LoRA RL，预算紧可以先用 LoRA 把链路跑通再升全参 ([verl-rl-training 技能说明](https://github.com/KalarisLabs/research-agent-skills/blob/main/skills/verl-rl-training/SKILL.md))。

### 5.5 必须搞懂的架构问题（面试弹药）

- verl 的 HybridFlow 如何把"生成（自回归、访存密集）"和"训练（计算密集）"两种负载调度到同一组 GPU 上？
- rollout 引擎（vLLM/SGLang）与训练引擎（FSDP）之间的**权重同步**怎么做的？为什么这是 RL 训练独有的开销？
- 7B 模型 + G=8 + 4K 序列，一次 rollout 产生多少 token？显存怎么算账？
- 为什么 RL 训练的瓶颈通常在 rollout 而不是 backward？这对你设计实验节奏有什么影响？

**验收标准**：(1) 在 verl 上完成一次 7B 模型的代码 RLVR 训练，pass@1 相对 base 有提升；(2) 能画出 rollout/training 分离架构图并讲清数据流向；(3) 写一篇技术博客，拆解 verl 配置体系、显存账本和你调过的参数。

---

## 六、实战 3：Agent RL 多轮工具调用（第 8–13 周）

**目标**：从"单轮生成"跨到"多轮交互"——模型在 rollout 中调用工具、读取环境返回、继续推理，最终在完整轨迹上拿奖励。Agentic RL 与传统 RLHF 的差异体现在六个维度：交互模式（单轮→多轮）、动作粒度（token→分层动作）、轨迹长度（10–100 轮）、奖励密度（稠密→稀疏）、环境复杂度（文本→沙箱/外部系统）、典型应用（对话质量→代码修复/自动化任务）([阿里云 ACK Agentic RL 文档](https://help.aliyun.com/zh/ack/training-agentic-reinforcement-learning-on-ack-using-the-verl-framework))。

### 6.1 三步走路径

**第一步（第 8–9 周）：复现 Search-R1，理解多轮 RL 的最小闭环。** Search-R1 让模型学会自主决定何时搜索、搜什么、何时停止，训练只检查最终答案对错（outcome reward），用检索内容的 token 掩码保证训练稳定 ([Agent+RL 开源项目汇总](https://github.com/adongwanai/AgentGuide/blob/main/resources/agent/papers/agent_rl/Agent%E2%9E%95RL%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E6%B1%87%E6%80%BB.md))。官方仓库在 GitHub（PeterGriffinJin/Search-R1），训练数据是公开的 `PeterJinGo/nq_hotpotqa_train`（NQ 79,168 题 + HotpotQA 90,447 题）。低成本复现路线推荐 DataWhale 的 agentic-rl-lab：它把原版 160GB 的本地 Wikipedia 索引 + 检索服务器替换为可切换的在线搜索 API（Wikipedia Action API 免费），并完整开源了从数据准备到训练评测的代码，还把"搜索结果保留在上下文但不参与 loss"这类多轮 RL 最微妙的实现细节逐一拆解 ([Agentic RL Lab 的 Search-R1 复现](https://datawhalechina.github.io/agentic-rl-lab/experiments/search-r1/))。

**第二步（第 10–11 周）：在 verl 里跑多轮 rollout。** 读官方 Agent Loop 文档：AgentLoopManager 把 batch 切给 AgentLoopWorker，每个 prompt 跑一个用户自定义的 agent 协程，循环调用 LLM 生成 API 和工具，最终轨迹统一算奖励 ([verl Agent Loop 文档](https://verl.readthedocs.io/en/latest/advance/agent_loop.html))。verl 的多轮配置用 SGLang 引擎 + `multi_turn.enable=True`，工具用 `@function_tool` 装饰器注册普通 Python 函数即可 ([verl 多轮 Rollout 文档](https://verl.readthedocs.io/en/latest/sglang_multiturn/multiturn.html))。官方还提供了 ReTool 的端到端复现 recipe（数据处理 + SFT + 代码沙箱 + RL 训练脚本 + wandb 轨迹），直接照着做 ([verl 技术分享](https://qingkeai.online/upload/pdf/20250824/verl.pdf))。

**第三步（第 12–13 周）：上代码 Agent 任务（SWE 方向）。** 选项有两个：verl + Harbor 沙箱跑 SWE-bench 类任务（阿里云有完整的集群版教程可参考其架构）([阿里云 ACK Agentic RL 文档](https://help.aliyun.com/zh/ack/training-agentic-reinforcement-learning-on-ack-using-the-verl-framework))，或改用 SkyRL——它专为长周期真实任务设计，把训练库、Agent 编排层（SkyRL-Agent）、环境层（SkyRL-Gym）分离，官方有 mini-SWE 的 8B 训练脚本 ([SkyRL 部署指南](https://www.spheron.network/blog/deploy-skyrl-on-gpu-cloud-train-coding-agents-with-rl-on-h100/))。SkyRL-Agent 的 rollout 分三段：运行时初始化、agent 执行、奖励计算，轨迹经后处理可对接 SkyRL-train、verl 等多种训练后端 ([SkyRL-Agent 论文](https://arxiv.org/html/2511.16108v1))。

### 6.2 多轮 RL 的三个核心实现细节

这三个细节是单轮到多轮的真正门槛，务必在复现时逐一确认：

1. **Loss 掩码**：工具返回的 observation 要保留在上下文里（影响后续决策），但不能参与策略梯度——它不是模型生成的动作。实现上给 observation token 填零优势，只让 assistant token 参与 loss ([Agentic RL Lab 的 Search-R1 复现](https://datawhalechina.github.io/agentic-rl-lab/experiments/search-r1/))。
2. **多轮 tokenization**：verl 用 delta-based 策略——每次生成后对增量部分单独分词，确保 loss mask 精确覆盖 assistant 新 token；chat template 不匹配会静默出错，verl 内置了边界一致性检查（`tokenization_sanity_check_mode`）([verl 多轮 Rollout 文档](https://verl.readthedocs.io/en/latest/sglang_multiturn/multiturn.html))。
3. **异步与长尾**：多轮 rollout 的轨迹长度差异极大，同步训练会被最慢的轨迹拖住。工程对策包括异步 rollout（AReaL 的 staleness-aware 训练）、部分 rollout、以及"请求级负载均衡" ([框架对比](https://github.com/runzhliu/aik8s/blob/main/translations/en/ai-k8s/rag-agent/agent-rl-verl-miles-overview.md))。

### 6.3 训练时看哪些指标

多轮任务不能只看 reward 曲线。关键监控指标包括：`reward/correct`（最终正确率）、`reward/format`（格式合规率）、`rollout/turns`（轨迹轮次变化）、`rollout/degenerate_group_rate`（组内无训练信号的比例）、`search/success_rate` 与 `search/error_rate`（工具环境可靠性——reward 下跌时先查环境再怀疑策略）([Agentic RL Lab 的 Search-R1 复现](https://datawhalechina.github.io/agentic-rl-lab/experiments/search-r1/))。

**验收标准**：(1) Search-R1 复现训练中 Macro EM 和格式率相对 base 有可复现的提升；(2) 能讲清 loss 掩码和 delta tokenization 为什么必须这么做；(3) 在 verl 或 SkyRL 上跑通一个自定义工具的多轮训练。

---

## 七、实战 4：作品集项目（第 10–16 周，与实战 3 并行）

**目标**：把多年 code agent / 生成式 UI 的业务积累变成差异化竞争力——"给真实业务 agent 做 RL 训练闭环"。这是简历和面试里别人抄不走的东西。

### 7.1 选题标准

一个好选题要同时满足三条：有可验证的 reward（能否程序化判断好坏）、有真实的任务分布（来自你的业务而非公开 benchmark）、有可信的 eval。2026 年的共识是"只有当你拥有可验证奖励、自己的任务分布和可信评测时才值得跑 RL" ([RL-as-a-Service 分析](https://explainx.ai/blog/open-source-rl-as-a-service-post-training-stacks-2026))。候选方向举例：

| 方向 | reward 设计 | 环境 |
|---|---|---|
| 代码生成一次通过率 | 单测通过率 + LLM-as-Judge 加权 | 沙箱执行器 |
| 生成式 UI 的可渲染率/通过率 | DSL/组件树能否编译渲染 + 视觉断言 | 前端渲染沙箱 |
| 多轮 debug agent | 缺陷修复后测试通过 | 仓库容器 + 测试套件 |

### 7.2 交付物清单

- 一个公开 GitHub repo：训练代码 + reward 设计文档 + 实验记录。
- 一篇技术长文：从 reward 设计、数据构造、训练曲线到失败 case 分析的完整复盘。
- 一组对比实验：SFT 冷启动 vs 直接 RL vs SFT+RL，说明各自适用边界。

**验收标准**：项目能被第三方按 README 复现；博客里有你自己踩过的坑和量化结论，而不是官方文档的复述。

---

## 八、资源索引

### 8.1 数据集下载地址

| 数据集 | 用途 | 规模 | 下载方式 |
|---|---|---|---|
| GSM8K (`openai/gsm8k`) | 实战 1 数学入门 | 训练 7473 / 测试 1319 ([verl 文档](https://verl.readthedocs.io/en/v0.4.0/examples/gsm8k_example.html)) | `load_dataset("openai/gsm8k","main")`；国内设 `HF_ENDPOINT=https://hf-mirror.com` |
| MATH | 数学进阶 | 12.5K 竞赛题 | `load_dataset("EleutherAI/hendrycks_math", "algebra")` 等子集 |
| KodCode-V1 | 实战 2 代码 RLVR | 447K 题带单测 ([KodCode 论文](https://arxiv.org/html/2503.02951v1)) | huggingface.co/datasets/KodCode/KodCode-V1 |
| TACO | 代码 RLVR（竞赛向） | 26K 题 | huggingface.co/datasets/BAAI/TACO |
| `PeterJinGo/nq_hotpotqa_train` | 实战 3 搜索 Agent | NQ 79K + HotpotQA 90K ([Agentic RL Lab](https://datawhalechina.github.io/agentic-rl-lab/experiments/search-r1/)) | huggingface.co/datasets/PeterJinGo/nq_hotpotqa_train |
| SWE-bench / SWE-Gym | 实战 3/4 代码 Agent | 数千真实 issue | huggingface.co/datasets/princeton-nlp/SWE-bench |
| 魔搭社区镜像 | 上述数据集的国内镜像 | — | modelscope.cn 搜索同名数据集 |

verl 自带的数据预处理脚本（`examples/data_preprocess/` 下的 gsm8k.py 等）会自动完成下载和 parquet 转换，优先使用 ([Hands-on Modern RL](https://walkinglabs.github.io/hands-on-modern-rl/chapter15_rlhf/verl-ppo-gsm8k))。

### 8.2 框架与文档入口

| 框架 | 定位 | 文档 / 仓库 |
|---|---|---|
| TRL | 入门，GRPOTrainer | huggingface.co/docs/trl |
| verl | 工业级主力，Agent Loop 多轮 | verl.readthedocs.io；github.com/verl-project/verl |
| SkyRL / SkyRL-Agent | 长周期 Agent 任务，模块化全栈 | github.com/NovaSky-AI/SkyRL ([论文](https://arxiv.org/html/2511.16108v1)) |
| OpenRLHF | 代码简洁，agentic 入口易上手 | github.com/OpenRLHF/OpenRLHF |
| AReaL | 全异步 RL，长轨迹 | github.com/inclusionAI/AReaL |
| Agent Lightning | 不重写 agent 控制流，接真实 harness | github.com/microsoft/agent-lightning |
| Miles / slime | SGLang 系，MoE 训练 | github.com/radixark/miles |

选型参考 2026 年 10 月的框架对比：自定义算法和训练数据流选 verl；长轨迹在线交互选 AReaL；训练与环境分层开发选 SkyRL；保留现有 Agent 控制流选 Agent Lightning；快速验证业务 agent 选 ART ([框架对比](https://github.com/runzhliu/aik8s/blob/main/translations/en/ai-k8s/rag-agent/agent-rl-verl-miles-overview.md), [Agent 全栈工程师技术手册](https://ai-ear.cn/cloud-ops/ai-agent/Agent%E5%85%A8%E6%A0%88%E5%B7%A5%E7%A8%8B%E5%B8%88%E6%8A%80%E6%9C%AF%E6%89%8B%E5%86%8C.html))。

### 8.3 模型下载（国内环境）

| 渠道 | 用法 |
|---|---|
| ModelScope（推荐） | `pip install modelscope`，然后 `modelscope download --model Qwen/Qwen2.5-7B-Instruct --local_dir ~/models/qwen2.5-7b`；verl 里设 `VERL_USE_MODELSCOPE=True` 可直接引用 ([verl 文档](https://verl.readthedocs.io/en/v0.4.0/examples/gsm8k_example.html)) |
| HF 镜像站 | `export HF_ENDPOINT=https://hf-mirror.com` 后正常用 `huggingface-cli download` |
| AutoDL 学术加速 | 平台自带 huggingface 加速源，见平台文档 |

模型选择路线：0.5B/1.5B（实战 1）→ Qwen2.5-Coder-7B（实战 2）→ Qwen2.5-7B/32B 或 Qwen3 系列（实战 3–4）。

### 8.4 算力平台与价格（2026 年年中参考）

| 平台 | 4090 时租 | A100 40G 时租 | A100 80G 时租 | 备注 |
|---|---|---|---|---|
| AutoDL | ~1.98–2.19 元 | ~3.45 元 | ~12.8 元 | 镜像生态最丰富、新手友好 ([价格实测](https://www.mornai.cn/news/gpu/mornai-and-autodl-gpu-rent-price-comparison-2026-07/), [算力海对比](https://suanlihai.com/)) |
| 晨涧云 | ~2.09 元 | ~2.94 元 | — | 长租折扣大，3090/A100 档便宜 15–27% ([价格实测](https://www.mornai.cn/news/gpu/mornai-and-autodl-gpu-rent-price-comparison-2026-07/)) |
| 恒源云 / OneThingAI | 1.3–2.6 元 | — | — | 学生/预算敏感向 ([四平台横评](https://juejin.cn/post/7649653231381413897)) |
| UCloud | 包月约 1212 元（4090） | — | — | 日卡 9.9 元，含税含发票 ([4090 场景对比](https://www.wsisp.com/helps/117834.html)) |

租卡纪律：4090 适合实战 1 和一切调试；7B 全参训练上 A100；多卡训练注意 4090 没有 NVLink、多卡效率差，正式训练选 A100 整机 ([GPU 租用指南](https://www.idc10000.net/news/content/7363.html))。价格随市场波动，下单前以平台实时报价为准。

### 8.5 中文学习资料

| 资料 | 用途 | 链接 |
|---|---|---|
| 蘑菇书 EasyRL（第 1/2/4/5/9/10 章） | 第 0 天理论基础 | datawhalechina.github.io/easy-rl ([介绍](https://datawhalechina.github.io/easy-rl/)) |
| Hands-on Modern RL（在线中文书） | 现代 RL 视角 + verl 实战章节 | walkinglabs.github.io/hands-on-modern-rl ([verl 章节](https://walkinglabs.github.io/hands-on-modern-rl/chapter15_rlhf/verl-ppo-gsm8k)) |
| DataWhale agentic-rl-lab | 实战 3 复现教程，含完整代码 | datawhalechina.github.io/agentic-rl-lab ([Search-R1 实验](https://datawhalechina.github.io/agentic-rl-lab/experiments/search-r1/)) |
| 选型地图（PPO→GRPO→DAPO/GSPO） | 算法演进全景 + 十大坑 | gitcode.csdn.net 原文 ([链接](https://gitcode.csdn.net/6a26c1c3662f9a54cb7b5b9f.html)) |
| 2026 面向 LLM 的 RL 方法总结 | RLHF/DPO/GRPO 时代划分 | 腾讯云开发者 ([链接](https://cloud.tencent.com/developer/article/2671456)) |

必读论文：DeepSeekMath（GRPO 出处，arXiv:2402.03300）、DeepSeek-R1（arXiv:2501.12948）、Search-R1（arXiv:2503.19470）、DAPO（2025.03）、GSPO（2025.07）。论文放实战间隙读，每篇只读方法章节和实验设置。

---

## 九、常见坑清单

以下坑按出现频率排序，来自社区 2025–2026 年的实践总结 ([选型地图](https://gitcode.csdn.net/6a26c1c3662f9a54cb7b5b9f.html))：

1. **只看平均 reward，不看方差和失败 case**：RL 对随机种子极敏感，重要结论至少跑 3 个 seed。
2. **奖励函数写错**：agent 优化的是你写下的 reward，不是你心里的目标。奖励函数是 RL 系统中最易出错的环节，上线前必须人工读 50+ 条样本。
3. **退化组污染**：一组回答全对/全错时组内标准差为 0，优势信号消失，需要过滤或加 ε ([选型地图](https://gitcode.csdn.net/6a26c1c3662f9a54cb7b5b9f.html))。
4. **reward hacking**：二元奖励一定会被钻空子（假格式、背答案、输出投机内容），必须有 held-out benchmark + 人工抽检 ([选型地图](https://gitcode.csdn.net/6a26c1c3662f9a54cb7b5b9f.html))。
5. **把 DPO 当 RL 用**：DPO 不做探索，替代不了需要在线采样的场景 ([2026 方法总结](https://cloud.tencent.com/developer/article/2671456))。
6. **环境不可靠却误读为模型退化**：reward 下跌先查工具/沙箱的错误率，再怀疑策略 ([Agentic RL Lab](https://datawhalechina.github.io/agentic-rl-lab/experiments/search-r1/))。
7. **多轮 loss 掩码错误**：把工具返回的 observation 当模型输出训练，轨迹越长污染越重 ([Agentic RL Lab](https://datawhalechina.github.io/agentic-rl-lab/experiments/search-r1/))。
8. **按量计费忘了关机**：租卡平台按小时计费，训练脚本必须支持断点续训，实验间隙及时关机/释放。
9. **在训练机上直接执行模型生成的代码**：必须沙箱隔离。
10. **追新算法而忽视基线**：GRPO 没跑稳之前不要碰 DAPO/GSPO 变体，基线不稳时变体只会让问题更难定位 ([选型地图](https://gitcode.csdn.net/6a26c1c3662f9a54cb7b5b9f.html))。

---

## 十、附录：16 周执行表

| 周 | 主线任务 | 交付物 | 算力 |
|---|---|---|---|
| 第 0 天 | 理论速成（第三章） | A4 笔记：GRPO 伪代码 + 自测题全对 | 无 |
| 1 | TRL 环境 + GSM8K 数据 + 首个 GRPO 训练 | 训练跑通，reward 曲线可见 | 1×4090 |
| 2 | 调参实验（G、β、lr 各扫一组）+ 失败 case 分析 | 实验日志 + 验收 4 条全过 | 1×4090 |
| 3 | verl Docker 环境 + 官方 GSM8K quickstart | verl 跑通，理解配置体系 | 1×4090 |
| 4 | KodCode 数据预处理 + reward 沙箱搭建 | 沙箱可跑单测并返回 reward | 1×4090 |
| 5 | Qwen2.5-Coder-7B 代码 RLVR 首训 | pass@1 提升的训练曲线 | 4×A100 |
| 6 | 调参与架构深挖（权重同步、显存账） | 技术博客 1 篇 | 4×A100 |
| 7 | 实战 2 收尾 + 复盘 | 验收 3 条全过 | — |
| 8 | Search-R1 论文 + DataWhale 复现（数据准备） | 复现环境就绪 | 1×4090 |
| 9 | Search-R1 训练与评测 | Macro EM/格式率对比表 | 1–2×4090 或按需 |
| 10 | verl Agent Loop 文档 + 自定义工具多轮 demo | 多轮 rollout 跑通 | 4×A100 |
| 11 | ReTool recipe 复现或 SWE 类任务启动 | 训练曲线 + 指标监控面板 | 4×A100 |
| 12 | 作品集项目：选题 + reward 设计 + 数据构造 | reward 设计文档 | 1×4090 |
| 13 | 作品集项目：SFT 冷启动 + RL 首训 | 首轮对比实验 | 4×A100 |
| 14 | 作品集项目：迭代（数据/reward/参数） | 实验记录更新 | 4×A100 |
| 15 | 作品集项目：收尾 + 博客长文 | GitHub repo + 长文 | — |
| 16 | 全链路复盘 + 简历/面试素材整理 | 项目 README + 面试问答稿 | — |

**执行纪律**：每周末写 200 字实验日志；理论回填单次不超过 2 小时且必须带着具体问题；每个实战先求"端到端跑完"再求调优；进度落后时优先砍调参轮数，不砍"跑通 + 复盘"环节。
