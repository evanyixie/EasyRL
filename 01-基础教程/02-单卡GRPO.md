# 第 2 章：单卡 GRPO
更新：2026-11-24。共 7 节；先通过第 0 章及 1.1、1.2、1.3、1.6；TD/Q-learning 不作前置。每小节一次学习，不要求一天做完。

## 本章引言（约 1 分钟）
语言模型的动作是生成下一个 token，策略来自模型参数和已有上下文。单轮回答包含一串动作，奖励可在回答完成后由规则或评价模型给出。我们先看输入如何变成 token，再看采样、奖励和损失，最后运行小规模 GRPO。加法只是便于核对的入门任务，不是复杂推理能力的证明。CPU 小张量练习和 GPU 模型训练分别验收，不能只凭训练 reward 上升判断掌握或效果。

## 2.1 从按钮到语言模型
本地环境使用 uv 项目工作流，先按 [环境说明](../02-参考资料/02-环境与数据/02-TRL环境.md) 的“2.1 本地 tokenizer 环境”同步并验证。已确认学习者 Python 3.14.3、uv 0.13.1；这里只同步 tokenizer 依赖，不安装 GPU 训练栈。

本节分多个学习时段完成，每轮一个任务。先给整体图：messages→chat template→token IDs→模型 logits→生成回答→奖励→损失→梯度→参数更新。先说明每步输入输出，再拆代码。

| 次序 | 讲解与实验 | 本轮提交/验收 |
|---|---|---|
| 1 | 解释 tokenizer 与 token ID；编码并解码一句话，查看 special tokens | 不把 token 当作固定一个字或一个词；能对应文本和 ID |
| 2 | 解释 role 与 chat template；查看一组 messages 实际送入模型的文本 | 找到用户输入与 assistant 生成起点，避免重复添加特殊标记 |
| 3 | 从词表 logits 到下一 token 的概率；对比贪心与随机采样、解释 temperature | 同一 prompt 多次生成，区分采样变化和模型参数变化 |
| 4 | 用给定 logits 运行 log_softmax、gather，取得目标 token 的 log probability | 对一个 token 手算并核对；用短序列解释因果位置对齐 |
| 5 | 把完整回答奖励与 token 级策略梯度联系起来 | 说明回答级奖励不等于每个 token 都有独立正确标签 |
| 6 | 阅读 [方法选择](../02-参考资料/01-基础理论/06-LLM后训练方法选择.md)，比较提示词、SFT、RL | 对一个小需求说明先试哪种方法及理由，区分规则奖励与奖励模型 |

第 1、2、4 项可以先用 tokenizer 或固定小张量在 CPU 上练习，不要求先租 GPU。第 3 项涉及模型生成，设备在 2.2 确认后回做。助手在对应轮提供适配实际版本的最小代码；此处为任务设计，不表示这些独立脚本已经实现。

### 2.1 首个编码与解码实验（已提供代码）
CPU 环境导入验证成功后，运行：

```bash
uv run --locked --group tokenizer python 04-实验代码/tokenizer_demo.py --text "答案是5。"
```

流程：文本 → tokenizer 编码 → token ID 列表 → 解码 → 对比原文。token ID 是词表中的整数编号，不是奖励、概率或字的 Unicode 编码；同一 ID 的含义依赖具体词表。比如示意词表 `猫→10，狗→20` 中 20 不表示狗比猫更好。

脚本只加载 Qwen2.5-0.5B-Instruct 的 tokenizer 文件，不加载模型权重、不生成答案。首次运行需联网下载，之后可复用缓存。`--text` 是输入文本选项，`--model` 是 tokenizer 仓库名或本地路径。编码显式设置 `add_special_tokens=False`，本轮只观察原始文本；对话格式与特殊 token 后续介绍。

输出 `character_count` 是 Python 字符串长度，`token_count` 是编码后的 ID 数量，两者不保证相等；`decoded_text` 是完整序列解码结果，`round_trip_equal` 检查与输入是否完全相同。对当前示例预期为 True，不宣称所有 tokenizer 对所有输入都严格可逆。引号是 repr 的显示方式，不属于额外生成的文本。

提交六行输出，解释 token_count 是否等于 character_count。先观察再解释，不提前给具体切分与 ID。尚未提供的后续实验仍属于计划。
接口依据：[Transformers 5.24.1 tokenizer](https://huggingface.co/docs/transformers/v5.24.1/en/main_classes/tokenizer)、[Qwen 模型仓库](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)。

### 2.1 对话模板观察（已提供 --chat 模式）
本实验还需要 Jinja2；已加入 tokenizer 依赖组。若在先前编码实验后才更新配置，先运行 `uv sync --locked --group tokenizer`。不需要 PyTorch。未安装 Jinja2 时出现的 ImportError 属于依赖缺失，不说明消息格式或学习者理解有错。

`role` 是消息角色，`content` 是正文。chat template（对话模板）把这些消息组织成模型训练时约定的输入格式，包含角色与边界。它不是模型回答，也不负责生成答案。

```bash
uv run --locked --group tokenizer python 04-实验代码/tokenizer_demo.py --chat --text "2+3等于多少？"
```

`--chat` 是脚本新增的布尔选项，无需另加数值；`--text` 此时作为 user 消息内容。内部调用 `apply_chat_template(messages, tokenize=False, add_generation_prompt=True)`：只显示格式化文本，并在末尾加入模型对应的回复起始格式；不会运行模型生成。不同模型的格式不同，不应手工照搬。观察输出中的正文、user/assistant 角色与边界标记，提交 messages 与 formatted_text 输出，并指出用户问题、准备开始的回答角色。当前未额外执行编码，避免引入重复特殊 token；后续若编码模板文本，仍需 add_special_tokens=False。

## 2.2 环境与预算
先和助手确认 Python/PyTorch 基础、卡型、可用时长与预算，不默认租四卡。安装见 `../02-参考资料/02-环境与数据/02-TRL环境.md`。主线使用项目 Python 脚本，不同时切换另一套训练入口、数据格式和奖励接口；脚本本身也通过命令行运行。模型示例沿用 Qwen2.5-0.5B-Instruct，是否适合取决于实测信号，不按参数量断言能力。

训练前补齐 PyTorch 最小基础，CPU 即可，每项单独指导：
1. 用三个 requires_grad=True 的 logits 计算 log_softmax，构造一个单样本损失，调用 backward；对照第 0 章手算梯度，分清梯度上升与最小化负目标。
2. 查看 tensor shape、grad 与 detach，解释冻结旧概率和可训练新概率的区别；明确奖励当作反馈，不通过规则打分函数求导。
3. 完成 zero_grad→backward→optimizer.step，比较更新前后的参数与概率；演示梯度累积，避免把 batch size、梯度累积次数和更新步数混为一谈。
通过：能解释数据、损失、梯度、优化器各自的角色，完成一次小张量更新。此时不要求从零写语言模型或训练框架。

## 2.3 准备数据与奖励检查
```bash
python 04-实验代码/test_rewards.py
python 04-实验代码/prepare_arithmetic.py --out 06-实验产物/01-数据/arithmetic --max-number 40
python 04-实验代码/train_grpo.py --model Qwen/Qwen2.5-0.5B-Instruct --data 06-实验产物/01-数据/arithmetic --dry-run
```
三个 split 的无序操作数对不重叠，但来自相同加法任务分布；这不是复杂推理泛化评测。eval 是验证集，test 暂不使用。

## 2.4 采样和判分（必须先做）
```bash
python 04-实验代码/eval.py --data 06-实验产物/01-数据/arithmetic --model Qwen/Qwen2.5-0.5B-Instruct --limit 64 --out 06-实验产物/03-结果/base-greedy.jsonl
python 04-实验代码/eval.py --data 06-实验产物/01-数据/arithmetic --model Qwen/Qwen2.5-0.5B-Instruct --limit 32 --samples 4 --out 06-实验产物/03-结果/base-sampled.jsonl
```
第一条是贪心准确率；第二条会输出采样单条正确率、投票正确率和同分组比例，不能把投票分与贪心分直接比较。读全部候选，检查提取器是否误判、是否截断。几乎全错则降难度/检查输出；几乎全对则提高任务难度或迁移 GSM8K，不为让曲线好看强行训练。

## 2.5 串起 GRPO 的一次更新
助手给同一道题的四个候选与奖励，逐轮检查判分、组内均值、优势符号和更新方向。回顾 1.6 的全同分情形。
先只理解数据流：生成回答→打分→组内比较→提高相对好的回答概率。old 是采样时的冻结策略，ref 是约束偏移的参考策略；在本节回到 [1.7](01-核心计算.md)，完成训练前概念与小例子；详细实现后期回访。
通过：能解释为何同组需要可比较的信号，为什么不能靠格式分就断言解题能力提高。

## 2.6 短跑和训练
进入本节前检查：2.1 的 token/log probability 实验、2.2 的自动求导练习、2.3–2.4 的奖励与基线检查、1.7 的 old/ref、裁剪、KL 和 mask 概念均有提交证据。欠缺哪项先补哪项，不要求提前独立实现整套算法。
先预测正确率和格式率的变化。
```bash
python 04-实验代码/train_grpo.py --model Qwen/Qwen2.5-0.5B-Instruct --data 06-实验产物/01-数据/arithmetic --output 06-实验产物/02-训练/smoke --max-steps 5 --format-weight 0
python 04-实验代码/train_grpo.py --model Qwen/Qwen2.5-0.5B-Instruct --data 06-实验产物/01-数据/arithmetic --output 06-实验产物/02-训练/base --max-steps 100 --format-weight 0
```
5 步仅验链路，不证明效果。正式实验从原模型重新开始。100 步是起点，不保证涨分；按耗时和诊断决定是否继续。显存不足先缩长度、批量等，并同时检查组大小整除约束；需要 LoRA 再启用 `--use-lora`。断点恢复用 `--resume-from-checkpoint 06-实验产物/02-训练/base/checkpoint-...`。

## 2.7 前后同口径评测
```bash
python 04-实验代码/eval.py --data 06-实验产物/01-数据/arithmetic --model 06-实验产物/02-训练/base/final --limit 64 --out 06-实验产物/03-结果/after-greedy.jsonl
```
比较同题、同生成长度、同贪心设置的前后结果。结合正确率、格式率、长度、截断、同分组诊断及至少 10 条完整样本分析。小样本差异只算线索；失败也可通过诊断验收。
本项目的 `--dry-run` 主要检查数据及脚本层参数，不加载模型，也不验证 TRL 配置兼容、GPU 或训练链路。配置与硬件须另做检查，不能把 dry-run 成功当作训练可用。
方案最终确定后才用 `--split test` 评测最终测试；基线也用同一 test 口径，只在结题时一起跑。

交付：环境版本、原模型与最终模型、数据 manifest、完整命令、前后结果、样本、你的解释。通过：能独立复现并解释信号与失败，不以“reward 会动”代替理解。


### 本节补充：评测结果的口径
samples=1 是贪心解码；samples>1 同时报告单条采样准确率与投票准确率。无答案作为一种投票类别计数，平票取最早出现的类别。它不是 pass@k，也不是真正置信度估计。保存全部候选与完整 prompt，不能只读第一条回答解释投票结果。
单条抽样只给方向线索；结论要报告正确题数/总题数、前后相同题目的变化和不同种子结果。LoRA 加载、恢复和 GPU 推理尚待真实环境验证；首次学习使用小样本完成一次保存→重新加载→评测。
