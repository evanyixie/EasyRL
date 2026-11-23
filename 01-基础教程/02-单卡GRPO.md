# 第 2 章：单卡 GRPO
更新：2026-11-23。共 7 节；先通过第 0 章与 1.1–1.6。每小节一次学习，不要求一天做完。

## 2.1 从按钮到语言模型
prompt 是任务上下文，生成 token 是动作，回答由多个动作构成，语言模型给出下一 token 的概率。完整回答可以得到可验证奖励，再用于调整策略。
先拿一道加法题和两个候选回答，手工判断奖励，说明“给定标准答案的监督学习”和“按回答得分更新”所用反馈有什么区别。不要把回答级奖励误认为每个 token 都有独立正确标签。
通过：能对应上下文、动作、策略和回答级反馈。采样温度、log 概率在后续实际用到时再展开。

## 2.2 环境与预算
先和助手确认 Python/PyTorch 基础、卡型、可用时长与预算，不默认租四卡。安装见 `../02-参考资料/02-环境与数据/02-TRL环境.md`。只用项目 Python 脚本，不同时走 CLI、另一套数据和奖励接口。模型示例沿用 Qwen2.5-0.5B-Instruct，是否适合取决于实测信号，不按参数量断言能力。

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
先只理解数据流：生成回答→打分→组内比较→提高相对好的回答概率。old 是采样时的冻结策略，ref 是约束偏移的参考策略；实现细节到 1.7 再拆开。
通过：能解释为何同组需要可比较的信号，为什么不能靠格式分就断言解题能力提高。

## 2.6 短跑和训练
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
方案最终确定后才用 `--split test` 评测最终测试；基线也用同一 test 口径，只在结题时一起跑。

交付：环境版本、原模型与最终模型、数据 manifest、完整命令、前后结果、样本、你的解释。通过：能独立复现并解释信号与失败，不以“reward 会动”代替理解。


### 本节补充：评测结果的口径
samples=1 是贪心解码；samples>1 同时报告单条采样准确率与投票准确率。无答案作为一种投票类别计数，平票取最早出现的类别。它不是 pass@k，也不是真正置信度估计。保存全部候选与完整 prompt，不能只读第一条回答解释投票结果。
单条抽样只给方向线索；结论要报告正确题数/总题数、前后相同题目的变化和不同种子结果。LoRA 加载、恢复和 GPU 推理尚待真实环境验证；首次学习使用小样本完成一次保存→重新加载→评测。
