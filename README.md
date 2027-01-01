# EasyRL

**换电脑或算力平台**：[跨机接续与实验索引](07-实验索引/00-跨机接续.md) · [学习进度](01-学习进度.md)
更新：2027-01-01。
通过实践学习基础 RL 与 LLM 强化学习后训练。

**当前任务：[学习进度](01-学习进度.md)；完整路线：[学习总纲](00-学习总纲.md)；第一课：[策略梯度起步](01-基础教程/00-策略梯度起步.md)。**

## 命名约定
目录和学习文档统一使用“两位编号-中文名称”；同级编号用于排序。课程编号表示学习顺序，参考资料编号表示分类顺序。RL、GRPO、TRL、GSM8K 等技术名称保留通用写法。
README.md、AGENTS.md、requirements.txt、pyproject.toml、uv.lock、.python-version 保留工具约定名称；Python 脚本保留英文标识符，便于导入与执行。其余新增文档遵循编号与中文命名。

Python 环境和依赖统一使用 uv；当前 tokenizer 实验与后续远程 GPU 环境的范围及命令见 [环境说明](02-参考资料/02-环境与数据/02-TRL环境.md)。
远程Linux安装、检查、下载与生成统一使用 [remote.sh](04-实验代码/remote.sh)；持久化配置模板为 [remote.env.example](04-实验代码/remote.env.example)。

## 完整项目结构
```text
EasyRL/
├─ README.md
├─ AGENTS.md
├─ 00-学习总纲.md
├─ 01-学习进度.md
├─ requirements.txt
├─ pyproject.toml
├─ uv.lock
├─ .python-version
├─ 01-基础教程/
│  ├─ 00-策略梯度起步.md
│  ├─ 01-核心计算.md
│  ├─ 02-单卡GRPO.md
│  └─ 03-对照实验.md
├─ 02-参考资料/
│  ├─ 01-基础理论/
│  │  ├─ 01-两小时速览.md
│  │  ├─ 02-GRPO与变体.md
│  │  ├─ 03-奖励设计.md
│  │  ├─ 04-岔路清单.md
│  │  ├─ 05-术语表.md
│  │  └─ 06-LLM后训练方法选择.md
│  ├─ 02-环境与数据/
│  │  ├─ 01-算力与预算.md
│  │  ├─ 02-TRL环境.md
│  │  ├─ 03-verl环境.md
│  │  ├─ 04-国内网络.md
│  │  ├─ 05-数据集清单.md
│  │  └─ 06-GSM8K与格式转换.md
│  ├─ 03-问题排查/
│  │  ├─ 01-症状速查.md
│  │  └─ 02-常见坑.md
│  ├─ 04-拓展资源/
│  │  ├─ 01-论文与课程.md
│  │  ├─ 02-框架对比.md
│  │  ├─ 03-中文资料.md
│  │  └─ 04-来源与口径.md
│  ├─ 05-进阶专题/
│  │  ├─ 01-verl与代码RLVR.md
│  │  ├─ 02-多轮AgentRL.md
│  │  └─ 03-作品集.md
│  └─ 06-历史记录/
│     ├─ 01-16周执行表.md
│     ├─ 02-勘误与合并说明.md
│     ├─ 03-验证记录.md
│     ├─ 04-全面审查.md
│     └─ 05-教材严谨性审校.md
├─ 03-学习记录/
│  ├─ 00-记录说明.md
│  ├─ 01-记录模板.md
│  ├─ 02-第0章第01节.md
│  ├─ 03-第0章第03节.md
│  ├─ 04-第0章第06节.md
│  ├─ 05-第0章复习总结.md
│  ├─ 06-第1章第01节.md
│  ├─ 07-第1章复习总结.md
│  ├─ 08-第1章第02节.md
│  ├─ 09-第1章第03节.md
│  ├─ 10-第1章第06节.md
│  ├─ 11-第2章第01节.md
│  ├─ 12-第2章复习总结.md
│  ├─ 13-第2章第02节.md
│  ├─ 14-第2章第03节.md
│  ├─ 15-第2章第04节.md
│  ├─ 16-第2章第05节.md
│  ├─ 17-第2章第06节.md
│  └─ 18-第2章第07节.md
├─ 04-实验代码/
│  ├─ download_autodl_grpo01.ps1
│  ├─ verify_review.py
│  ├─ bandit.py
│  ├─ core_math.py
│  ├─ delayed_choice.py
│  ├─ eval.py
│  ├─ inspect_results.py
│  ├─ backup_experiments.py
│  ├─ answer_rules.py
│  ├─ rescore_results.py
│  ├─ test_answer_rules.py
│  ├─ generate_demo.py
│  ├─ experiment_io.py
│  ├─ validate_data.py
│  ├─ test_data_audit.py
│  ├─ remote.sh
│  ├─ environment/（平台策略、预检和依赖安装）
│  ├─ remote.env.example
│  ├─ test_remote.py
│  ├─ environment_inventory.py
│  ├─ remote.gpushare.env.example
│  ├─ remote.generic.env.example
│  ├─ test_training.py
│  ├─ training_checks.py
│  ├─ prepare_arithmetic.py
│  ├─ prepare_data.py
│  ├─ rewards.py
│  ├─ sampling_demo.py
│  ├─ test_learning.py
│  ├─ test_rewards.py
│  ├─ tokenizer_demo.py
│  ├─ torch_basics.py
│  └─ train_grpo.py
├─ 05-图片资源/
│  ├─ 00-图片说明.md
│  ├─ 01-强化学习时间线.png
│  ├─ 02-历史学习排期.png
│  └─ 03-历史算力预算.png
├─ 06-实验产物/（按需生成，不提交）
│  ├─ 01-数据/
│  ├─ 02-训练/
│  ├─ 03-结果/
│  ├─ 04-备份/
│  ├─ 05-跨机副本/
│  └─ 第2章/
└─ 07-实验索引/（随 Git 同步）
   ├─ 00-跨机接续.md
   ├─ 01-AutoDL/
   └─ 02-恒源云/
```

## 怎么使用
遇到术语可查 [RL 术语表](02-参考资料/01-基础理论/05-术语表.md)，包含英文、常用中文名称、别名与概念区别。
第 2 章学习 [LLM 后训练方法选择](02-参考资料/01-基础理论/06-LLM后训练方法选择.md)，配合语言模型与 PyTorch 的衔接练习；正式训练前完成核心概念检查，第 3 章用一个新任务项目验收基础独立实践能力。
平时只看学习进度和当前教程。参考资料用到再读；进阶专题在基础验收后选择；历史记录不作为当前课程。学习记录保存我的提交与助手评价，实验产物保存数据、模型和输出，两者分开。

```bash
# 第 0.3 节在项目根目录执行；无需依赖、无需 GPU
python 04-实验代码/bandit.py --baseline none --out 06-实验产物/03-结果/bandit-none.csv
```

第 2 章已在 [AutoDL 完成一次 50 步训练与前后评估](07-实验索引/01-AutoDL/01-正式训练.md)。各平台的实测范围见实验索引。

本轮审查结论与逐文件处理见 [全面审查记录](02-参考资料/06-历史记录/04-全面审查.md)。课程共 4 章 26 节。首轮只做第 0 章第 0.1 节，在聊天用两三句话描述 RL 交互；第 0.3 节再运行第一个实验。
