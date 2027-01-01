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
2026-11-30：--chat 现在同时编码格式化文本，追加打印 `special_token_ids`（当前文本中出现的特殊 token 及其词表 ID）、`chat_token_ids`（完整输入序列）与 `decoded_chat_equal`（保留特殊 token 解码后是否与格式化文本一致）。编码用 add_special_tokens=False。提交最后三个字段，检查每个边界标记 ID 是否出现在序列中，不需要背编号。

生产链路的定位：业务程序构造 messages（Python 中通常为字典列表），通过 HTTP 发送时序列化为 JSON。典型文本 chat 推理服务在 CPU 输入处理层解析请求、按模型模板渲染文本、调用 tokenizer 编码；推理引擎调度 GPU 计算 logits，采样/选择 token ID。服务端输出层解码新增 ID、处理结束标记和可选工具调用，再封装 assistant 响应。聊天客户端通常只提交消息和展示响应，不需要自己知道模型模板。具体服务也可把渲染/编码拆为独立 CPU 服务，或允许预编码 ID 输入，不能把某一种进程布局当作所有厂商实现。

messages → 模板文本 → ID 的操作可由 apply_chat_template(tokenize=True) 合并，不一定暴露 formatted_text 变量；Jinja2 渲染与 tokenizer 编码在逻辑上仍是两步。输出不是把所有输入反转还原：新生成 ID 解码为回答正文，服务端依据协议设置 role=assistant，并可能解析 tool_calls 等结构；不会默认把完整 system/user 输入回显给用户。流式返回时增量解码，网络片段与 token/字符不必一一对应。

本项目目前 tokenizer_demo.py 仅在本机演示模板渲染或编码解码，没有模型推理；eval.py 的 apply_chat_template、tokenizer、model.generate、batch_decode 则分别对应模板、编码、生成、解码阶段。后者的模型生成链路尚待远程 GPU 实测。ID 在模型内经 embedding 层映射为向量，神经网络一次前向主要输出 logits，生成引擎将其转换为概率并选择下一个 ID；不能把 tokenizer 或 JSON 解析算作神经网络内部功能。

依据：[vLLM 架构](https://docs.vllm.ai/en/latest/design/arch_overview/)、[服务端模板](https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/)、[分离输出处理](https://docs.vllm.ai/en/latest/serving/online_serving/derenderer/)、[Transformers tokenizer](https://huggingface.co/docs/transformers/v5.24.1/en/main_classes/tokenizer)。这些是公开实现示例，不代表未知闭源服务的内部细节。

本实验还需要 Jinja2；已加入 tokenizer 依赖组。若在先前编码实验后才更新配置，先运行 `uv sync --locked --group tokenizer`。不需要 PyTorch。未安装 Jinja2 时出现的 ImportError 属于依赖缺失，不说明消息格式或学习者理解有错。

`role` 是消息角色，`content` 是正文。chat template（对话模板）把这些消息组织成模型训练时约定的输入格式，包含角色与边界。它不是模型回答，也不负责生成答案。

```bash
uv run --locked --group tokenizer python 04-实验代码/tokenizer_demo.py --chat --text "2+3等于多少？"
```

`--chat` 是布尔选项，无需另加数值；`--text` 此时作为 user 消息内容。内部先调用 `apply_chat_template(messages, tokenize=False, add_generation_prompt=True)` 得到格式化文本并补入回复起始格式，再编码并解码检查。不会运行模型生成。不同模型格式不同，不应手工照搬。观察正文、user/assistant 角色和边界标记。模板文本已含控制标记，所以再次编码明确使用 add_special_tokens=False，避免重复添加。

### 前置 CPU 小实验：temperature（2.1）
2026-11-30：已新增 `log_probs` 字段，为当前温度下各候选的自然对数概率。它与 `probs` 使用相同候选键；这些不是整个回答的序列 logprob，而是固定上下文下一 token 的 logprob。代码用缩放 logits 减去 log-sum-exp 的稳定形式计算，再仅对显示值保留六位小数。T=1 时观察候选 5/6/句点的概率与 logprob 对应关系；输出与大小关系解释提交后再验收，不以助手代跑为成绩。

代码已提供 `sampling_demo.py`，仅标准库。固定人工 logits 为 log(0.6)、log(0.3)、log(0.1)，固定一个上下文，候选 token 为 `5`、`6`、`.`；每次运行独立重复抽样 1000 次，不生成连续回答、不更新模型参数。这里使用英文句点作为候选，不沿用此前中文句号的 tokenizer ID。

$$
p_j(T)=\frac{\exp(z_j/T)}{\sum_k\exp(z_k/T)},\quad T>0.
$$

T=1 对应原 softmax，T<1 更集中于最大 logit，T>1 更平缓；排序不变。温度是生成时调整分布的参数，不是学习率。随机采样概率严格为正时低概率候选仍可能被抽到。T 趋于 0 的行为与最大值并列情况另按需要说明，不把数值 T=0 直接代入除法；本脚本要求 T>0。

```bash
uv run --locked --group tokenizer python 04-实验代码/sampling_demo.py --temperature 1
uv run --locked --group tokenizer python 04-实验代码/sampling_demo.py --temperature 0.5
```

本脚本无需 tokenizer 组，但在当前持续使用 tokenizer 的环境中，教学命令保留 --group tokenizer，避免 uv 同步时移除这组依赖。提交两组 probs/counts 和一句解释。probs 是本次采样使用的概率，counts 是实际抽到的次数，不要求频率精确相等。只验收固定分布实验，不视为真实模型生成已验收。

## 2.2 环境与预算
### 首轮：零基础 CPU PyTorch
衔接任务（一次更新、梯度累积与 detach 通过后，约5–10分钟）：运行 `--loop`，用相同两条样本和固定优势+1完成10次SGD更新。无新增依赖，仍在本地CPU。

```bash
uv run --locked --group tokenizer --group torch-cpu python ./04-实验代码/torch_basics.py --loop
```

每轮从当前 logits 重算 log_softmax→gather→平均损失，再 zero_grad→backward→step；优化器仅创建一次。step 表示已经完成的更新次数，0是初始状态，10是更新十次后的状态。chosen_probs 的两项分别是第1个上下文候选5、第2个上下文候选6的概率，不是同一分布中的两个候选；不要求它们加起来等于1。优势本来不跟踪梯度，无需额外 detach；打印时的 detach 只作用于日志分支。提交四组日志，并用一句话解释循环为何每轮清梯度。这是固定样本重复优化练习，不重新采样或更新优势，不等同完整on-policy RL或GRPO。

已提供 `--detach`：对比 x=2、coefficient=3x、output=coefficient*x，与将 coefficient.detach() 作为系数后再乘x。每个分支新建x，无step、无跨分支梯度累积。前向值与对x梯度分开看；output是独立教学标量，不是策略损失。

```bash
uv run --locked --group tokenizer --group torch-cpu python 04-实验代码/torch_basics.py --detach
```

detach 返回数值相同、从当前求导关系分离的Tensor；后续计算不沿这个分支回到来源，但其他仍连接的分支可以求导。它不把原Tensor全局关掉梯度，不执行参数更新；共享底层存储，不自动创建永久不变的数据快照，本轮不做原地改动。提交 connected/detached 两组数值和x_grad，解释相同前向数值为什么可以有不同梯度。接口依据：[PyTorch 2.15 detach](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.detach.html)。RL中优势等固定权重若本来就不跟踪梯度，不需要为了形式再detach；来源可微但算法要求视为固定量时才相应截断，具体实现按训练目标核对。

已提供 `--accumulation`，在一次 SGD 更新通过后观察 PyTorch 默认梯度累积：单上下文 logits=[2,1,0]，固定动作索引0、优势+1，每次重新前向生成 loss 再 backward。第1和第2次之间不清梯度，之后执行 zero_grad(set_to_none=True)，再重新求导。全程不 step，logits 不变。单样本没有前轮两样本 mean 的1/2因子，比较本轮内部三次梯度即可。

```bash
uv run --locked --group tokenizer --group torch-cpu python 04-实验代码/torch_basics.py --accumulation
```

提交 grad_after_pass_1/2、grad_after_zero_grad、grad_after_fresh_backward，比较重复求导与清除后重算的结果。不能把不清梯度解释为自动多做了一次参数更新；有意跨微批累积也要管理损失缩放与清除时机，具体微批等价练习后续再做。

2026-12-01：已提供独立 `--step` 演示，保持两行 logits、指定动作0/1与优势+1不变，实际调用 SGD 完成一次更新。不重新采样，不加载模型。流程：创建优化器 → zero_grad 清上轮梯度 → 重新前向与 loss → backward 求导 → step 更新 → 用新 logits 重新计算观察指标。

```bash
uv run --locked --group tokenizer --group torch-cpu python 04-实验代码/torch_basics.py --step
```

优化器为 `torch.optim.SGD([batch_logits], lr=0.1, momentum=0.0, weight_decay=0.0, maximize=False)`，因此这次更新就是 logits_new=logits_old−0.1×loss_gradient。构造 optimizer 不立即更新；zero_grad 清梯度而非重置参数；backward 求导；step 才改变参数。名称 SGD 是随机梯度下降，本例固定两条教学样本来演示接口，不声称本轮真实随机采样。

`torch.no_grad()` 部分仅重算新参数下的概率与同批损失，不记录用于下一次求导的计算链；不得把旧 loss Tensor 的已有值误当更新后的损失。输出 loss_before_step、loss_after_step 是同一人工样本代理损失的对照，不是实际任务期望回报提升的证明。显示六位小数，手算用四位梯度会有微小舍入差异。提交 logits_after_step、probs_before_step、probs_after_step 与前后 loss，说明第1行第1项是否与手算约0.98776对应，不要求重算全部分量。

已提供 `torch_basics.py --backward` 首次自动求导模式：输入两条人工 logits → log_softmax → gather 取指定动作 → 两条优势均固定为 +1 → `loss=-(advantages*chosen_log_probs).mean()` → `loss.backward()` → 查看 `batch_logits.grad`。不执行 optimizer.step，不更新 logits。

两份权重和 logprob 均为 [2,1]，逐样本相乘再平均，不引入广播；梯度中包括该平均的 1/2 因子。`requires_grad=True` 表示记录该浮点 Tensor 参与的可微计算以便求导；`.grad` 在 backward 前为 None，之后保存该叶子 Tensor 的梯度。`loss.item()` 只用于打印标量值，求导仍调用原 loss Tensor。输出中的 grad_fn 表示已记录计算关系，不要求背具体名称。

```bash
uv run --locked --group tokenizer --group torch-cpu python 04-实验代码/torch_basics.py --backward
```

给定前轮 logprob −0.4076 与 −1.4076，损失约 −(−0.4076−1.4076)/2=0.9076；两条优势是教学假定，不是采样计算得到，当前损失为样本代理损失，不是精确期望回报。提交 loss_value、grad_before_backward、grad_after_backward，并判断第1行第0项损失梯度的符号及下一步梯度下降方向。梯度数值与参数更新量分开，不将 backward 当优化器更新。参考：[Autograd 机制](https://docs.pytorch.org/docs/2.15/notes/autograd.html)。

已提供 `torch_basics.py --gather`：先运行 log-softmax，再设置 `target_indices=torch.tensor([[0],[1]])`，调用 `log_probs.gather(dim=-1,index=target_indices)`。每行索引指定该上下文要读取的候选，不是自动选择最大值；结果形状沿索引为 [2,1]。这里假定两上下文分别抽到 '5' 和 '6'，不是脚本现场随机采样。批量索引本轮保持二维，后续再按需要讲 squeeze/unsqueeze，不一次引入。

```bash
uv run --locked --group tokenizer --group torch-cpu python 04-实验代码/torch_basics.py --gather
```

提交 chosen_log_probs、chosen_shape，解释第二个上下文取了哪个候选的 logprob。与前轮 selected_logprob 固定取 [1,2] 区分：新字段 chosen_log_probs 才是本轮每行目标动作的读取结果。

已提供 `torch_basics.py --logprobs`：在 shape/索引通过后，使用两行人工 logits [2,1,0]、[0,1,2]，列仍为 ['5','6','.']。`torch.log_softmax(batch_logits, dim=-1)` 沿最后候选轴逐行计算 logprob；输出形状不变。dim 是轴编号，-1 指最后一轴，本例等价于 dim=1，不能推广为任何张量都等价于1。输入是 logits，输出不是 loss 或概率。此模式使用新人工 logits，与 shape 部分的概率数据独立，不是把此前概率直接当 logits。

```bash
uv run --locked --group tokenizer --group torch-cpu python 04-实验代码/torch_basics.py --logprobs
```

提交新增 log_probs、log_probs_shape、selected_logprob，解释第2行哪个候选最可能。先预测第2行的偏好再运行，不提前给输出数值。之后再按需要引入批量目标索引与 gather，不一次堆叠新接口。

首个 Tensor/设备导入任务通过后，进入 `torch_basics.py`，先学习 shape（各轴长度）和从 0 开始的索引；不要把“用了几层方括号”当作一般维度定义。一维示例 `[10,20]` 的 shape 是 `(2,)`；二维示例 `[[10,20],[30,40]]` 是 `(2,2)`，形状不记录元素的具体值。单个元素选择 x[行索引,列索引]，索引0表示第1项。

```bash
uv run --locked --group tokenizer --group torch-cpu python 04-实验代码/torch_basics.py
```

脚本中两行分别表示两个不同上下文的下一 token 概率，列顺序均为 ['5','6','.']。提交 single_shape、batch_shape 与 batch_probs[1,2]，解释最后一项对应哪个上下文、哪个候选。本轮不计算梯度、不训练；dtype、requires_grad、自动求导按后续使用再讲。参考：[PyTorch Tensor 教程](https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html)。

PyTorch 在应用与硬件之间提供张量计算、神经网络组件与自动求导。常见即时执行（eager）路径可按“应用/模型库 → PyTorch 接口 → 算子与分发器 → CPU/CUDA 等后端的 kernel → 硬件”理解。算子和大量 kernel 属于 PyTorch 内部，部分实现调用外部 BLAS、oneDNN、cuBLAS、cuDNN 等库；不是每一步都经过这些库。CUDA 路径只表示 NVIDIA GPU 示例，不涵盖所有加速器。Autograd 根据记录的计算关系组织反向计算，优化器再使用梯度更新参数，不能把二者职责混为一谈。torch.compile 等编译路径暂后置，不把该简图当完整实现架构。

术语：operator（算子）是加法、矩阵乘法等计算操作；kernel 是该算子在特定后端的具体实现，这里的 kernel 不是操作系统内核。当前不要求掌握底层实现或手写算子。依据：[自动求导机制](https://docs.pytorch.org/docs/2.15/notes/autograd.html)、[后端文档](https://docs.pytorch.org/docs/2.15/backends.html)。

学习者确认未用过 PyTorch；先准备 CPU 环境并认识 Tensor，再分轮学习自动求导。Tensor 是数值容器，例如三项概率列表 `[0.6, 0.3, 0.1]` 可通过 `torch.tensor(...)` 转为一维张量；并不是 Tensor 都代表概率。环境命令见 [CPU 环境](../02-参考资料/02-环境与数据/02-TRL环境.md)。当前仅验收导入、创建张量和 CPU 设备，不要求提前理解 backward。2.1 的张量 logprob 实践在此衔接，真实模型生成与方法选择仍需后补验收。

先和助手确认 Python/PyTorch 基础、卡型、可用时长与预算，不默认租四卡。安装见 `../02-参考资料/02-环境与数据/02-TRL环境.md`。主线使用项目 Python 脚本，不同时切换另一套训练入口、数据格式和奖励接口；脚本本身也通过命令行运行。模型示例沿用 Qwen2.5-0.5B-Instruct，是否适合取决于实测信号，不按参数量断言能力。

训练前补齐 PyTorch 最小基础，CPU 即可，每项单独指导：
1. 用三个 requires_grad=True 的 logits 计算 log_softmax，构造一个单样本损失，调用 backward；对照第 0 章手算梯度，分清梯度上升与最小化负目标。
2. 查看 tensor shape、grad 与 detach，解释冻结旧概率和可训练新概率的区别；明确奖励当作反馈，不通过规则打分函数求导。
3. 完成 zero_grad→backward→optimizer.step，比较更新前后的参数与概率；演示梯度累积，避免把 batch size、梯度累积次数和更新步数混为一谈。
通过：能解释数据、损失、梯度、优化器各自的角色，完成一次小张量更新。此时不要求从零写语言模型或训练框架。

## 2.3 准备数据与奖励检查
本节背景：后续RL训练要对模型生成的回答打分，再由分数计算优势、构造策略损失并更新参数。评分若没有反映任务目标，训练就可能优化错误的行为。因此先检查评分代码，再使用GPU训练。当前只检查评分与准备数据，不生成模型回答、不计算梯度、不更新参数。

先分清两个已有脚本：`rewards.py` 实现“从回答提取数字、比对标准答案、计算奖励”；直接运行它会打印四条固定示例的结果。`test_rewards.py` 是检查前者的测试脚本：作者预先写好输入和期望结果，调用函数计算实际结果，再比较两者是否一致。两个脚本里的回答都由人预先编写，标准答案与测试期望也由人指定，并非模型现场生成。

一条完整例子：假定问题为“48+24是多少？”，标准答案为字符串`72`，完整回答为字符串`答案是72`。提取器得到字符串`72`；答案比较函数判断与标准答案匹配；正确性奖励为1，因没有####格式奖励为0，默认组合奖励为1。这些是评分程序的返回值。测试若再检查该例，就将实际返回值与作者事先写好的期望值比较，比较通过才显示PASS。预期检查结果与标准答案是不同用途的值。

第一轮（约5–10分钟）：先运行已有奖励示例，观察回答文本如何被提取和评分。这里只处理四条预写文本，不加载语言模型。标准答案依次为72、72、1234、5；前两条分别包含####标记和自然语言“答案是72”。本项目的数据要求最后把答案写在####后，属于项目输出格式约定。

```bash
uv run --locked --group tokenizer --group torch-cpu python ./04-实验代码/rewards.py
```

观察四行：提取结果、对错奖励、格式奖励、组合奖励。正确性匹配给1，否则0；检测到####后跟数字给格式奖励0.2，否则0；默认组合奖励为两者相加。提交四行输出及前两条同为正确答案而组合分不同的原因。理解通过后再分轮处理奖励边界、已有测试和数据拆分，不能因示例跑通宣称验证器全面可靠。

第二轮（约3–5分钟）：在四条示例通过后，检查答案提取器。当前 extract_final_number 依次尝试最后一个####数字、最后一个boxed数字，均不存在时取文本最后一个数字；无数字返回None。给定标准答案72、回答“答案是72，我检查了2次。”，先预测提取结果和正确性奖励，并判断是否准确反映该回答的数学答案。先等待预测，再用代码验证；程序按既定规则执行不代表规则总能可靠识别答案。后续例题须分别标明问题、标准答案、模型完整回答；多行回答的代码块明确注明所有行属于同一条回答，不依赖版面暗示输入范围。

第三轮（已有示例与边界讲清后）：运行测试脚本，核对输入、预期检查结果和实际检查结果。PASS的比较对象是后两者，不是提取答案与标准答案；例如比较72与73的函数应返回False，预期也是False，因此测试PASS。新的日志逐项显示输入、预期与实际；列表按位置对应，字符串中的`\n`表示同一条回答内部换行。`None`表示未提取到答案，True/False表示布尔判断，数值列表用于奖励；“是否抛出ValueError”的True表示测试捕获到了预期异常，并非奖励值。可选严格格式函数被测试不表示训练正在启用它。

测试的范围：已有案例通过仅说明这些输入的计算符合预期，不证明所有回答均能准确评价。当前兜底取最后数字仍会把“答案是72，我检查了2次。”里的2当作答案；测试通过后仍须在真实生成结果中人工核对。这一轮不要求背诵测试框架或反复答PASS含义题。

第四轮：准备加法数据（约5–10分钟，本地CPU）。运行已有prepare_arithmetic.py，输入是命令行参数，问题与标准答案都由程序生成，不下载数据、不调用模型或训练。--max-number 40指两个操作数分别取0到40（含边界），不是答案上限；--out指定生成目录；默认train/eval/test分别500/100/100条。采用固定seed便于复现，但本轮不要求掌握随机种子实现。

train.jsonl用于训练，eval.jsonl是开发中用来比较与调整的验证集，test.jsonl留到方案确定后做最终测试，避免反复调参影响最终评价。JSONL表示每一行是一条JSON记录。本项目每条包含prompt消息列表与ground_truth标准答案字符串；例如演示记录（不是实际文件首行）为`{"prompt": [{"role": "user", "content": "计算 2 + 3。最后把答案写在 #### 后面。"}], "ground_truth": "5"}`。标准答案供后续评分，不是当前模型生成结果。manifest.json保存生成参数，帮助复现。

在项目根目录Git Bash执行下方prepare_arithmetic命令。正常三行输出为train: 500、eval: 100、test: 100，表示记录条数而非分数；随后用VSCode打开生成的train.jsonl，提交三行输出与文件第一行原样内容。该目录重跑会覆盖同名生成文件，需保留既有数据时换--out目录。同一无序操作数对不跨拆分，仍属同一加法分布，不宣称复杂推理泛化已验证。

第五轮：训练入口的基础数据检查（约3–5分钟）。先把生成记录接回RL流程：prompt问题发给模型生成回答，ground_truth留给评分函数；示例17+29的标准答案46，人工假设回答####46获正确性奖励1、####47获0。这两个回答只是讲解示例，不是本次模型生成。

运行train_grpo.py的--dry-run会读train.jsonl，检查基础字段、消息结构和部分脚本参数，再退出。--model在此路径只显示名字，不下载或加载模型，不代表最终选型；--max-steps 5只设置展示的计划训练步数，dry-run实际更新0步。输出的数据条数/首条prompt/首条答案来自刚生成的文件，模型名称/组大小/批大小/步数来自命令选项或默认值，未实际执行生成和训练。组大小和批大小后续结合采样再详讲，本轮无需修改。提交数据检查到最后说明的输出。

这一检查不调用评分函数，不重新计算全部加法答案，不验证拆分不重叠，也不导入或验证TRL/GPU配置；因此通过不等于模型可训练，或整份数据语义已验证。具体代码中的检查范围与训练前验收要分开。

工程用途与名字边界：dry-run通常用于在正式执行前做预演/检查，具体执行范围由项目实现决定，不统一等于不更新参数或只跑一轮。本项目读取数据并检查基础结构后return，完全不进入模型计算。例如prompt误写成字符串时，可先在本地发现并修复再租卡；将17+29的标准答案误填成47仍可能通过当前检查，因为代码没有验证算术。

| 检查方式 | 实际执行范围 | 参数是否更新 |
|---|---|---|
| 本项目 --dry-run | 数据与部分脚本参数检查，不加载模型 | 否 |
| 仅前向的检查方案（说明概念，当前未提供独立模式） | 加载模型并计算输出/损失，可发现部分形状或显存问题 | 若无更新操作则否，且不能覆盖反传问题 |
| 少量完整训练的短跑/冒烟测试 | 生成、奖励、损失、反传、优化器更新等真实链路 | 通常会更新；本课程2.6的5步短跑会更新 |

真实框架例子：[Lightning fast_dev_run](https://lightning.ai/docs/pytorch/stable/core-api/trainer#fast_dev_run)可在fit时只跑一个训练批次和一个验证批次后退出，用于调试，不是本项目--dry-run的统一定义。[Transformers max_steps](https://huggingface.co/docs/transformers/main_classes/trainer)限制训练步数；开启正常训练并设置5步仍是实际训练。batch是数据批次，optimizer step是一次参数更新，epoch是遍历训练集一遍；梯度累积时多个batch才进行一次更新，不把含糊的“1轮”当成三者同义词。本轮无需安装这些框架或重复运行。

命令汇总（按上述轮次逐条布置，不同时执行全部步骤）：

```bash
uv run --locked --group tokenizer --group torch-cpu python ./04-实验代码/test_rewards.py
uv run --locked --group tokenizer --group torch-cpu python ./04-实验代码/prepare_arithmetic.py --out ./06-实验产物/01-数据/arithmetic --max-number 40
uv run --locked --group tokenizer --group torch-cpu python ./04-实验代码/train_grpo.py --model Qwen/Qwen2.5-0.5B-Instruct --data ./06-实验产物/01-数据/arithmetic --max-steps 5 --dry-run
```
三个 split 的无序操作数对不重叠，但来自相同加法任务分布；这不是复杂推理泛化评测。eval 是验证集，test 暂不使用。

数据准备和基础检查提交后，用一个问题验收拆分用途（无需重跑）：根据正确率调整学习率，应看eval还是test，为什么？前置说明：eval用于开发中比较模型和调整设置，test保留在方案确定后的最终评估；即便不对test做反向传播，反复根据test成绩挑选方案也会间接适配它。回答后再判断是否进入2.4，不以运行成功代替该理解证据。训练计数术语按需复习见 [术语表](../02-参考资料/01-基础理论/05-术语表.md#训练次数数据批次与-rl-交互)，不额外设置重复手算关卡。

## 2.4 采样和判分（必须先做）

2026-12-04规则迁移：当前eval默认v2；之前已保存的结果为v1。先按[奖励设计](../02-参考资料/01-基础理论/03-奖励设计.md)对原回答离线重评分，生成新的对照文件，不能把规则变更带来的分数差叫模型提升。v2区分数学内容与严格格式，无法可靠提取的表达标记None而不是猜数字。完成32×4与100题基线的同口径重评分后再推进2.5；不重复生成，只修评价。

评估分层（2026-12-04澄清）：8题只叫小样本链路检查，不能作为正式效果结论。检查无异常后，在完整eval100题上记录正式贪心基线，训练后用同一100题及相同生成设置比较。命令为`bash ./04-实验代码/remote.sh eval --data 06-实验产物/01-数据/arithmetic --limit 0 --batch-size 1 --max-new-tokens 128 --out 06-实验产物/03-结果/base-greedy-eval100.jsonl`；limit0表示当前所选划分全部题目，不包括train/test。2.7对应使用新输出after-greedy-eval100.jsonl。8题结果仍保留用于排错，不替代100题对照。

生产评估可分小样本回归、固定代表性验证集、发布评估与线上监控，是否全量取决于成本和数据覆盖，不存在一律取8题的惯例。子集应预先固定、具有代表性，关键类别单独报告；训练前后相同题与设置，不能挑有利样本。即使完整eval100也只是当前加法分布的100题，不代表全部业务场景，1题为1个百分点仍有抽样不确定性。最终test100只在方案确定后做同口径比较，不提前用于选参数。[HF评估考虑](https://huggingface.co/docs/evaluate/considerations)。

### 首轮：本地权重的单条生成（约5–10分钟）

已提供 [generate_demo.py](../04-实验代码/generate_demo.py)。输入是本地模型目录和一条问题，参数是已下载的模型权重；消息经对话模板和tokenizer转为ID，模型在GPU上输出logits，贪心解码每步选择概率最大的token，再将新生成ID解码为回答。此轮不随机采样、不判分、不更新模型参数；后续由eval.py做数据集评估。权重下载与最小GPU运算已有用户证据，本脚本生成仍待用户提交。

远程Linux终端工作目录为`/root/EasyRL`，使用已安装的GPU环境：

```bash
cd /root/EasyRL
bash ./04-实验代码/remote.sh generate
```

先按[远程环境入口](../02-参考资料/02-环境与数据/02-TRL环境.md#远程linux统一入口)初始化用户配置并确认环境。入口自动读取缓存路径和模型revision，检查Python3.12后直接调用.venv解释器，绝不运行uv同步或自动重建环境。`--text`默认问题为“计算17+29，最后把答案写在####后面”，可追加命令选项修改。`--max-new-tokens`默认128，是新生成token的数量上限。底层generate_demo.py的`--model`接收本地目录；加载设置local_files_only=True。

提交device、input_token_count、generated_token_count和answer。device应为CUDA设备，模型加载和文本生成成功是本轮链路通过标准；算术正确性、格式合规和是否截断另行评价，不能以本例通过替代数据集评测。首次运行可能出现编译或生成配置警告，需结合完整日志判断，不把警告一律判为失败。
本节先运行未经过本项目RL训练的初始模型，建立训练前基线，检查回答原文、提取结果和奖励是否对应，并判断组内是否存在有用的奖励差异。数据检查通过不代表模型一定需要或能够从当前任务获得RL提升。

首轮先确认远程候选环境：延续已知单卡3090/4090选择，查看候选实例的GPU型号、显存与Linux镜像名称/版本。镜像是平台提供的预装系统与软件模板，可先看适配该GPU的PyTorch镜像；不确定时提交可选列表，由导师核对。暂不要求开机，服务商名称可补充但不作为通用指导的硬性前置。收到实际条件后再给依赖和运行步骤，以下评测命令须待模型与GPU环境验证后适配为uv入口，不在当前Windows CPU环境提前运行。原模型生成和基线结果在收到输出前保持待验证。

```bash
bash ./04-实验代码/remote.sh validate --data 06-实验产物/01-数据/arithmetic --arithmetic
bash ./04-实验代码/remote.sh eval --data 06-实验产物/01-数据/arithmetic --limit 8 --batch-size 1 --max-new-tokens 128 --out 06-实验产物/03-结果/base-greedy-8.jsonl
```
第一条只审查数据，第二条才运行8题GPU贪心基线，两项分轮提交。若远程没有本地生成的数据，先用remote.sh data生成到新目录，不覆盖已评测数据。8题先验证链路与阅读完整回答，不估计总体性能。之后使用固定32题、samples=4、batch-size=1、temperature=1、top-p=1、top-k=0做采样诊断，并指定新--out；每题4条回答与标准答案逐一对应，记录正确率/格式率/同分组率/未检测到EOS比例。读全部候选，不能把投票分与贪心分直接比较。近乎全错先检查提取、截断和题目；近乎全对再提高难度，不为曲线强行训练。模型内置generation_config有时默认top_k=20，当前程序显式覆盖为0，避免口头声称全分布采样却实际截断分布。

## 2.5 串起 GRPO 的一次更新

### 流程与标准公式对照

对象层级必须一起阅读：一个问题$q$对应一组$G$条回答；第$i$条回答$o_i$由多个token $o_{i,t}$组成。下标$i$标识回答，$t$标识该回答内的位置。以下仍以结果奖励、token级概率比的GRPO形式为范围。

| 操作/量 | 对象与范围 | 单个问题下的数据形态 |
|---|---|---|
| 生成 | 一次问题的一组回答；生成内部逐token采样 | $G$条变长序列 |
| 奖励$r_i$ | 每条完整回答评分一次 | $G$个标量 |
| 均值、标准差 | 同题回答组内的$G$个奖励 | 每组各一个标量 |
| 优势$\hat A_i$ | 每条回答一个，依赖本组奖励 | $G$个标量 |
| 条件log probability与ratio | 每条回答的每个有效token | 每个位置一个标量 |
| clip与策略损失 | 每个token，配本条回答的优势 | 每个位置一个标量 |
| 完整分布KL | 每个token位置的上下文下，比较两个词表分布 | 每个位置一个KL标量 |
| mask及回答内平均 | 选有效token，聚合为回答损失$L_i$ | $G$个标量 |
| 组/批聚合 | 聚合回答损失；多个问题再依约定聚合 | 一个总损失标量 |
| backward/step | 总损失对共享模型参数求导并更新 | 一套模型参数，不是每token一个模型 |

若将同题回答补齐到共同长度$T$，奖励/优势形状为$[G]$，所选token的log probability、ratio、mask和token损失为$[G,T]$，回答损失为$[G]$，总损失为标量。概念上的每位置词表logits形状为$[G,T,V]$，与已经选出回答token后的$[G,T]$不同；实现未必同时物化所有中间张量。prompt也可包含在模型输入中，但本表$T$仅表示补齐后的回答区间。

把回答级优势用于token损失，可记$\hat A_{i,t}:=\hat A_i$（只对有效位置）。这是广播使用，既不是将奖励除以token数量分发，也不是单独评判每个token对错。各token的上下文、概率比、裁剪状态和参数导数仍可不同，因此共享一个优势不等于梯度相同、概率变化幅度相同，或能保证每个token概率都上升/下降。结果奖励的局部归因能力有限，不能仅凭最终错答确定哪个中间token有错。

本段使用token级$\rho_{i,t}$，不能换成整条回答概率比$\prod_t\rho_{i,t}$再逐token裁剪而认为算法不变。完整KL定义比较的是每个上下文下的两个词表分布，不是对单个已选token的标量概率直接算出完整KL。

回答长度平均与优势广播也不是同一操作：先把$\hat A_i$用于各有效token的目标，再对token损失除以$N_i$求回答平均。若$\beta=0$，完整梯度可写为$\nabla_\theta L=-(1/G)\sum_i(1/N_i)\sum_t m_{i,t}\nabla_\theta S_{i,t}$；所有位置的贡献汇入同一模型参数梯度。

本段采用单个问题、结果奖励、组内标准化、token级概率比和按回答先平均再按组平均的GRPO形式，对应候选配置loss_type=grpo、scale_rewards=group。不是所有GRPO变体的统一聚合方式；训练依赖仍待锁定与实测。参考：[TRL官方文档](https://huggingface.co/docs/trl/grpo_trainer)。

令问题为$q$，同题回答数为$G$，第$i$条回答为$o_i=(o_{i,1},\ldots,o_{i,T_i})$；$h_{i,t}=(q,o_{i,<t})$为生成第$t$个token前的上下文。$\theta$是当前网络参数，$\theta_{old}$为本批采样策略参数；参考策略记为$\pi_{ref}$。

采样回答并评分：

$$
o_i\sim\pi_{old}(\cdot\mid q),\qquad r_i=R(q,o_i).
$$

组内相对优势估计（本教程手算采用总体标准差；训练实现的标准差修正须在锁定版本后核对）：

$$
\bar r=\frac1G\sum_i r_i,\quad
s_r=\sqrt{\frac1G\sum_i(r_i-\bar r)^2},\quad
\hat A_i=\frac{r_i-\bar r}{s_r+\delta}.
$$

$\delta>0$是数值稳定小量，与裁剪宽度$\varepsilon$不同。这里是整条回答一个结果奖励，同一回答的有效token复用$\hat A_i$；不是声称每个token的理论优势相同。

保存或计算后固定旧log probability，当前模型对相同回答做可求导前向计算：

$$
\ell^{old}_{i,t}=\log\pi_{old}(o_{i,t}\mid h_{i,t}),\quad
\ell^\theta_{i,t}=\log\pi_\theta(o_{i,t}\mid h_{i,t}),\quad
\rho_{i,t}=\exp(\ell^\theta_{i,t}-\ell^{old}_{i,t}).
$$

固定回答、奖励、优势及旧log probability，不等于固定当前模型的概率。当前log probability保留计算图。

token级裁剪目标：

$$
S_{i,t}=\min\left(\rho_{i,t}\hat A_i,
\operatorname{clip}(\rho_{i,t},1-\varepsilon,1+\varepsilon)\hat A_i\right).
$$

可选KL的数学定义（固定上下文，遍历词表$\mathcal V$）：

$$
K_{i,t}=\sum_{v\in\mathcal V}\pi_\theta(v\mid h_{i,t})
\log\frac{\pi_\theta(v\mid h_{i,t})}{\pi_{ref}(v\mid h_{i,t})}.
$$

实际训练器常用采样KL估计代替完整词表求和；单个已选token的log probability差不等于完整KL。beta0不需要这项。

令$m_{i,t}$为有效回答token掩码，$N_i=\sum_t m_{i,t}>0$，则按回答平均的损失为：

$$
L(\theta)=\frac1G\sum_{i=1}^G\frac1{N_i}
\sum_t m_{i,t}\left[-S_{i,t}+\beta K_{i,t}\right].
$$

prompt/PAD不计入回答损失，有效EOS通常计入；截断丢弃等须按实际配置核对。该聚合先每条回答平均，不能换成全部有效token统一平均后仍声称完全同一损失。

反向传播得到$\nabla_\theta L$；若使用SGD，更新为$\theta_{new}=\theta-\alpha\nabla_\theta L$。zero_grad清累积梯度，backward计算/累积梯度，step按优化器规则更新；AdamW不等于这个简单SGD式，梯度累积时也不要求每个微批清零或step。

贯通手算：G2，奖励1/0，忽略delta则优势+1/-1。第一条两个有效token，概率比1.1/1.3；第二条一个有效token，概率比0.9。epsilon0.2、beta0：第一条S为1.1/1.2，平均损失-1.15；第二条S=-0.9，损失0.9；组损失(-1.15+0.9)/2=-0.125。这些是人工设定的条件概率比，不是GPU实测；仅靠这些概率数值不能得到真实模型每个参数的梯度，还需要网络计算图。

完整流程：旧策略生成同题多个回答→按规则评分并计算组内优势→固定回答token及旧log probability→当前模型对这些固定回答做前向计算，得到可求导的当前log probability→计算概率比、裁剪目标及可选KL→按有效token和回答聚合损失→清梯度、反向传播、优化器更新。重新计算概率不等于重新生成回答。

手算例（不是GPU实测）：固定prompt，简化为两个单token回答，奖励1/0；旧概率均0.5，当前初始独立logits为[0,0]；beta0，epsilon0.2，SGD学习率0.1。忽略标准化分母的小量，优势为+1/-1，初始ratio均1，平均损失0，但不意味着梯度为0：

$$
L=-\frac12\left(\frac{p_1}{0.5}-\frac{p_2}{0.5}\right)=1-2p_1,
\qquad \nabla_z L=(-0.5,0.5).
$$

一次SGD后logits为[0.05,-0.05]，概率约[0.524979,0.475021]。损失的数值与损失的导数不同；不能只凭loss=0判断没有学习。这里直接优化两个logit用于演示，真实语言模型更新网络参数，再由前向计算得到logits。core_math.py中的clipped_surrogate对应单项目标；其main运行的是三个候选的另一个例子，不会直接输出本手算例。当前无需GPU，理解后再进入2.6训练准备。

裁剪数值函数已保存core_math.py的clipped_surrogate，返回待最大化的单项目标，损失取其负值；不代表完整训练器。先算旧/新条件概率之比，再算未裁剪与裁剪两项，取较小者。epsilon0.2不表示概率只许改变0.2，而是比值裁剪区间[0.8,1.2]；不直接截断模型参数。正优势主要限制继续提高概率的激励，负优势主要限制继续降低概率的激励。不能把任意越界都说成无梯度，亦不能由一个token的项推出整个网络梯度为零。
助手给同一道题的四个候选与奖励，逐轮检查判分、组内均值、优势符号和更新方向。回顾 1.6 的全同分情形。
先只理解数据流：生成回答→打分→组内比较→提高相对好的回答概率。old 是采样时的冻结策略，ref 是约束偏移的参考策略；在本节回到 [1.7](01-核心计算.md)，完成训练前概念与小例子；详细实现后期回访。
通过：能解释为何同组需要可比较的信号，为什么不能靠格式分就断言解题能力提高。

## 2.6 短跑和训练

### 五步通过后集中采集 2.6–2.7 的实验结果

已有单卡训练环境、固定模型缓存、加法数据和至少12 GiB项目盘空间后，从项目根目录运行。每轮使用独立名称。先采集2.7需要的基线，接着做2.6训练，再完成2.7后评估和离线比较。

先查[跨机实验索引](../07-实验索引/00-跨机接续.md)。下方 `grpo-01` 是已完成的 AutoDL 历史轮次，复习直接读文件。新训练先把下文所有 `grpo-01` 换成本平台与实例独有的新轮次名。

```bash
bash ./04-实验代码/remote.sh chapter2 --confirm-gpu-run --run grpo-01
```

可在同一轮单独执行各阶段。按顺序给上述命令追加 `--stage before`、`--stage train`、`--stage after`。最后无卡运行 `bash ./04-实验代码/remote.sh chapter2 --run grpo-01 --stage report`。单独执行和整轮执行二选一。完全相同的轮次名沿用已完成阶段，重复整轮命令从首个未完成阶段接续。失败阶段保留在轮次下带时间戳的目录，重试该阶段从头运行。新实验换轮次名。旧版 chapter2-时间戳 和五步短跑目录保留原位。

先预测同分组和混合组的优势差异。此入口复用 train_grpo.py 和 eval.py，从原始模型开始，G=4、累积1、50步、仅正确性奖励。训练前后各对同一验证集100题贪心生成一次，v2评分，最多128个新token。保留测试集至结题。五步链路已有实测，新组合入口需以实际运行结果验收。

查看 `06-实验产物/第2章/grpo-01/`。00-数据保存训练、验证快照与版本摘要。先读2.6-正式训练/模型与日志里的rollouts、gradient_steps和trainer_log，再读2.7-前后评估下01-训练前和02-训练后的回答.jsonl，最后看03-分析的01-指标.md与02-逐题对照.md。至少人工核对10条并解释一次失败，保存数据与命令证据。无卡复习.tar.gz 已按文件内容校验后才打印完成，覆盖日志、配置、训练与验证数据、逐题回答及对照报告，模型和优化器须另存。关机前下载复习包并确认保存位置；保存镜像前检查系统盘空间和镜像覆盖范围。

首轮背景：五步短跑检查训练链路，不证明学习效果。输入是已有train数据、本地固定revision初始模型及v2奖励函数；输出应包含训练日志、参数更新证据与可重载保存结果。先确认生成→评分→loss→反向传播→参数更新→保存重载，再延长训练与评估。

准备状态：pyproject/uv.lock已加入候选train组，TRL1.20.0、datasets5.2.0及既有GPU核心版本已锁定，未改个人PC环境。已核对发布wheel源码字段，但真实Linux导入、GRPOConfig构造和GPU训练仍待用户输出。remote.sh新增sync-train与train-check；真实短跑入口需显式确认，依赖/数据/采样验收通过前不提供复制开跑命令。

实现口径补充：手算与core_math.py采用总体标准差；锁定的TRL1.20.0使用带贝塞尔校正的标准差，分母为G-1（正常有效奖励组），并加1e-4稳定小量。奖励[1,0]时手算标准差0.5，TRL约0.7071，优势约+0.7070/-0.7070。组内比较与正负含义一致，数值缩放不同；这是实现差异，不是学习者算错。本轮不要求重做先前算术。

先确认用户当前远程条件（有卡运行/无卡运行/尚未启动），不为准备工作提前租GPU。已有正常环境优先status/check，不重复sync。由助手先完成训练依赖锁定、版本接口检查、统一入口及既有截断/评分限制处理，再提供已推送版本的操作命令。
进入本节前检查：2.1 的 token/log probability 实验、2.2 的自动求导练习、2.3–2.4 的奖励与基线检查、1.7 的 old/ref、裁剪、KL 和 mask 概念均有提交证据。欠缺哪项先补哪项，不要求提前独立实现整套算法。
当前train_grpo.py是候选实现，dry-run可用；TRL/datasets/PEFT尚未进入训练锁定组，因此真实训练会明确停止。不得按旧requirements.txt临时安装。进入本节后助手须选择兼容当前Python/torch/transformers的TRL版本，提交train组与锁文件，增加remote.sh训练入口并核对GRPOConfig字段；不要求学习者自行猜版本。

首轮配置建议G=4、每卡batch=4、长度128、max-steps=5、格式权重0、beta=0、use_vllm=False，loss_type=grpo、scale_rewards=group明确写出；这只是待实测起点，不承诺24GB必然足够。实际生成批量需按选定TRL版本检查整除关系。短跑检查有限loss/奖励/梯度、采样原文、参数更新、显存峰值、保存再加载；五步不是效果证明。完整保存重载通过后再延长训练，正式对照从同一初始权重开始。LoRA与断点恢复须单独验证，当前不默认启用，尤其不能把adapter目录当独立完整模型。

## 2.7 前后同口径评测
```bash
bash ./04-实验代码/remote.sh eval --data 06-实验产物/01-数据/arithmetic --model 06-实验产物/02-训练/base/final --limit 8 --batch-size 1 --max-new-tokens 128 --out 06-实验产物/03-结果/after-greedy-8.jsonl
```
比较同题、同生成长度、同贪心设置的前后结果。结合正确率、格式率、长度、截断、同分组诊断及至少 10 条完整样本分析。小样本差异只算线索；失败也可通过诊断验收。
本项目的 `--dry-run` 主要检查数据及脚本层参数，不加载模型，也不验证 TRL 配置兼容、GPU 或训练链路。配置与硬件须另做检查，不能把 dry-run 成功当作训练可用。
方案最终确定后才用 `--split test` 评测最终测试；基线也用同一 test 口径，只在结题时一起跑。

交付：环境版本、原模型与最终模型、数据 manifest、完整命令、前后结果、样本、你的解释。通过：能独立复现并解释信号与失败，不以“reward 会动”代替理解。


### 本节补充：评测结果的口径
samples=1 是贪心解码；samples>1 同时报告单条采样准确率与投票准确率。无答案作为一种投票类别计数，平票取最早出现的类别。它不是 pass@k，也不是真正置信度估计。保存全部候选与完整 prompt，不能只读第一条回答解释投票结果。
单条抽样只给方向线索；结论要报告正确题数/总题数、前后相同题目的变化和不同种子结果。LoRA 加载、恢复和 GPU 推理尚待真实环境验证；首次学习使用小样本完成一次保存→重新加载→评测。
