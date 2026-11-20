# GSM8K 与格式转换

> 用途：从下载到能喂进框架的完整过程。卡在「奖励一直是 0」时，先从这里查。

---

## 一、这份数据集长什么样

| 项 | 值 |
|---|---|
| HF 路径 | `openai/gsm8k`，配置 `main` |
| 训练集 | 7,473 条 |
| 测试集 | 1,319 条 |
| 许可 | MIT，无门槛，不用申请 |
| 字段 | 只有两个：`question`、`answer` |
| 答案格式 | 推导过程 ＋ 最后一行 `#### 72` |
| 最后更新 | 2026-03-23 |
| 月下载量 | 约 121 万 |

版本号（提交哈希）`740312add88f`。存过旧副本的，建议重新下。

它还有一份 `socratic` 配置，把解法拆成引导性子问题，题量一样。入门用 `main` 就行。

---

## 二、为什么它不能直接喂进框架

这一步是新手最常卡的地方。

GSM8K 只有 `question` 和 `answer` 两个字段。而训练框架要的是：

- TRL 的 GRPO 脚本：需要一个 **`prompt` 列**，格式是对话列表或者纯文本指令。
- verl：需要 parquet 文件，每行有 `prompt`、`reward_model.ground_truth`、`data_source`、`ability`。

所以中间必须做一次转换。三件事：

1. 把 `question` 包成带指令的 prompt
2. 从 `answer` 里提出 `####` 后面的数字，存成标准答案
3. 补上框架需要的元数据字段

---

## 三、转换后的两种格式

### TRL 用的格式

每行是一个字典，至少两个键：

```python
{
    "prompt": [{"role": "user", "content": "Natalia sold clips... 请逐步思考，把最终答案放在 #### 之后"}],
    "ground_truth": "72",          # 自定义列，奖励函数里按名字取
}
```

`prompt` 用对话格式最稳，因为模型是 instruct 版本，训练时走 chat template。用纯文本也能跑，但格式奖励和行为会和推理时不一致。

自定义列（这里是 `ground_truth`）会被原样传给奖励函数，函数签名里写同名参数就能拿到。

### verl 用的格式

parquet 文件，每行四个字段：

```python
{
    "data_source": "gsm8k",
    "prompt": [{"role": "user", "content": "..."}],
    "ability": "math",
    "reward_model": {"style": "rule", "ground_truth": "72"},
    "extra_info": {"split": "train", "index": 0},
}
```

四个是刚需：

| 字段 | 作用 |
|---|---|
| `prompt` | 输入，对话格式 |
| `reward_model.ground_truth` | 标准答案，判分时取 |
| `data_source` | 来源标识，日志按它分组统计 |
| `ability` | 任务类型，数据集混合时用来分流 |

`extra_info` 可选，但调试时有用，能追到具体是哪条原始数据。

---

## 四、用脚本转换

```bash
# 先下载
export HF_ENDPOINT=https://hf-mirror.com
hf download --repo-type dataset openai/gsm8k --local-dir ./data/gsm8k

# 转成 TRL 格式，训练集 1000 条 + 测试集 200 条
python code/prepare_data.py --dataset gsm8k --target trl \
    --out ./data/gsm8k_trl --train-size 1000 --eval-size 200

# 转成 verl 格式
python code/prepare_data.py --dataset gsm8k --target verl \
    --out ./data/gsm8k_verl
```

脚本会做这几件事：

1. 加载原始数据
2. 提取答案：从 `answer` 里找 `####`，取后面的数字，去掉逗号
3. 包 prompt：加一句「逐步思考，把答案放在 #### 之后」
4. 打乱训练集。**这一步不能省**，原始数据前段偏难或偏易，不打乱曲线会显得过于乐观
5. 切出训练和测试，写文件

---

## 五、答案提取要小心的地方

`####` 后面的内容不总是干净的整数。常见的几种：

| 原始写法 | 提取结果 | 处理 |
|---|---|---|
| `#### 72` | `72` | 正常 |
| `#### 1,234` | `1234` | 去掉逗号 |
| `#### 72.0` | `72` | 数字比较时统一转 float 或都当字符串 |
| `#### \$72` | `72` | 去掉货币符号 |

模型输出这边更难。它可能写 `答案是 72`、`#### 72`、`\boxed{72}`，也可能写了两个数字。

实践做法：先找 `####`，找不到再找最后一个数字。比较时统一转成 `float`，容差取 1e-4。这能覆盖 99% 的情况，剩下的靠人工抽检。

`code/rewards.py` 里的 `extract_final_number` 就是这个逻辑，已经处理了上面几种写法。

---

## 六、切多少数据

| 用途 | 条数 | 理由 |
|---|---|---|
| 训练 | 1,000 | 够看到曲线变化，单卡一小时能跑几轮 |
| 训练（认真调参） | 3,000–7,473 | 全量训练，效果更稳，时间更长 |
| 测试（自己划的） | 200 | 每 50 到 100 步测一次，判断有没有真变强 |
| 官方测试集 | 1,319 | 最后验收用，训练中不碰 |

入门用 1,000 条训练 + 200 条自测就够。跑通之后再加量，别一上来就全量，出问题时无法定位。

---

## 七、判断数据有没有问题的三个检查

跑训练之前花两分钟做这三个检查，能省掉几小时排查：

**检查一：随便抽 5 条，看 prompt 和答案对不对得上。**

```bash
python -c "
import json
for i, line in enumerate(open('data/gsm8k_trl/train.jsonl')):
    if i >= 5: break
    print(json.loads(line))
"
```

**检查二：答案列里有没有空值或异常值。**

**检查三：训练集和测试集有没有重叠。** 题目文本完全相同的要去重，否则测试分数虚高。

---

## 八、其他数据集怎么处理

换数据集时，只有两处要改：

1. **答案提取规则。** GSM8K 用 `####`，MATH 用 `\boxed{}`，代码题没有答案而是跑单元测试。
2. **prompt 前缀。** 数学题要求逐步思考，代码题要求写完整函数，措辞会影响模型行为。

`code/prepare_data.py` 里这两处都是可配置的。加新数据集时照着现有的分支加一个就行。
