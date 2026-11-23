> 2026-11-23 课程重组提示：本页为参考材料，未逐项重新核验。学习顺序以 `../../00-学习总纲.md` 为准；历史版本、价格、固定阈值和算法判断须结合实际环境复核。全同组仅指相对奖励无信号，不代表全部损失零梯度；格式奖励不是解题信号。

# verl 环境：为什么必须用镜像，以及怎么选

> 用途：阶段 4 的环境页。verl 的依赖重、耦合紧，装错一次能花掉半天。
> 版本基准：verl 0.9.x（2026-11-20 查，PyPI 最新 0.9.1）。这个项目版本变化很快，动手前一定对着官方安装文档核一遍。

---

## 一、先看清它的要求

| 项 | 要求 | 备注 |
|---|---|---|
| Python | ≥ 3.10 | uv 工作流实际锁 3.12 |
| CUDA | ≥ 12.8 | 低于这个版本装不上 |
| vLLM | ≥ 0.18.0 | 官方明说旧版 vLLM 已无法配合最新 verl |
| 系统 | Linux | Windows 不支持，uv 流程也是 Linux only |
| 训练后端 | FSDP / FSDP2 或 Megatron | 7B 以下用 FSDP 就够 |
| 推理引擎 | vLLM 或 SGLang | 二选一，不能同时选 |

**不要徒手配环境。** 这条不是保守建议。verl 依赖 apex、transformer-engine、flash-attn、DeepEP 这些原生包，每个都要求 torch 和 CUDA 版本完全对齐，自己编译的成功率很低。

---

## 二、两条官方路线

### 路线 A：uv 工作流（当前推荐）

官方把依赖锁在一个 `uv.lock` 里，用的时候按后端组合装：

```bash
# 装 uv
curl -LsSf https://astral.sh/uv/install.sh | sh

git clone https://github.com/verl-project/verl && cd verl

# 首次运行会自动构建 .venv，之后复用
uv run --frozen --extra vllm --extra fsdp python3 -c "import verl; print(verl.__version__)"
```

要点：

- **没有安装步骤。** `uv run` 第一次会按锁文件建好虚拟环境，之后直接用同一个命令。
- **一次只用一套组合。** 同一次任务里别来回换 extra，否则每次都会重装 torch。
- **官方镜像**：`verlai/verl:uv.cu130.dev5`，里面已经烤好包缓存，首次 `uv run` 可以离线建环境。

镜像要求 cu130 / torch 2.13 / Python 3.12 / Linux x86_64 或 aarch64。条件不符会报 `No solution found`。

### 路线 B：stable 镜像（省事）

镜像 tag 按「推理引擎＋训练栈」组织，比如 `verlai/verl:vllm011.latest`、`verlai/verl:sgl055.latest`。

```bash
docker create --runtime=nvidia --gpus all --net=host --shm-size="10g" \
  --cap-add=SYS_ADMIN -v .:/workspace/verl --name verl \
  verlai/verl:vllm011.latest sleep infinity
docker start verl && docker exec -it verl bash

# 镜像里依赖已经齐了，只装 verl 本体
git clone https://github.com/verl-project/verl && cd verl
pip3 install --no-deps -e .
```

`--shm-size` 不能省。默认共享内存太小，多进程数据加载会直接崩。

### 路线 C：pip（不推荐，除非你有明确理由）

```bash
git clone https://github.com/verl-project/verl && cd verl
pip3 install -e ".[vllm]"
```

只在你需要改 verl 源码、或者官方镜像都不适用时走这条。

---

## 三、AutoDL 上的特殊处理

AutoDL 的容器里通常拿不到 Docker 权限，路线 B 用不了。三个替代方案：

1. 选社区里的 verl 预装镜像，直接开机用。
2. 用路线 A 的 uv 流程。注意 uv 锁的是 cu130 / torch 2.13，先确认机器的 CUDA 驱动够新。
3. 按官方文档从源码装，`pip3 install -e ".[vllm]"`，Python 3.10 以上。

第 2 条最省事，第 1 条最省时间。第 3 条最容易出问题。

---

## 四、装完先验证三件事

```bash
# 1. 版本
python -c "import verl; print(verl.__version__)"

# 2. GPU 可见
nvidia-smi

# 3. 官方数据预处理脚本能跑
python3 examples/data_preprocess/gsm8k.py --local_save_dir ~/06-实验产物/01-数据/gsm8k
```

第三个能跑通，说明依赖链是完整的。数据预处理脚本同时承担两个作用：验证环境和准备第一阶段的数据。

---

## 五、最容易踩的五个坑

**1. 版本组合不对。** verl 和 vLLM 的版本是绑定的，差一个就报错。看官方安装文档里你那个版本对应的组合，不要看二手博客。

**2. 共享内存太小。** 报 `Bus error` 或数据加载卡死，先加 `--shm-size`。

**3. 磁盘写满。** verl 的依赖包很大，加上模型权重，50G 系统盘不够。装完清缓存：`pip cache purge`。

**4. 多卡通信卡住。** 检查 `--net=host` 有没有加，以及机器之间能不能互通。

**5. 拿 CPU 版 torch 去跑。** 装完先跑 `torch.cuda.is_available()`，False 就重新装 torch，别急着往下走。

---

## 六、什么时候才该上 verl

不是越早越好。

**该上的信号**：单卡 TRL 已经跑通，能解释每条曲线的变化；任务从数学换到了代码或工具调用；需要 rollout 和训练分离来提速。

**还不该上的信号**：连 GRPO 的组内优势都说不清；显存不够是因为组大小开太大；只是想试试新框架。

verl 的价值在规模：多卡、长轨迹、多轮交互。单卡小模型上用 verl，配置复杂度远大于收益。

---

## 七、相关文档

- 官方安装文档：<https://verl.readthedocs.io/en/latest/start/install.html>
- 官方仓库：<https://github.com/verl-project/verl>
- 阶段 4 的实验步骤：`../05-进阶专题/01-verl与代码RLVR.md`
- 国内网络配置：`04-国内网络.md`
