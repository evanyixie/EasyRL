# Python 与 TRL 环境：使用 uv，按需安装
更新：2026-12-03。第 0 章和 1.1–1.6 的标准库练习无需第三方依赖。

## 远程Linux统一入口

远程Python使用已验证的3.12，本地Windows现有3.14保留。根目录.python-version是本地默认，不应让远程命令隐式采用它。远程操作统一从remote.sh进入：运行阶段直接使用.venv/bin/python，不执行uv run；安装阶段显式指定用户配置的Python3.12，使用锁文件和GPU依赖选项。脚本不同操作均自动加载持久化配置，无需每次输入export。

首次在远程/root/EasyRL执行：

```bash
bash ./04-实验代码/remote.sh init
```

此操作仅将仓库remote.env.example复制到`~/.config/easyrl/remote.env`，不覆盖已有文件。需改变路径时编辑此用户文件，不复制多份配置。用户文件与代码/环境在系统盘上，随系统盘镜像保存；数据盘缓存仍需单独迁移。模板指定/root/miniconda3/bin/python，脚本先核对实际版本，不假设路径一定存在。UV_CACHE_DIR、HF_HOME、UV_LINK_MODE、超时、Xet开关及模型revision在此文件维护。代理仅在pull/download操作的子进程按EASYRL_ACCELERATE启用，不写入全局.bashrc、不要求手动开关。

| 命令后缀 | 功能与影响 |
|---|---|
| `sync` | 显式Python3.12同步依赖；已有环境版本错误则停止 |
| `repair` | 明确允许uv重建错误版本.venv；保留数据盘缓存和模型，运行前说明影响 |
| `check` | 检查版本、导入与CUDA；有GPU时做运算，无卡时说明跳过 |
| `generate` | 检查解释器后运行单条本地生成，不同步依赖、不下载模型 |
| `download` | 按配置启用平台加速，下载固定revision模型 |
| `pull` | 按配置启用加速，最多40秒拉取代码；不自动清理工作区或stash |

以上后缀统一加在`bash ./04-实验代码/remote.sh`后。此入口仅覆盖当前已配置的推理实验，不宣称TRL训练栈已配置。执行前版本检查或文件缺失时停止并提交输出，禁止用裸uv run绕过保护。更新模板不自动改用户配置，如新增字段须明确迁移说明。

### 2026-12-03解释器切换事故与修复

助手给出的生成命令未固定Python。用户日志显示Using CPython3.14.8、Removed virtual environment、Creating virtual environment，说明uv按项目默认版本替换了原3.12环境。这是助手操作及教材命令审校失误，不是学习者错误，也不是普通缓存刷新或仅换源导致下载。此前“可能因换源重装”的推测已由实际日志纠正。

影响：原.venv被重建、依赖重新下载；模型缓存位于数据盘，日志未显示被删除。当前3.12环境是否恢复待用户提交，不把历史GPU检查当成事故后的验证。初始化用户配置后明确执行remote.sh repair恢复，再执行remote.sh check；缓存可复用但不保证所有中断文件均可续传。现有镜像不因运行中环境被替换而自动改变，不需删除旧镜像；修复验证前不要用错误环境覆盖镜像。

## 工具与文件
2026-12-03 镜像与学术加速补充：当前依赖已安装、主要库导入通过，暂无GPU时可先关机保存第一版环境镜像，注明GPU运算/模型生成/训练待验证。系统盘中的/root/EasyRL及.venv随镜像保存，/root/autodl-tmp中的模型/uv缓存不保存。官方说明：https://api.autodl.com/docs/image/ 。GitHub/HuggingFace连接慢优先参考平台官方学术加速：https://www.autodl.com/docs/network_turbo/ ，终端执行source /etc/network_turbo，随后在同一终端运行下载命令；不需要时unset http_proxy https_proxy，不默认永久开启，不声称已测速或保证稳定。

2026-12-03 下载源调整：默认PyPI使用清华镜像`https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple/`，PyTorch仍使用专用CPU/cu130索引。锁文件已重新生成，不能只修改配置而沿用旧锁。用户cuBLAS目标文件20MiB范围测速约9.7MiB/s，完整依赖安装仍待确认。远程GitHub连接超时时，通过JupyterLab同时上传pyproject.toml和uv.lock。无卡模式可安装GPU依赖，GPU检查需切回有卡模式；检查通过即可先保存环境镜像，模型缓存位于数据盘、不进入镜像。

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
### 配置完成后的镜像保存（用户要求，2026-12-02）

基础镜像完成依赖配置、GPU检查及首次模型生成验证后，导师须主动提醒保存一份自定义镜像，用于以后新实例恢复。此项是当前学习流程的收尾要求，不是后台定时提醒；保存状态须以用户提交为准。后续训练验证若修改依赖，再提醒更新镜像。

保存前按实际平台核对镜像覆盖范围和费用，不能假设数据盘、模型缓存和训练产物自动包含其中；凭据不固化进镜像。保留镜像名称/版本、软件版本、项目提交及依赖锁，并另行说明数据持久化位置。新实例恢复后仍做一次最小GPU检查，因为宿主驱动和硬件可能改变。

### 用户选定配置与首次检查（2026-12-02）

后续实测磁盘：/为30G系统盘、当前Avail30G；/root/autodl-tmp为50G数据盘、当前Avail50G。uv未安装，git路径/usr/bin/git。计划代码与项目环境放系统盘以便入镜像，较大模型缓存、下载缓存和训练产物放数据盘并单独保存；后续安装后检查实际占用，不能把一次df结果当作永久空间保证。

远程uv首次安装单独成一步，沿用本地已使用的0.13.1：[官方文档](https://docs.astral.sh/uv/getting-started/installation/)支持URL指定版本。下面仅安装工具、设置当前终端PATH、查看版本，不同步项目依赖、不替换镜像PyTorch。逐条执行，某条失败即停止并提交错误。

```bash
curl -LsSf https://astral.sh/uv/0.13.1/install.sh | sh
export PATH="/root/.local/bin:$PATH"
uv --version
```

安装日志与版本待学习者提交；不将官方文档可用当作已在该实例实测。

用户已提交基础镜像实测：RTX4090/24564MiB、驱动595.71.05，Python3.12.3、torch2.12.1+cu130、torch.version.cuda=13.0、CUDA可用且GPU加法成功。此项验证仅覆盖镜像原有解释器和最小CUDA运算，项目uv环境、模型推理及TRL训练仍待分别验证。

终端显示AutoDL容器，后续先用df -h / /root/autodl-tmp核实目录/容量。[AutoDL数据说明](https://www.autodl.com/docs/instance_data/)将/root/autodl-tmp列为普通容器实例的数据盘；[保存镜像说明](https://www.autodl.com/docs/image/)说明镜像保存整个系统盘，因此不能假设数据盘中的环境、代码和模型缓存会随镜像迁移。环境安装位置要兼顾镜像复用与系统盘容量；先检查再确定路径，不盲目把全部文件放系统盘，也不承诺数据盘自动入镜像。当前磁盘使用量及uv/git是否已安装待用户提交。

用户最终配置截图为RTX4090单卡、24GB显存、16CPU核、120GB主机内存、系统盘30GB、数据盘50GB SSD；替代此前3090候选。所选镜像为PyTorch2.12.1/Python3.12/Ubuntu22.04/CUDA13.0，页面驱动595.71.05、CUDA能力栏13.2、报价2.29元/小时。报价和配置来源为用户截图，并非已产生账单或运行验证。实际GPU/显存及宿主驱动以运行输出为准。[PyTorch官方构建](https://pytorch.org/get-started/previous-versions/)包含2.12.1的cu130包，这支持选择该组合进行检查，不代表平台镜像或本项目TRL训练链路已实测。

页面驱动支持CUDA13.2与镜像CUDA13.0并非要求相同的两项安装版本；[NVIDIA向后兼容说明](https://docs.nvidia.com/deploy/cuda-compatibility/latest/why-cuda-compatibility.html)明确新驱动可运行使用较旧CUDA工具包/运行时构建的程序。这里不据版本数字差异要求重装，仍需下面实际CUDA检查。

创建启动后，在远程Linux终端执行以下基础镜像检查。Python命令只是检查镜像已有解释器，不安装项目依赖、不替代后续uv工作流；本轮无需克隆代码或安装包。nvidia-smi看GPU/驱动/显存；torch.version.cuda是torch构建使用的CUDA版本，不要求等于nvidia-smi中驱动支持的最高CUDA版本。最后张量加法确认至少一次实际CUDA计算成功；通过也不等于模型训练已验证。

```bash
nvidia-smi
python - <<'PY'
import sys
import torch
print('Python:', sys.version.split()[0])
print('PyTorch:', torch.__version__)
print('CUDA build:', torch.version.cuda)
print('CUDA available:', torch.cuda.is_available())
x = torch.ones(3, device='cuda')
print('GPU test:', (x + 1).cpu())
PY
```

逐条执行，报错就停止并提交错误，不为镜像声明版本直接重装torch。后续确认数据盘挂载路径，再安置项目、模型缓存和训练产物，避免将Windows的.venv或CPU索引配置直接用于GPU训练。当前远程输出待提交。

### 按库存租卡与费用估算（2026-12-02）

学习者候选为RTX3090/4090/5090或V100，尚未确定平台和实际实例。每小时1–2元为学习者提供的估价，并非本项目核实的实时报价。以30天/月估算：每天2/4/8小时对应月60/120/240计费小时，GPU费用分别60–120、120–240、240–480元；全天开机则720–1440元。存储等费用以及停止实例是否停止GPU计费，以平台规则为准。几百元/月是可接受量级，不是无限支出授权或已确认硬上限；目前没有租卡或花费。

官方标准显存：[3090 24GB](https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3090-3090ti/)、[4090 24GB](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/)、[5090 32GB](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/)、[V100 16/32GB](https://images.nvidia.com/content/technologies/volta/pdf/tesla-volta-v100-datasheet-letter-fnl-web.pdf)。租用实例以实际型号及分配显存为准，不将型号简称等同固定可用显存。

建议优先选能提供已匹配环境的3090/4090/5090，不为等某个型号阻塞CPU数据任务。V100作为备选时需单独核对旧卡兼容性：[PyTorch官方发布说明](https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432) 指出2.15起停止提供CUDA12.6预编译包，覆盖Volta的官方预编译包需使用2.14或更早的适配构建；不代表任意旧版torch与当前训练依赖自动兼容。新卡也须核对驱动和软件组合，版本范围依据[发布矩阵](https://github.com/pytorch/pytorch/blob/main/RELEASE.md)，不能照搬历史Blackwell首发安装命令。此处仅文档核对，所有候选卡的本项目GPU训练均待实测。

先完成2.3本地数据与奖励检查；接近2.4时再租用实例，提交设备信息后确定模型、GPU依赖与锁文件，不复制Windows的CPU环境。

### 已提供的本地 CPU 安装入口
`torch-cpu` 依赖组使用官方 CPU 下载索引，`explicit=true` 限定只有明确绑定的 torch 走该源，其余普通依赖仍来自 PyPI。uv.lock 固定已解析版本，当前 Windows/Python 3.14 对应 torch 2.15.0+cpu；锁解析不等于用户导入与 GPU 链路已成功。当前仅需 torch，不装 torchvision、torchaudio 或 CUDA。

项目根目录 Git Bash 逐条执行，失败时停止：

```bash
uv sync --locked --group tokenizer --group torch-cpu
uv run --locked --group tokenizer --group torch-cpu python -c "import torch; x=torch.tensor([0.6,0.3,0.1]); print('torch:', torch.__version__); print('tensor:', x); print('device:', x.device)"
```

下载体积与时间高于 tokenizer-only 环境，依网速而定。通过标准：提交三行输出，张量值对应三项输入，device 为 cpu。数据 Tensor 创建不训练模型，不加载语言模型权重。后续本地命令带这两组；只同步 tokenizer 组可能移除未选择的 torch-cpu 依赖。

GPU 实验必须重新配置 torch 的源与适用环境：当前 `[tool.uv.sources].torch` 明确绑定 CPU 索引，仅用于本地教学，不能照搬后期待 CUDA 可用。实际远程方案到设备确定后再提供、锁定和实测。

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
