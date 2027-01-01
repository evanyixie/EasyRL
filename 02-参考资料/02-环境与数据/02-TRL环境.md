# Python与TRL环境：配置、执行和验证
推理与候选训练依赖已锁定；训练组远程安装、导入与GPU运行仍待验证。当前状态以[学习进度](../../01-学习进度.md)为准，历史输出保留于学习记录。

## 文件与职责

| 文件 | 职责 |
|---|---|
| pyproject.toml / uv.lock | 依赖约束与来源 / 解析后的具体版本、文件摘要 |
| .python-version | 本地Windows默认3.14，远程禁止隐式采用 |
| .venv | 当前机器环境，不复制Windows环境到Linux |
| 04-实验代码/remote.sh | 远程入口，检查解释器，运行不触发同步 |
| remote.env.example | 用户配置模板，不自动覆盖已有配置 |
| ~/.config/easyrl/remote.env | Python路径、缓存、超时、下载设置的持久配置 |
| requirements.txt | 历史停用入口，不再提供未锁定依赖列表 |

uv run默认会同步环境，--locked仅禁止修改锁文件，不禁止环境变化。[uv官方说明](https://docs.astral.sh/uv/concepts/projects/sync/)。

## 远程Linux统一入口

### 迁机快速配置

环境模块位于 [environment](../../04-实验代码/environment/README.md)。旧恒源云实例首次创建环境时，入口自动识别缺失的默认解释器并应用数据盘路径。平台切换先执行 check-env，再按需执行 install-env。

Linux x86_64 已有仓库、Git、uv 时，在项目根目录执行以下两条命令，恢复实例已有环境时优先 check-env 和 check，仅在缺依赖时 install-env。

```bash
bash 04-实验代码/remote.sh check-env --platform gpushare
bash 04-实验代码/remote.sh install-env --platform gpushare
```

AutoDL 改用 autodl。通用机器首次使用 generic 并附 --data-dir /实际数据目录 --python /实际Python3.12路径。已有配置直接使用 check-env 或 install-env。新实例无配置时按唯一数据盘目录推断，目录歧义需显式指定。已有配置与指定平台冲突时停止。旧配置缺少恒源云解释器安装目录时先备份用户配置并按模板迁移。项目环境固定在仓库 .venv，缓存按平台放数据盘。模型下载、实验数据与已有权重迁移另行执行。

remote_profiles.sh 复用平台模板和实例配置，check-env 只读展示 Git、uv、解释器、磁盘、缓存路径、驱动和可见GPU。install-env 先做同样检查，通过后按需初始化、同步训练依赖、检查导入与可见GPU运算。无卡状态仅验依赖。换卡沿用环境时直接 check，训练按 PyTorch 的 BF16 支持选择精度，显存容量与实际批量在训练时验收。新平台需添加 remote.平台标识.env.example，可用同名 remote.平台标识.defaults 实现安装策略与挂载要求。旧实例原有环境和用户配置继续复用。

恒源云按控制台选择组合命名，首个登记为 `PyTorch_2.9.1_CUDA_12.8.1`。在仓库根目录运行 `bash 04-实验代码/remote.sh inventory gpushare PyTorch_2.9.1_CUDA_12.8.1`。脚本从名称提取框架版本及 CUDA 版本到 console_selection，image_version 使用组合标识，version_source 标明来源。若平台提供独立镜像修订号，沿用三参数入口另传修订号。驱动支持的 CUDA、解释器实装 torch 以及项目锁定版本分别核对。首台实例系统 Python 3.11.14 导入 torch 失败，镜像实装待查。

首次使用镜像时，在安装前及同步后各执行一次 `bash 04-实验代码/remote.sh inventory gpushare '镜像完整名称' '版本号'`，按实际平台替换标识。入口用镜像 python3 读取基础环境及已有项目解释器的包版本，写入06-实验产物/03-结果。镜像名称和版本由控制台提供。迁移前备份记录。复用时核对平台、镜像名、镜像版本、锁文件摘要和实际安装包；有差异重新验收。新依赖组合须单独验证后再更新锁文件。

### 多平台配置复用

训练代码、uv.lock、模型revision共用；平台模板只维护路径与网络差异。AutoDL用remote.env.example，恒源云用remote.gpushare.env.example，其他Linux平台用remote.generic.env.example。首次读取机器诊断后选择，不能仅凭平台名断言镜像Python与目录始终相同。

初始化入口为remote.sh init --platform autodl、remote.sh init --platform gpushare，或remote.sh init --platform generic --data-dir /实际数据盘/easyrl-cache；需要时加--python /已准备好的/python3.12绝对路径。无选项init保留历史AutoDL兼容行为，新平台始终显式选平台。

模板复制到~/.config/easyrl/remote.env，之后所有入口继续只读这个用户文件，不需要每次选择平台。已有配置不会覆盖，指定不一致平台直接停止；路径修改也不静默迁移数据或.venv。换新实例选择对应模板；若同一用户目录继承了旧平台配置，先检查并备份旧文件，再明确迁移。旧AutoDL配置无平台字段时按历史AutoDL识别。

恒源云默认缓存/hy-tmp/easyrl-cache，禁用AutoDL专属加速；Python预留~/.local/bin/python3.12，须后续实际安装验证，init本身不安装。通用平台必须明确数据目录；--data-dir不证明数据持久性，仍须核对平台存储规则。项目数据与训练输出目前在项目目录，选择仓库位置时也要考虑磁盘容量、镜像范围与迁移备份，不把缓存模板当作全部产物已迁移。

本地入口测试已覆盖平台选择、未知平台拒绝、通用目录要求、已有配置跨平台不覆盖、带空格路径及解释器覆盖；恒源云真实Python安装、依赖、CUDA运算仍待验证。无需重锁依赖或重建已有AutoDL环境。

### PC与远程实例之间同步代码

固定流程：PC修改项目→PC提交并push到GitHub→远程实例pull→核对提交号。Git传输代码、文档和锁文件，不传输被忽略的.venv、模型缓存及实验产物。仅文档或代码更新不需要执行依赖sync。

聊天历史中的成功证据：用户先通过JupyterLab上传过pyproject.toml和uv.lock，以绕过GitHub网络超时；后来明确希望改用拉取代码。用户在远程对这两个上传文件做指定路径stash备份，再使用timeout 40s git -c http.version=HTTP/1.1 pull --ipv4 --ff-only，成功从8dd6b91更新到970aa7d；后续又提交970aa7d到b3de20c、3e9c14f到04a3e8c的拉取输出。stash是当时处理上传文件改动的一次性措施，不应每次例行执行。

已有remote.sh及用户配置时，在远程/root/EasyRL执行：

```bash
cd /root/EasyRL
bash ./04-实验代码/remote.sh pull
```

该入口按用户配置在子进程启用AutoDL加速，并执行40秒超时、HTTP/1.1、IPv4、仅快进的Git拉取，随后打印提交号；不安装依赖。若出现本地改动或分支分叉错误，先保留完整输出再处理，不直接reset/覆盖，也不盲目stash全部文件。老镜像没有入口或配置时再单独处理引导，不假设所有新实例已初始化。

工作目录/root/EasyRL。还没有入口脚本时，一次性使用git命令获取；之后复用remote.sh。先只读检查，再初始化缺失配置：

```bash
bash ./04-实验代码/remote.sh status
bash ./04-实验代码/remote.sh init
```

init复制模板，不覆盖已有文件。Python路径默认/root/miniconda3/bin/python且要求3.12；机器路径不同时编辑用户文件。每次操作自动加载，不重复输入export。代理仅在pull/download的子进程按配置启用，sync关闭继承的代理。用户配置和.venv在系统盘，随镜像保存；数据盘缓存仍需另行迁移。

| 后缀 | 行为 |
|---|---|
| status | 只读代码版本、解释器和配置存在情况 |
| check | 检查导入、CUDA构建；有卡做GPU运算，无卡明确跳过 |
| sync | 仅明确依赖变化时安装；固定Python3.12，错误环境停止 |
| sync-train | 明确增加训练依赖；保留gpu extra和tokenizer，Python3.12不变 |
| train-check | 检查安装版本、数据、模型文件与真实GRPOConfig，无卡可运行 |
| train-smoke | 显式确认后五次优化器更新；要求新的输出目录，待GPU实测 |
| repair --confirm-rebuild | 显式允许uv重建错误.venv；先比较恢复镜像的成本 |
| generate | 本地模型生成，不联网同步；自动保存回答及版本记录 |
| download | 按配置下载固定revision模型 |
| data / validate / eval | 生成数据 / 审计全部划分 / GPU评估；参数见对应脚本 |
| pull | 加速并限时拉取，不自动清理修改或stash |

镜像恢复后优先status→init（如缺配置）→check，通过就直接generate，不为“保险”再次sync。检查失败先定位；没有用户授权不重建。修复验证前不覆盖旧镜像。脚本固定LF换行，运行阶段不调用uv，安装目标固定到本项目.venv；不受继承的UV_PROJECT_ENVIRONMENT影响。

目前保留gpu extra和tokenizer group，由入口管理。为统一语法而重锁/重装不是当前优先项，后续须单独迁移并回归。模板更新不自动改用户文件，如需新增字段要明确迁移步骤。

## 本地CPU环境

仅用于个人PC，不复制到远程。用户已验证Python3.14与uv0.13.1。tokenizer阶段仅安装Jinja2/Transformers，CPU张量阶段加torch-cpu组：

```bash
uv sync --locked --python 3.14 --group tokenizer
uv run --locked --python 3.14 --group tokenizer python 04-实验代码/tokenizer_demo.py --text "答案是5。"
```

旧教程中未指定解释器的本地命令只适用于这个默认环境。CPU张量练习追加--group torch-cpu；本地不提前安装GPU训练栈。

## GPU推理与训练的边界

推理锁定torch2.12.1+cu130、Transformers5.24.1、Accelerate1.16.0。用户曾在3090/4090验证最小运算；之后发生重建事故，恢复状态须重新检查。安装、导入、GPU加法、模型加载、生成、训练分别验收。

候选train组固定TRL1.20.0、datasets5.2.0，并保留torch2.12.1+cu130、Transformers5.24.1、Accelerate1.16.0。只在Linux/Python3.12选择训练包，个人PC不安装该组。已核对PyPI wheel中GRPOConfig字段和processing_class接口，尚未实际导入构造。来源：[TRL1.20.0发布包](https://pypi.org/project/trl/1.20.0/)。

迁移影响：新锁文件不要求重建.venv、修改用户remote.env或重做镜像。确认恢复环境正常后，使用已推送remote.sh的sync-train，显式保留gpu extra、tokenizer并加train组；安装仍可能下载新增包。sync/sync-train采用--inexact，防止推理安装卸载已有训练包；这也意味着不会清理额外手工安装包，train-check仍对关键版本严格检查。不要在本地Windows安装完整栈，不手动pip补包。旧镜像仍可用于推理；验证训练环境后再决定保存新版镜像。

train-check不加载权重、不生成回答，检查数据全部划分的模板加法、跨划分重复、模型文件存在、依赖导入和CPU模式GRPOConfig。通过后仍需GPU检查和采样终止审计。五步候选配置：G4、单卡batch4、累积1、长度128、beta0、格式权重0、loss_type=grpo、scale_rewards=group、token级概率比、num_iterations=1、AdamW。权重以FP32加载，显式按设备选BF16/FP16自动混合精度，避免纯低精度权重下小更新丢失；显存须真实验收。

截断政策：mask_truncated_completions=True，未正常结束的回答不提供策略损失，但这不能消除它对组奖励统计的所有影响。新eval逐条保存EOS标记和生成token IDs，report --no-eos展示原文；历史文件没有这些字段时明确拒绝猜测。之前2/128无EOS的具体记录不能从旧文本精确还原，保留旧证据，训练前需固定配置的新诊断输出，不覆盖旧基线。

产物：rollouts.jsonl保存实际问题/回答/标准答案/v2分数；gradient_steps.jsonl保存每步梯度范数；parameter_probe.json保存三个参数片段变化与显存峰值；trainer_log.json保存训练日志；final保存模型/tokenizer；reload_check.json记录保存重载后的参数片段与tokenizer抽样比较。片段未变化不能证明所有参数未更新，片段相等也不是完整文件等价证明。五步通过后仍需加载新模型做实际生成/评估，不能只凭零loss或参数片段判定训练有效。

v2奖励仍是有限表达覆盖下的可验证答案通过率，未提取不等于数学错误。此定义保持冻结，后续不按验证集继续修正正则；短跑只验链路，不以分数上升声称算术能力提升。

优先无卡下载，有卡后运行短生成。按量实例关机释放GPU，可能无法立即重启；不能为检查而反复关机。系统盘镜像保存环境，数据盘保存模型/产物；同实例更换镜像保留数据盘，换实例需另迁数据。[AutoDL说明](https://www.autodl.com/docs/instance_data/)。

## 解释器事故复盘

迁机/关机前实验备份：remote.sh backup打包Git跟踪的项目代码/文档/锁文件及06-实验产物中的01-数据、03-结果，附代码提交和逐文件SHA256，并回读归档校验。输出在06-实验产物/04-备份，使用JupyterLab下载到个人PC后才算异地保存。不包含.git、虚拟环境、模型缓存、训练检查点或用户配置/凭据；当前未训练，因此尚无训练后权重需要保留。日后产生02-训练下的检查点时必须另做明确备份，不能以此小包代替训练模型保存。新机从Git获取最新代码、镜像恢复环境，再将包内01-数据/03-结果放回项目相同目录；代码快照仅作历史复现，不能盲目覆盖最新代码。系统盘镜像不是完整实验归档，Git忽略实验产物不会替你push这些结果。

2026-12-03助手未固定解释器的uv run选用3.14.8并重建原3.12环境，是命令与配置管理失误，不是学习者错误。先前“可能因换源重装”的猜测被日志纠正。防护测试验证版本不符停止、配置不覆盖和显式修复确认；真实AutoDL恢复待提交。详见[2.4记录](../../03-学习记录/15-第2章第04节.md)。

2027-01-01 恢复补充：第 2 章独立轮次在 `06-实验产物/第2章/`，旧版复习包漏收训练明细。跨电脑时先查[目录与补下载方法](../../07-实验索引/00-跨机接续.md)。助手此前未核实连接信息和路径就提供了失败的通配下载命令，详见[恢复记录](../../03-学习记录/17-第2章第06节.md)。补下载只读已有结果，无需同步依赖或更换镜像。
