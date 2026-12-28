# Python与TRL环境：配置、执行和验证
更新：2026-12-03。推理依赖已锁定；真实训练组待2.5后核对。当前状态以[学习进度](../../01-学习进度.md)为准，历史输出保留于学习记录。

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

训练尚无train依赖组，train_grpo.py是候选实现，dry-run可用，真实训练明确停止。2.5后助手负责核对版本、加入训练组与锁文件及入口，再做配置检查、5步短跑、保存重载和评估。不临时pip安装，不宣称默认GRPOTrainer等同原论文全部设置。loss_type、scale_rewards和采样参数已显式声明，实际接口及显存仍待验证。[TRL官方文档](https://huggingface.co/docs/trl/grpo_trainer)。

优先无卡下载，有卡后运行短生成。按量实例关机释放GPU，可能无法立即重启；不能为检查而反复关机。系统盘镜像保存环境，数据盘保存模型/产物；同实例更换镜像保留数据盘，换实例需另迁数据。[AutoDL说明](https://www.autodl.com/docs/instance_data/)。

## 解释器事故复盘

迁机/关机前实验备份：remote.sh backup打包Git跟踪的项目代码/文档/锁文件及06-实验产物中的01-数据、03-结果，附代码提交和逐文件SHA256，并回读归档校验。输出在06-实验产物/04-备份，使用JupyterLab下载到个人PC后才算异地保存。不包含.git、虚拟环境、模型缓存、训练检查点或用户配置/凭据；当前未训练，因此尚无训练后权重需要保留。日后产生02-训练下的检查点时必须另做明确备份，不能以此小包代替训练模型保存。新机从Git获取最新代码、镜像恢复环境，再将包内01-数据/03-结果放回项目相同目录；代码快照仅作历史复现，不能盲目覆盖最新代码。系统盘镜像不是完整实验归档，Git忽略实验产物不会替你push这些结果。

2026-12-03助手未固定解释器的uv run选用3.14.8并重建原3.12环境，是命令与配置管理失误，不是学习者错误。先前“可能因换源重装”的猜测被日志纠正。防护测试验证版本不符停止、配置不覆盖和显式修复确认；真实AutoDL恢复待提交。详见[2.4记录](../../03-学习记录/15-第2章第04节.md)。
