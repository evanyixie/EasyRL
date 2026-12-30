# 远程环境模块

网络策略由各平台 remote.*.defaults 提供，用户 remote.env 可覆盖 Git 的 EASYRL_GIT_HTTP（HTTP/1.1、HTTP/2、default）、EASYRL_GIT_PROTOCOL（0、1、2、default）、EASYRL_GIT_IP（auto、4、6）、EASYRL_GIT_TIMEOUT（秒）。network.sh 统一组装命令。加速脚本与可选模型镜像分别由 EASYRL_ACCELERATION_SCRIPT、EASYRL_MIRROR_URL 指定。已有 HF_ENDPOINT 用于模型下载。新增平台网络差异只改配置。

镜像准备时若 pyvenv.cfg 仅提供 3.12，从运行中的项目解释器获取精确补丁版本，副本验证后写入 .venv/easyrl-python-version。换机断链时读取该记录。缺少精确版本证据时停止并提示核对安装记录。

租卡前核对控制台驱动版本。项目 cu130 要求 Linux R580 或更高，见[NVIDIA 兼容性表](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)。driver.sh 负责驱动预检，支持无卡准备。恒源云 3090 驱动570.211.01实测无法初始化，原4080 SUPER驱动580.178.04实算通过。

| 用途 | 推荐命令 | 兼容旧名称 |
|---|---|---|
| 只读检查环境 | `check-env` | `doctor` |
| 安装训练环境并检查 | `install-env` | `setup` |
| 保存镜像前准备 | `prepare-image` | `image-prepare` |
| 检查镜像路径 | `check-image` | `image-check` |
| 恢复镜像环境 | `restore-env` | `restore` |
| 准备数据、模型和训练配置 | `prepare-training` | `prepare-smoke` |

prepare-image 仅准备文件，实际保存由平台控制台执行。

### 跨实例恢复顺序

旧镜像项目目录先执行 `bash 04-实验代码/remote.sh restore-env`。有解释器直接复用，断链只处理已识别的恒源云路径，从 pyvenv.cfg 读取补丁版本，先找系统盘副本，再尝试 uv 下载。GitHub 超时与本地恢复独立。恢复后核对 GPU、镜像和锁文件快照，再执行 prepare-training 恢复可再生数据与模型。需要接续已有实验时另行恢复 final、日志和结果并核对来源。五步训练独立显式启动。

保存前执行 `bash 04-实验代码/remote.sh prepare-image`。旧恒源云布局复制基础 Python 至系统盘 ~/.local/share/easyrl/image-runtime，保留原 .venv 与配置。先验证副本再发布，跨实例需要 restore-env 补回旧路径。新模板直接使用系统盘基础 Python。临时盘 uv 和模型缓存可重新获取。另行备份训练目录与实验记录。镜像保存后通过新实例恢复实测才登记为迁机通过。旧镜像缺少新命令时，可从本地 Git 仓库上传新版入口和配套 environment 目录，或拉取新提交。

恒源云旧镜像执行 `bash 04-实验代码/remote.sh restore-env`。读取 pyvenv.cfg 中的补丁版本，仅为已知断链补装基础 Python，随后验证训练导入与GPU。新模板解释器在系统盘，旧镜像沿用原路径，恢复后仍需核对模型缓存、数据摘要与独立备份的训练结果。Git 更新独立于此入口。

依赖和GPU验收后，在仓库根目录运行 `bash 04-实验代码/remote.sh prepare-training`，复用已有训练集或首次生成，审计三个划分，按固定版本下载或复用模型，再检查训练配置。对照2.4记录中的摘要后单独启动训练。镜像恢复时先做 check-image。

保存镜像前执行 `bash 04-实验代码/remote.sh check-image`。解析解释器符号链接并核对关键包与配置的文件系统。跨盘时停止并报告，迁机后须验证实际恢复。

统一入口为上级 remote.sh。平台模板在上级 remote*.env.example，实例覆盖保存在用户 remote.env。remote_profiles.sh 负责平台选择、只读检查和准备流程，各平台 defaults 负责挂载与镜像解释器策略，sync.sh 负责显式安装与版本保护。GPU 精度由训练脚本依据当前设备能力选择。

恒源云旧模板指向用户目录 .local/bin/python3.12 时，仅在该路径和项目 .venv 都缺失时自动采用数据盘托管解释器。配置文件保留原值，脚本每次加载时应用此规则。install-env 允许显式安装 Python，随后 uv sync 仅使用已核对的解释器。新平台添加模板和按需的 defaults，参见[环境说明](../../02-参考资料/02-环境与数据/02-TRL环境.md)。
