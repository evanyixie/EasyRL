# 远程环境模块

保存镜像前执行 `bash 04-实验代码/remote.sh image-check`。解析解释器符号链接并核对关键包与配置的文件系统。跨盘时停止并报告，迁机后须验证实际恢复。

统一入口为上级 remote.sh。平台模板在上级 remote*.env.example，实例覆盖保存在用户 remote.env。remote_profiles.sh 负责平台选择、只读检查和准备流程，各平台 defaults 负责挂载与镜像解释器策略，sync.sh 负责显式安装与版本保护。GPU 精度由训练脚本依据当前设备能力选择。

恒源云旧模板指向用户目录 .local/bin/python3.12 时，仅在该路径和项目 .venv 都缺失时自动采用数据盘托管解释器。配置文件保留原值，脚本每次加载时应用此规则。setup 允许显式安装 Python，随后 uv sync 仅使用已核对的解释器。新平台添加模板和按需的 defaults，参见[环境说明](../../02-参考资料/02-环境与数据/02-TRL环境.md)。
