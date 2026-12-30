#!/usr/bin/env bash
# 远程Linux入口：持久化配置、检查版本、显式安装；实验运行不触发uv同步。
set -euo pipefail
task_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd -- "$task_dir/.." && pwd)"
config_file="${XDG_CONFIG_HOME:-$HOME/.config}/easyrl/remote.env"
action="${1:-help}"
if (($#)); then shift; fi
# 历史镜像及旧教程命令在入口统一映射。
case "$action" in
    doctor) action=check-env ;;
    setup) action=install-env ;;
    image-prepare) action=prepare-image ;;
    image-check) action=check-image ;;
    restore) action=restore-env ;;
    prepare-smoke) action=prepare-training ;;
esac
cd -- "$project_dir"
source "$task_dir/environment/driver.sh"
case "$action" in
    restore-env|install-env|train-smoke) check_driver ;;
esac
if [[ "$action" == restore-env || "$action" == prepare-image ]]; then
    source "$task_dir/environment/restore.sh"
    exit 0
fi

if [[ "$action" == check-env || "$action" == install-env ]]; then
    source "$task_dir/environment/remote_profiles.sh"
    prepare_remote "$@"
    exit 0
fi
if [[ "$action" == inventory ]]; then
    if [[ -z "${2:-}" || ! ( ( $# == 3 && -n "$3" ) || ( $# == 2 && "$1" == gpushare ) ) ]]; then
        echo 'inventory 平台标识 镜像名称 镜像版本' >&2
        exit 2
    fi
    source "$task_dir/environment/remote_profiles.sh"
    platform_template "$1" >/dev/null
    exec python3 "$task_dir/environment_inventory.py" "$@"
fi
if [[ "$action" == help ]]; then
    echo '新机先 check-env --platform gpushare 只读预检，install-env --platform gpushare 初始化并安装训练依赖及检查。'
    echo '恒源云示例：inventory gpushare PyTorch_2.9.1_CUDA_12.8.1'
    echo 'inventory 平台标识 镜像名称 镜像版本：保存系统及项目依赖快照'
    echo '用法：bash 04-实验代码/remote.sh check-env|install-env|restore-env|prepare-image|check-image|prepare-training|status|init|sync|sync-train|repair|check|train-check|train-smoke|generate|download|data|validate|eval|report|rescore|backup|pull'
    echo 'init写入用户配置；sync只同步匹配版本的环境；repair允许重建错误版本环境。'
    echo 'check检查导入和GPU；generate运行已安装环境；download/pull按配置启用加速。'
    exit 0
fi
if [[ "$action" == status ]]; then
    echo "项目：$project_dir"
    echo "用户配置：$config_file"
    git log -1 --oneline || true
    if [[ -x .venv/bin/python ]]; then .venv/bin/python --version; else echo '项目环境不存在'; fi
    if [[ -f "$config_file" ]]; then echo '用户配置已存在'; else echo '用户配置尚未初始化'; fi
    echo '只读检查完成，未安装或重建环境。'
    exit 0
fi
if [[ "$action" == init ]]; then
    platform=autodl
    explicit_platform=0
    data_dir=''
    python_path=''
    while (($#)); do
        case "$1" in
            --platform) platform="${2:?缺少平台名}"; explicit_platform=1; shift 2 ;;
            --data-dir) data_dir="${2:?缺少数据目录}"; shift 2 ;;
            --python) python_path="${2:?缺少解释器路径}"; shift 2 ;;
            *) echo "未知初始化选项：$1" >&2; exit 2 ;;
        esac
    done
    source "$task_dir/environment/remote_profiles.sh"
    template="$(platform_template "$platform")"
    if [[ "$platform" == generic && -z "$data_dir" && ! -f "$config_file" ]]; then
        echo '通用平台必须用--data-dir指定已确认的数据盘目录。' >&2; exit 2
    fi
    for configured_path in "$data_dir" "$python_path"; do
        if [[ -n "$configured_path" && "$configured_path" != /* ]]; then
            echo '数据目录与解释器路径必须是Linux绝对路径。' >&2; exit 2
        fi
    done
    mkdir -p -- "$(dirname -- "$config_file")"
    if [[ -e "$config_file" ]]; then
        if [[ "$explicit_platform" == 1 ]]; then
            old_platform="$(sed -n 's/^EASYRL_PLATFORM=//p' "$config_file" | head -1)"
            old_platform="${old_platform:-autodl}"
            if [[ "$old_platform" != "$platform" ]]; then
                echo "已有$old_platform配置，拒绝覆盖为$platform；请先备份并迁移用户配置。" >&2; exit 2
            fi
        fi
        if [[ -n "$data_dir" || -n "$python_path" ]]; then
            echo '已有配置不覆盖；路径变更请编辑用户配置文件。' >&2; exit 2
        fi
        echo "保留已有配置：$config_file"
    else
        cp -- "$template" "$config_file"
        if [[ -n "$data_dir" ]]; then
            printf '\nUV_CACHE_DIR=%q\nHF_HOME=%q\n' "$data_dir/uv-cache" "$data_dir/huggingface" >> "$config_file"
        fi
        if [[ -n "$python_path" ]]; then printf '\nEASYRL_PYTHON=%q\n' "$python_path" >> "$config_file"; fi
        chmod 600 "$config_file"
        echo "已创建配置：$config_file"
        echo "平台：$platform；仅写配置，未安装Python/依赖，未移动数据。"
    fi
    exit 0
fi
if [[ ! -f "$config_file" ]]; then
    echo '尚无用户配置，请先执行 remote.sh init。' >&2
    exit 1
fi
# 仅加载用户自己保存的配置；不修改.bashrc或全局解释器。
set -a
source "$config_file"
platform_defaults="$task_dir/environment/remote.${EASYRL_PLATFORM:-autodl}.defaults"
if [[ -f "$platform_defaults" ]]; then source "$platform_defaults"; fi
set +a
export PATH="$HOME/.local/bin:$PATH"
export UV_PYTHON_DOWNLOADS=never
# 不允许继承其他项目的解释器/环境位置或Python注入路径。
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV UV_PYTHON UV_SYSTEM_PYTHON UV_CONFIG_FILE
export UV_PROJECT_ENVIRONMENT="$project_dir/.venv"
: "${EASYRL_PYTHON:?用户配置缺少EASYRL_PYTHON}"
: "${EASYRL_PYTHON_VERSION:?用户配置缺少EASYRL_PYTHON_VERSION}"
: "${UV_PYTHON_INSTALL_DIR:=$HOME/.local/share/uv/python}"
: "${HF_HOME:?用户配置缺少HF_HOME}"
: "${EASYRL_MODEL_REVISION:?用户配置缺少EASYRL_MODEL_REVISION}"
if [[ "$EASYRL_PYTHON_VERSION" != 3.12 ]]; then
    echo '当前远程实验仅验证Python3.12，拒绝使用其他次版本。' >&2
    exit 1
fi
version_of() { "$1" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")'; }
require_env() {
    if [[ ! -x .venv/bin/python ]]; then
        if [[ -L .venv/bin/python ]]; then
            echo "项目解释器断链：$(readlink .venv/bin/python)，请执行 remote.sh restore-env。" >&2
            exit 1
        fi
        echo '缺少项目环境，请先执行remote.sh install-env。'  >&2; exit 1
    fi
    if [[ "$(version_of .venv/bin/python)" != "$EASYRL_PYTHON_VERSION" ]]; then
        echo '项目环境版本不符，已停止；确认后使用remote.sh repair修复。' >&2; exit 1
    fi
}
enable_acceleration() {
    if [[ "${EASYRL_ACCELERATE:-0}" == 1 ]]; then
        if [[ ! -f /etc/network_turbo ]]; then
            echo '未找到平台加速脚本；请修改用户配置EASYRL_ACCELERATE=0或检查平台。' >&2
            exit 1
        fi
        # 平台脚本可能读取未定义变量，完成加载后恢复严格检查。
        set +u
        source /etc/network_turbo
        set -u
    fi
}
case "$action" in
    check-image)
        if [[ -L .venv/bin/python && ! -x .venv/bin/python ]]; then
            echo "解释器链接失效：$(readlink .venv/bin/python)，请执行 remote.sh restore-env。" >&2
            exit 1
        fi
        require_env
        exec .venv/bin/python -B "$task_dir/environment/image_check.py" "$config_file"
        ;;
    sync|sync-train|repair)
        source "$task_dir/environment/sync.sh"
        ;;
    check)
        require_env
        check_driver
        .venv/bin/python - <<'PY'
import torch
import transformers
import accelerate
print('PyTorch:', torch.__version__)
print('Transformers:', transformers.__version__)
print('Accelerate:', accelerate.__version__)
print('CUDA build:', torch.version.cuda)
print('CUDA available:', torch.cuda.is_available())
if torch.version.cuda != '13.0':
    raise SystemExit('CUDA构建与已验证配置不符，请先检查环境。')
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
    print('GPU result:', (torch.ones(3, device='cuda') + 1).cpu())
else:
    print('未执行GPU运算；无卡模式下正常，有卡模式下需要排查。')
PY
        ;;
    train-check|train-smoke)
        require_env
        model_path="$HF_HOME/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/$EASYRL_MODEL_REVISION"
        if [[ "$action" == train-check ]]; then
            exec .venv/bin/python "$task_dir/train_grpo.py" --model "$model_path" \
                --data 06-实验产物/01-数据/arithmetic "$@" \
                --num-generations 4 --batch-size 4 --grad-accum 1 \
                --max-steps 5 --max-completion-length 128 --config-check
        fi
        if [[ "${1:-}" != --confirm-gpu-run ]]; then
            echo 'GPU短跑需完成train-check及数据/奖励验收后，加--confirm-gpu-run显式执行。' >&2
            exit 2
        fi
        shift
        if [[ " $* " != *' --output '* ]]; then
            echo '短跑必须显式指定新的--output目录。' >&2; exit 2
        fi
        exec .venv/bin/python "$task_dir/train_grpo.py" --model "$model_path" \
            --data 06-实验产物/01-数据/arithmetic "$@" \
            --num-generations 4 --batch-size 4 --grad-accum 1 --max-steps 5 \
            --max-completion-length 128 --beta 0 --format-weight 0 \
            --loss-type grpo --scale-rewards group
        ;;
    prepare-training)
        require_env
        data_root=06-实验产物/01-数据/arithmetic
        if [[ ! -e "$data_root/train.jsonl" ]]; then
            bash "$task_dir/remote.sh" data
        fi
        bash "$task_dir/remote.sh" validate --data "$data_root" --arithmetic
        bash "$task_dir/remote.sh" download
        exec bash "$task_dir/remote.sh" train-check
        ;;
    generate)
        require_env
        model_path="$HF_HOME/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/$EASYRL_MODEL_REVISION"
        exec .venv/bin/python "$task_dir/generate_demo.py" --model "$model_path" "$@"
        ;;
    data)
        require_env
        exec .venv/bin/python "$task_dir/prepare_arithmetic.py" "$@"
        ;;
    validate)
        require_env
        exec .venv/bin/python "$task_dir/validate_data.py" "$@"
        ;;
    backup)
        require_env
        exec .venv/bin/python "$task_dir/backup_experiments.py" "$@"
        ;;
    rescore)
        require_env
        exec .venv/bin/python "$task_dir/rescore_results.py" "$@"
        ;;
    report)
        require_env
        exec .venv/bin/python "$task_dir/inspect_results.py" "$@"
        ;;
    eval)
        require_env
        model_path="$HF_HOME/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/$EASYRL_MODEL_REVISION"
        exec .venv/bin/python "$task_dir/eval.py" --model "$model_path" "$@"
        ;;
    mirror)
        if [[ "${EASYRL_PLATFORM:-autodl}" != autodl ]]; then
            echo '该配置迁移仅适用于AutoDL' >&2
            exit 2
        fi
        if ! grep -qxF 'HF_ENDPOINT=https://hf-mirror.com' "$config_file"; then
            printf '\nHF_ENDPOINT=https://hf-mirror.com\n' >> "$config_file"
        fi
        echo '已配置模型镜像 https://hf-mirror.com'
        ;;
    download)
        require_env
        if [[ -z "${HF_ENDPOINT:-}" ]]; then enable_acceleration; fi
        echo "模型下载站点：${HF_ENDPOINT:-https://huggingface.co}"
        .venv/bin/python - <<'PY'
import os
from huggingface_hub import snapshot_download
path = snapshot_download(
    repo_id='Qwen/Qwen2.5-0.5B-Instruct',
    revision=os.environ['EASYRL_MODEL_REVISION'],
    allow_patterns=['*.json', '*.safetensors', 'merges.txt', 'vocab.json'],
)
print('模型缓存路径:', path)
PY
        ;;
    pull)
        enable_acceleration
        pull_options=(-c http.version=HTTP/1.1)
        pull_flags=(--ff-only)
        if [[ "${EASYRL_PLATFORM:-autodl}" == gpushare ]]; then
            pull_options+=(-c protocol.version=0)
        else
            pull_flags+=(--ipv4)
        fi
        timeout 40s git "${pull_options[@]}" pull "${pull_flags[@]}" || {
            code=$?
            if [[ "$code" == 124 ]]; then echo 'Git拉取超时；可独立执行 remote.sh restore-env 恢复镜像环境。' >&2; fi
            exit "$code"
        }
        git log -1 --oneline
        ;;
    *) echo "未知操作：$action" >&2; exit 2 ;;
esac
