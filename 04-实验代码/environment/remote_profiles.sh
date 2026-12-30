# 由 remote.sh 加载。平台模板决定路径，实例配置优先。
platform_template() {
    local name="$1"
    [[ "$name" =~ ^[a-z][a-z0-9_-]*$ ]] || return 2
    local file="$task_dir/remote.$name.env.example"
    if [[ "$name" == autodl ]]; then file="$task_dir/remote.env.example"; fi
    if [[ ! -f "$file" ]]; then echo "未知平台：$name" >&2; return 2; fi
    echo "$file"
}

prepare_remote() {
    local platform='' data_dir='' interpreter='' template detected
    local -a init_args=()
    while (($#)); do
        case "$1" in
            --platform) platform="${2:?缺少平台}"; shift 2 ;;
            --data-dir) data_dir="${2:?缺少目录}"; shift 2 ;;
            --python) interpreter="${2:?缺少解释器}"; shift 2 ;;
            *) echo "未知选项 $1" >&2; return 2 ;;
        esac
    done
    if [[ -f "$config_file" ]]; then
        detected="$(sed -n 's/^EASYRL_PLATFORM=//p' "$config_file" | head -1)"
        detected="${detected:-autodl}"
        if [[ -n "$platform" && "$platform" != "$detected" ]]; then
            echo "已有 $detected 配置，与请求的 $platform 冲突，请先迁移配置。" >&2
            return 2
        fi
        platform="$detected"
        if [[ -n "$data_dir" || -n "$interpreter" ]]; then
            echo '已有配置，请在 remote.env 中修改路径。' >&2
            return 2
        fi
    elif [[ -z "$platform" ]]; then
        if [[ -d /hy-tmp && ! -d /root/autodl-tmp ]]; then
            platform=gpushare
        elif [[ -d /root/autodl-tmp && ! -d /hy-tmp ]]; then
            platform=autodl
        else
            echo '请指定 --platform，通用平台另加 --data-dir。' >&2
            return 2
        fi
    fi
    template="$(platform_template "$platform")"
    set -a
    if [[ -f "$config_file" ]]; then
        source "$config_file"
        EASYRL_PLATFORM="${EASYRL_PLATFORM:-autodl}"
    else
        source "$template"
    fi
    if [[ -f "$task_dir/environment/remote.$platform.defaults" ]]; then source "$task_dir/environment/remote.$platform.defaults"; fi
    if [[ -n "$data_dir" ]]; then
        UV_CACHE_DIR="$data_dir/uv-cache"
        HF_HOME="$data_dir/huggingface"
        init_args+=(--data-dir "$data_dir")
    fi
    if [[ -n "$interpreter" ]]; then
        EASYRL_PYTHON="$interpreter"
        init_args+=(--python "$interpreter")
    fi
    set +a
    export PATH="$HOME/.local/bin:$PATH"
    unset UV_PROJECT_ENVIRONMENT UV_PYTHON VIRTUAL_ENV PYTHONHOME PYTHONPATH
    echo "平台 $platform，配置 $config_file"
    git log -1 --oneline
    git status --short --branch
    echo "项目环境 $project_dir/.venv，基础解释器 $EASYRL_PYTHON"
    echo "uv缓存 ${UV_CACHE_DIR:-缺失}，模型缓存 ${HF_HOME:-缺失}，加速 $EASYRL_ACCELERATE"
    echo "模型版本 $EASYRL_MODEL_REVISION"
    if [[ -n "${HF_ENDPOINT:-}" ]]; then echo '模型来源：用户配置端点'; else echo '模型来源：官方默认端点'; fi
    local failed=0
    check_driver || failed=1
    if [[ -n "${EASYRL_MANAGED_PYTHON:-}" && -z "${UV_PYTHON_INSTALL_DIR:-}" ]]; then
        echo '旧配置缺少 UV_PYTHON_INSTALL_DIR，请对照平台模板迁移。'
        failed=1
    fi
    uv --version || failed=1
    if [[ -x .venv/bin/python ]]; then
        .venv/bin/python --version
        if [[ "$(.venv/bin/python -c 'import sys; print(sys.version_info[:2] == (3, 12))')" != True ]]; then
            echo '项目Python版本不符，停止同步。'; failed=1
        fi
    elif [[ -e .venv || -L .venv ]]; then
        echo '已有项目环境缺少可执行解释器，请核对挂载。'; failed=1
    else
        echo '首次创建项目环境'
    fi
    if [[ -x "$EASYRL_PYTHON" ]]; then
        "$EASYRL_PYTHON" --version
        if [[ "$("$EASYRL_PYTHON" -c 'import sys; print(sys.version_info[:2] == (3, 12))')" != True ]]; then
            echo '基础解释器版本不符，请核对镜像路径。'; failed=1
        fi
    elif [[ -n "${EASYRL_MANAGED_PYTHON:-}" && -n "${UV_PYTHON_INSTALL_DIR:-}" ]]; then
        echo 'install-env 将安装平台指定的 Python 3.12'
    else
        echo '缺少基础解释器，请核对旧配置及镜像路径。'; failed=1
    fi
    if [[ "$EASYRL_PYTHON_VERSION" != 3.12 || "$EASYRL_PLATFORM" != "$platform" ]]; then
        echo '平台或Python版本配置冲突'; failed=1
    fi
    df -h "$project_dir"
    if [[ -n "${EASYRL_DATA_MOUNT:-}" ]] && ! mountpoint -q "$EASYRL_DATA_MOUNT"; then
        echo "平台数据盘未挂载：$EASYRL_DATA_MOUNT"; failed=1
    fi
    local path
    for path in "${UV_CACHE_DIR:-}" "${HF_HOME:-}"; do
        if [[ "$path" != /* ]]; then echo '需要绝对缓存路径'; failed=1; continue; fi
        while [[ ! -d "$path" ]]; do path="$(dirname "$path")"; done
        df -h "$path"
    done
    if command -v nvidia-smi >/dev/null; then
        nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || echo 'GPU待验证'
    else
        echo '未发现nvidia-smi，无卡可准备依赖'
    fi
    if ((failed)); then echo '环境检查有待处理项，已停止。' >&2; return 1; fi
    if [[ "$action" == check-env ]]; then echo '预检通过，可执行 install-env'; return; fi
    if [[ ! -f "$config_file" ]]; then
        bash "$task_dir/remote.sh" init --platform "$platform" "${init_args[@]}"
    fi
    bash "$task_dir/remote.sh" sync-train
    bash "$task_dir/remote.sh" check
    .venv/bin/python - <<'PY'
import torch
from trl import GRPOTrainer
from datasets import Dataset

if torch.cuda.is_available():
    for index in range(torch.cuda.device_count()):
        major, minor = torch.cuda.get_device_capability(index)
        with torch.cuda.device(index):
            precision = 'bf16' if torch.cuda.is_bf16_supported() else 'fp16'
            result = (torch.ones(3, device=f'cuda:{index}') + 1).cpu()
            print(index, torch.cuda.get_device_name(index), (major, minor), precision, result)
            if not torch.equal(result, torch.full((3,), 2.0)):
                raise SystemExit('GPU运算结果异常')
else:
    print('依赖导入通过，GPU实算待有卡验证。')
PY
}
