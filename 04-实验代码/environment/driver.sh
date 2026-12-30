# 对应 pyproject.toml 的 cu130 构建。只读宿主驱动，无卡时允许准备依赖。
check_driver() {
    local rows version branch
    if ! command -v nvidia-smi >/dev/null; then
        echo '未发现 nvidia-smi，驱动待有卡验证。'
        return 0
    fi
    if ! rows="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader)"; then
        echo '无法读取驱动，请核对实例分卡状态。' >&2
        return 1
    fi
    if [[ -z "$rows" || "$rows" == 'No devices were found' ]]; then
        echo '无可见显卡，驱动待有卡验证。'
        return 0
    fi
    while IFS= read -r version; do
        branch="${version%%.*}"
        if [[ ! "$branch" =~ ^[0-9]+$ ]]; then
            echo "无法识别驱动版本：$version" >&2
            return 1
        fi
        if ((10#$branch < 580)); then
            echo "驱动 $version 低于项目 cu130 要求的 R580，请选择驱动 >=580 的宿主机。" >&2
            return 1
        fi
    done <<< "$rows"
    echo '驱动版本满足 cu130 最低要求，GPU 实算由 check 验证。'
}
