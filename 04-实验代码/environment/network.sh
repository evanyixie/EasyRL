# 统一网络操作，策略由平台 defaults 与用户 remote.env 提供。
enable_acceleration() {
    [[ "${EASYRL_ACCELERATE:-0}" == 1 ]] || return 0
    if [[ ! -f "${EASYRL_ACCELERATION_SCRIPT:-}" ]]; then
        echo '加速脚本缺失，请检查 EASYRL_ACCELERATION_SCRIPT 或关闭 EASYRL_ACCELERATE。' >&2
        return 1
    fi
    set +u
    source "$EASYRL_ACCELERATION_SCRIPT"
    set -u
}

configure_mirror() {
    local endpoint="${EASYRL_MIRROR_URL:-}"
    if [[ ! "$endpoint" =~ ^https://[a-zA-Z0-9.-]+$ ]]; then
        echo '当前配置缺少有效的 HTTPS 镜像地址 EASYRL_MIRROR_URL。' >&2
        return 2
    fi
    if ! grep -qxF "HF_ENDPOINT=$endpoint" "$config_file"; then
        printf '\nHF_ENDPOINT=%s\n' "$endpoint" >> "$config_file"
    fi
    echo "已配置模型镜像 $endpoint"
}

pull_project() {
    local -a options=() flags=(--ff-only)
    case "${EASYRL_GIT_HTTP:-HTTP/1.1}" in
        HTTP/1.1|HTTP/2) options+=(-c "http.version=${EASYRL_GIT_HTTP:-HTTP/1.1}") ;;
        default) ;;
        *) echo 'Git HTTP 版本配置无效' >&2; return 2 ;;
    esac
    case "${EASYRL_GIT_PROTOCOL:-default}" in
        0|1|2) options+=(-c "protocol.version=$EASYRL_GIT_PROTOCOL") ;;
        default) ;;
        *) echo 'Git 协议版本配置无效' >&2; return 2 ;;
    esac
    case "${EASYRL_GIT_IP:-auto}" in
        4) flags+=(--ipv4) ;;
        6) flags+=(--ipv6) ;;
        auto) ;;
        *) echo 'Git 地址族配置无效' >&2; return 2 ;;
    esac
    local seconds="${EASYRL_GIT_TIMEOUT:-40}"
    [[ "$seconds" =~ ^[1-9][0-9]*$ ]] || { echo 'Git 超时须为正整数秒' >&2; return 2; }
    timeout "${seconds}s" git "${options[@]}" pull "${flags[@]}"
}
