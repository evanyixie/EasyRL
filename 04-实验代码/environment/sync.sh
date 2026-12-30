# 由 remote.sh 加载，复用已验证的解释器和配置。
if [[ ! -x "$EASYRL_PYTHON" ]]; then
    if [[ -n "${EASYRL_MANAGED_PYTHON:-}" ]]; then
        mkdir -p -- "$UV_PYTHON_INSTALL_DIR"
        UV_PYTHON_DOWNLOADS=manual uv python install --install-dir "$UV_PYTHON_INSTALL_DIR" "$EASYRL_MANAGED_PYTHON"
    else
        echo "基础解释器不存在：$EASYRL_PYTHON" >&2; exit 1
    fi
fi
if [[ "$(version_of "$EASYRL_PYTHON")" != "$EASYRL_PYTHON_VERSION" ]]; then
    echo "基础解释器版本不符：$EASYRL_PYTHON" >&2; exit 1
fi
if [[ -d .venv && "$action" != repair ]]; then require_env; fi
if [[ "$action" == repair ]]; then
    if [[ "${1:-}" != --confirm-rebuild ]]; then
        echo '修复可能重建.venv；先核对旧镜像恢复方案。确需重建时加--confirm-rebuild。' >&2
        exit 2
    fi
    echo '显式修复：uv可能重建.venv；数据盘缓存和模型保持原位。'
fi
# 国内软件源不使用学术代理。变更只作用于当前脚本进程。
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
install_groups=(--group tokenizer)
if [[ "$action" == sync-train ]]; then install_groups+=(--group train); fi
# 保留此前明确安装的训练组，避免推理同步卸载训练依赖。
uv sync --locked --inexact --python "$EASYRL_PYTHON" --extra gpu "${install_groups[@]}"
require_env
.venv/bin/python --version
