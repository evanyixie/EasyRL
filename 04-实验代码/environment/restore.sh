# 先恢复镜像已有解释器，再复用实算检查。入口不依赖GitHub或项目Python。
export PATH="$HOME/.local/bin:$PATH"
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV UV_PYTHON UV_SYSTEM_PYTHON
if [[ ! -x .venv/bin/python ]]; then
    [[ -L .venv/bin/python && -f .venv/pyvenv.cfg ]] || {
        echo '项目环境缺失，请先运行 doctor。' >&2; exit 1
    }
    target="$(readlink .venv/bin/python)"
    version="$(sed -n 's/^version_info = //p' .venv/pyvenv.cfg | tr -d '\r')"
    echo "失效链接：$target，原版本：$version"
    [[ "$version" =~ ^3\.12\.[0-9]+$ ]] || exit 1
    install_root=/hy-tmp/easyrl-runtime/python
    case "$target" in
        "$install_root/cpython-3.12-linux-x86_64-gnu/bin/python3.12"|"$install_root/cpython-$version-linux-x86_64-gnu/bin/python3.12") ;;
        *) echo '未识别的解释器路径，请核对配置。' >&2; exit 1 ;;
    esac
    mountpoint -q /hy-tmp || { echo '/hy-tmp 未挂载'; exit 1; }
    UV_PYTHON_DOWNLOADS=manual UV_CACHE_DIR=/hy-tmp/easyrl-cache/uv-cache uv python install --install-dir "$install_root" "$version"
    [[ -x .venv/bin/python ]] || { echo '旧链接仍失效，保留现场。'; exit 1; }
fi
.venv/bin/python -B -c 'import sys, trl, datasets; print(sys.executable, sys.version, trl.__version__, datasets.__version__)'
bash "$task_dir/remote.sh" check
