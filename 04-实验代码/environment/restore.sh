# 只处理恒源云历史镜像中已知的 uv Python 链接。其他平台直接验证。
export PATH="$HOME/.local/bin:$PATH"
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV UV_PYTHON UV_SYSTEM_PYTHON
entry=.venv/bin/python
destination_backup=''
[[ -f "$config_file" ]] || { echo '配置缺失，请先运行 check-env。'; exit 1; }
[[ -f .venv/pyvenv.cfg ]] || { echo '缺少项目环境，请运行 check-env。'; exit 1; }
version="$(sed -n 's/^version_info = //p' .venv/pyvenv.cfg | tr -d '\r')"
version_file=.venv/easyrl-python-version
if [[ "$version" == 3.12 ]]; then
    if [[ -x "$entry" ]]; then
        version="$("$entry" -IB -c 'import platform; print(platform.python_version())')"
    elif [[ -f "$version_file" ]]; then
        version="$(cat "$version_file")"
    else
        echo '旧环境仅记录3.12且解释器已断链，需要从原安装记录确认补丁版本。' >&2
        exit 1
    fi
fi
[[ "$version" =~ ^3\.12\.[0-9]+$ ]] || { echo "无法确认原解释器版本：$version"; exit 1; }
target="$(readlink "$entry" || true)"
echo "原Python版本 $version，项目入口 $entry，链接目标 $target"
install_root=/hy-tmp/easyrl-runtime/python
runtime="cpython-$version-linux-x86_64-gnu"
backup="$HOME/.local/share/easyrl/image-runtime/$runtime"
verify_python() {
    [[ -x "$1" ]] && [[ "$("$1" -IB -c 'import platform,ssl,sqlite3; print(platform.python_version())')" == "$version" ]]
}
case "$target" in
    "$install_root/cpython-3.12-linux-x86_64-gnu/bin/python3.12"|"$install_root/$runtime/bin/python3.12")
        grep -qx 'EASYRL_PLATFORM=gpushare' "$config_file" || { echo '恒源云配置不匹配'; exit 1; }
        mountpoint -q /hy-tmp || { echo '/hy-tmp 未挂载'; exit 1; }
        if [[ "$action" == prepare-image ]]; then
            verify_python "$entry" || { echo '先运行 restore-env 恢复解释器'; exit 1; }
            if [[ ! -e "$backup" ]]; then
                mkdir -p -- "$(dirname "$backup")"
                temp_dir="$(mktemp -d "$backup.tmp.XXXXXX")"
                trap 'rm -rf -- "$temp_dir"' EXIT
                origin="$(dirname "$(dirname "$(readlink -f "$entry")")")"
                cp -a -- "$origin/." "$temp_dir/"
                verify_python "$temp_dir/bin/python3.12" || exit 1
                mv -T -- "$temp_dir" "$backup"
                trap - EXIT
            fi
            verify_python "$backup/bin/python3.12" || exit 1
            [[ "$(stat -c %d "$backup")" == "$(stat -c %d /)" ]] || { echo '解释器副本位于其他文件系统'; exit 1; }
            echo "系统盘恢复副本已验证：$backup"
            destination_backup="$backup"
            printf '%s\n' "$version" > "$version_file.tmp"
            mv -T -- "$version_file.tmp" "$version_file"
        elif [[ ! -x "$entry" ]]; then
            if verify_python "$backup/bin/python3.12"; then
                destination="${target%/bin/python3.12}"
                [[ ! -e "$destination" && ! -L "$destination" ]] || { echo '目标路径已占用，停止覆盖'; exit 1; }
                mkdir -p -- "$install_root"
                ln -s -- "$backup" "$destination"
                echo '已用系统盘副本恢复旧路径'
            else
                echo "缺少系统盘副本，按原版本补装 Python $version"
                UV_PYTHON_DOWNLOADS=manual UV_CACHE_DIR=/hy-tmp/easyrl-cache/uv-cache uv python install --install-dir "$install_root" "$version"
            fi
        fi
        ;;
esac
verify_python "$entry" || { echo '解释器版本或运行库异常，请运行 check-env，原环境保留。'; exit 1; }
"$entry" -IB -c 'import sys, trl, datasets; from trl import GRPOTrainer; print(sys.executable, sys.version, trl.__version__, datasets.__version__)'
bash "$task_dir/remote.sh" check
if [[ "$action" == prepare-image ]]; then
    if [[ -n "${destination_backup:-}" ]]; then
        .venv/bin/python -B "$task_dir/environment/image_check.py" "$config_file" "$destination_backup"
    else
        bash "$task_dir/remote.sh" check-image
    fi
fi
