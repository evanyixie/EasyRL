"""入口保护检查；使用临时目录和假解释器，不安装依赖或修改真实.venv。"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import sys


def main():
    bash = sys.argv[1] if len(sys.argv) > 1 else shutil.which("bash")
    if not bash:
        raise SystemExit("需要Bash")
    source = Path(__file__).with_name("remote.sh")
    with tempfile.TemporaryDirectory(prefix="easyrl-remote-test-") as directory:
        root = Path(directory)
        scripts = root / "scripts"
        scripts.mkdir()
        entry = scripts / "remote.sh"
        shutil.copyfile(source, entry)
        shutil.copytree(source.with_name("environment"), scripts / "environment")
        shutil.copyfile(source.with_name("remote.env.example"), scripts / "remote.env.example")
        for platform in ('gpushare', 'generic'):
            name = f'remote.{platform}.env.example'
            shutil.copyfile(source.with_name(name), scripts / name)
        config_dir = root / "config"
        env = dict(os.environ, XDG_CONFIG_HOME=config_dir.as_posix())

        def run(*args):
            return subprocess.run([bash, entry.as_posix(), *args], env=env,
                                  capture_output=True, text=True, encoding="utf-8")

        result = run("init")
        assert result.returncode == 0, (result.stdout, result.stderr)
        config = config_dir / "easyrl" / "remote.env"
        config.write_text(config.read_text() + "\n# retained\n", encoding="utf-8")
        assert run("init").returncode == 0
        assert "# retained" in config.read_text()

        interpreter = root / ".venv" / "bin" / "python"
        interpreter.parent.mkdir(parents=True)
        interpreter.write_text("#!/usr/bin/env bash\necho 3.14\n", encoding="utf-8")
        interpreter.chmod(0o755)
        base = root / "base-python"
        base.write_text("#!/usr/bin/env bash\necho 3.12\n", encoding="utf-8")
        base.chmod(0o755)
        with config.open("a", encoding="utf-8") as file:
            file.write(f"EASYRL_PYTHON='{base.as_posix()}'\n")
        before = interpreter.read_bytes()
        for action in ("generate", "sync", "sync-train", "check", "download", "train-check", "train-smoke"):
            result = run(action)
            assert result.returncode != 0, (action, result.stdout, result.stderr)
            assert "版本不符" in result.stderr, (action, result.stderr)
            assert interpreter.read_bytes() == before
        result = run("unknown")
        assert result.returncode == 2
        result = run('repair')
        assert result.returncode == 2 and '--confirm-rebuild' in result.stderr
        assert interpreter.read_bytes() == before
        # 正确版本的假解释器也不应在未确认时触发GPU训练。
        interpreter.write_text("#!/usr/bin/env bash\necho 3.12\n", encoding='utf-8')
        result = run('train-smoke')
        assert result.returncode == 2 and '--confirm-gpu-run' in result.stderr
        result = run('train-smoke', '--confirm-gpu-run')
        assert result.returncode == 2 and '--output' in result.stderr
        # 状态诊断不依赖配置或安装，恢复镜像后可先只读检查。
        config.unlink()
        assert run('status').returncode == 0
        assert run('init', '--platform', 'generic').returncode == 2
        assert run('init', '--platform', 'unknown').returncode == 2
        assert not config.exists()
        assert run('init', '--platform', 'gpushare').returncode == 0
        content = config.read_bytes()
        assert b'/hy-tmp/' in content and b'EASYRL_ACCELERATE=0' in content
        assert run('init', '--platform', 'autodl').returncode == 2
        assert config.read_bytes() == content
        with config.open('a', encoding='utf-8') as file:
            file.write('\nEASYRL_PYTHON="$HOME/.local/bin/python3.12"\n')
        assert run('doctor').returncode != 0
        assert '首次创建项目环境' not in run('doctor').stdout
        config.write_bytes(content)
        assert run('doctor', '--platform', 'autodl').returncode == 2
        assert run('setup', '--platform', 'autodl').returncode == 2
        assert run('install-env', '--platform', 'autodl').returncode == 2
        for name in ('restore-env', 'prepare-image', 'check-image', 'prepare-training'):
            result = run(name)
            assert '未知操作' not in result.stderr, name
        assert config.read_bytes() == content
        config.unlink()
        assert run('init', '--platform', 'generic', '--data-dir', '/data/some space', '--python', '/opt/python3.12').returncode == 0
        content = config.read_text(encoding='utf-8')
        assert 'EASYRL_PYTHON=/opt/python3.12' in content and '/data/some\\ space/huggingface' in content
        with config.open('a', encoding='utf-8') as file:
            file.write(f"\nEASYRL_PYTHON='{base.as_posix()}'\n")
        interpreter.unlink()
        interpreter.parent.rmdir()
        interpreter.parent.parent.rmdir()
        subprocess.run(['git', 'init', '-q', str(root)], check=True)
        subprocess.run(['git', '-C', str(root), '-c', 'user.name=Test', '-c', 'user.email=test@example.org',
                        'commit', '--allow-empty', '-qm', 'fixture'], check=True)
        base.write_text("#!/usr/bin/env bash\nif [[ $1 == -c ]]; then echo True; else echo 3.12; fi\n", encoding='utf-8')
        result = run('doctor')
        assert result.returncode == 0, (result.stdout, result.stderr)
        assert not interpreter.exists()
        config.write_text('EASYRL_PLATFORM=gpushare\nEASYRL_PYTHON="$HOME/.local/bin/python3.12"\n'
                          'EASYRL_PYTHON_VERSION=3.12\nUV_CACHE_DIR=/hy-tmp/cache\nHF_HOME=/hy-tmp/hf\n'
                          'EASYRL_ACCELERATE=0\nEASYRL_MODEL_REVISION=abc\n', encoding='utf-8', newline='\n')
        env['HOME'] = root.as_posix()
        old_config = config.read_bytes()
        result = run('doctor')
        assert '/.local/share/easyrl/python/cpython-3.12.12' in result.stdout, (result.stdout,result.stderr)
        assert config.read_bytes() == old_config
        assert '/.local/share/easyrl/python/cpython-3.12.12' in run('check-env').stdout
        for version, expected in [('570.211.01', 1), ('580.178.04', 0), ('595.1', 0)]:
            result = subprocess.run([bash, '-c', 'source "$1"; fixture_driver="$2"; nvidia-smi() { echo "$fixture_driver"; }; check_driver',
                                     'fixture', (scripts / 'environment' / 'driver.sh').as_posix(), version],
                                    capture_output=True)
            assert result.returncode == expected, (version, result.stderr)
        print("PASS: 配置保护、解释器约束及驱动分支检查。")


if __name__ == "__main__":
    main()
