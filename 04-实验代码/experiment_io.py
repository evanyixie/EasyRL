"""实验记录工具：避免覆盖结果，保存复现所需的软件版本与文件摘要。"""
import hashlib
import importlib.metadata
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metadata(args, **extra):
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
        dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    versions = {}
    for name in ('torch', 'transformers', 'accelerate', 'trl', 'peft'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return dict(args=vars(args), utc=datetime.now(timezone.utc).isoformat(),
                python=platform.python_version(), versions=versions, commit=commit,
                working_tree_dirty=dirty, **extra)


def write_json(path, value):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('x', encoding='utf-8') as file:
        json.dump(value, file, ensure_ascii=False, indent=2)
