"""记录当前镜像与项目环境，使用标准库，不触发依赖同步。"""
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def snapshot(executable):
    if not executable.is_file():
        return None
    result = subprocess.check_output([
        str(executable), '-I', '-c',
        'import sys,json,importlib.metadata as md; '
        'print(json.dumps(dict(python=sys.version.split()[0], executable=sys.executable, '
        'packages=sorted((d.name,d.version) for d in md.distributions()))))'
    ], text=True)
    return json.loads(result)


def main():
    provider, image, version = sys.argv[1:]
    root = Path(__file__).resolve().parents[1]
    now = datetime.now(timezone.utc)
    record = dict(platform=provider, image=image, image_version=version,
                  utc=now.isoformat(), os=platform.freedesktop_os_release()['PRETTY_NAME'],
                  architecture=platform.machine(), base=snapshot(Path(sys.executable)),
                  project=snapshot(root / '.venv/bin/python'),
                  lock_sha256=hashlib.sha256((root / 'uv.lock').read_bytes()).hexdigest())
    directory = root / '06-实验产物' / '03-结果'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"environment-{now:%Y%m%d-%H%M%S-%f}.json"
    with path.open('x', encoding='utf-8') as file:
        json.dump(record, file, ensure_ascii=False, indent=2)
    print(provider, image, version, record['os'])
    for name in ('base', 'project'):
        item = record[name]
        print(name, item['python'] if item else '尚未创建')
    print('依赖锁摘要', record['lock_sha256'])
    print('完整版本记录', path)


if __name__ == '__main__':
    main()
