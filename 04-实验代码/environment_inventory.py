"""记录当前镜像与项目环境，使用标准库，不触发依赖同步。"""
import hashlib
import json
import platform
import re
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


def image_identity(args):
    if len(args) == 3:
        return (*args, {})
    if len(args) == 2 and args[0] == 'gpushare':
        match = re.fullmatch(r'PyTorch_(\d+\.\d+\.\d+)_CUDA_?(\d+\.\d+\.\d+)', args[1], re.I)
        if match:
            torch_version, cuda_version = match.groups()
            label = f'PyTorch_{torch_version}_CUDA{cuda_version}'
            return 'gpushare', label, label, dict(framework='PyTorch', framework_version=torch_version,
                                                   cuda_version=cuda_version)
    raise SystemExit('请提供平台、镜像名称和版本，或 gpushare PyTorch_2.9.1_CUDA_12.8.1')


def main():
    provider, image, version, selection = image_identity(sys.argv[1:])
    root = Path(__file__).resolve().parents[1]
    now = datetime.now(timezone.utc)
    record = dict(platform=provider, image=image, image_version=version,
                  utc=now.isoformat(), os=platform.freedesktop_os_release()['PRETTY_NAME'],
                  architecture=platform.machine(), base=snapshot(Path(sys.executable)),
                  project=snapshot(root / '.venv/bin/python'),
                  lock_sha256=hashlib.sha256((root / 'uv.lock').read_bytes()).hexdigest())
    if selection:
        record['console_selection'] = selection
        record['version_source'] = 'console_selection'
    directory = root / '06-实验产物' / '03-结果'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"environment-{now:%Y%m%d-%H%M%S-%f}.json"
    with path.open('x', encoding='utf-8') as file:
        json.dump(record, file, ensure_ascii=False, indent=2)
    print(provider, image, version, record['os'])
    for name in ('base', 'project'):
        item = record[name]
        print(name, item['python'] if item else '尚未创建')
        if item:
            print(name, 'torch', dict(item['packages']).get('torch', '未检测到'))
    print('依赖锁摘要', record['lock_sha256'])
    print('完整版本记录', path)


if __name__ == '__main__':
    main()
