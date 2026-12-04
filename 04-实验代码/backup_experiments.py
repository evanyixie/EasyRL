"""打包Git跟踪的代码和数据/结果，不打包模型、.venv或用户凭据；不使用GPU。"""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile


def backup(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    tracked = subprocess.check_output(['git', '-C', str(root), 'ls-files', '-z']).decode('utf-8').split('\0')
    files = {root / name for name in tracked if name}
    for folder in ('06-实验产物/01-数据', '06-实验产物/03-结果'):
        files.update(p for p in (root / folder).rglob('*') if p.is_file())
    files.discard(output)
    files = sorted(files)
    if not any(p.is_relative_to(root / '06-实验产物/03-结果') for p in files):
        raise ValueError('没有找到实验结果，请确认在实际运行实验的项目目录备份')
    for path in files:
        if path.is_symlink() or not path.resolve().is_relative_to(root) or not path.is_file():
            raise ValueError(f'文件缺失、符号链接或越界，停止备份：{path}')
    manifest = dict(utc=datetime.now(timezone.utc).isoformat(),
        commit=subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip(),
        working_tree_dirty=bool(subprocess.check_output(['git', '-C', str(root), 'status', '--porcelain'], text=True).strip()),
        excluded=['.venv', '模型及下载缓存', '训练检查点', '用户配置和凭据', '.git'], files={})
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as raw:
        with tarfile.open(fileobj=raw, mode='w:gz') as archive:
            for path in files:
                data = path.read_bytes()
                name = path.relative_to(root).as_posix()
                manifest['files'][name] = hashlib.sha256(data).hexdigest()
                info = tarfile.TarInfo('EasyRL/' + name)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
            data = json.dumps(manifest, ensure_ascii=False, indent=2).encode('utf-8')
            info = tarfile.TarInfo('backup_manifest.json')
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    # 重新读取归档并核对内容摘要，排除仅创建了空包的情况。
    with tarfile.open(output, 'r:gz') as archive:
        for name, expected in manifest['files'].items():
            actual = hashlib.sha256(archive.extractfile('EasyRL/' + name).read()).hexdigest()
            if actual != expected:
                raise ValueError(f'归档校验失败：{name}')
    return output, len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default=None)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    output = args.out or str(root / '06-实验产物/04-备份' / ('easyrl-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f') + '.tar.gz'))
    path, count = backup(root, output)
    print(f'备份并逐文件校验通过：{count}个文件，{path.stat().st_size / 1024 / 1024:.2f} MiB')
    print('备份路径:', path)
    print('仍需通过JupyterLab下载到个人PC；仅在实例内打包不算异地备份。')


if __name__ == '__main__':
    main()
