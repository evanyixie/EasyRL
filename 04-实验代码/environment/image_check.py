"""只读核对训练环境的关键路径与根文件系统。"""
from importlib.metadata import distribution
from pathlib import Path
import sys


def main():
    root_device = Path('/').stat().st_dev
    paths = {'配置': Path(sys.argv[1]), '项目环境': Path(sys.prefix),
             '项目解释器': Path(sys.executable), '基础解释器': Path(sys._base_executable)}
    for name in ('torch', 'trl', 'transformers', 'accelerate', 'datasets'):
        paths[name] = Path(distribution(name).locate_file(name))
    external = []
    for name, path in paths.items():
        target = path.resolve(strict=True)
        local = target.stat().st_dev == root_device
        print(name, target, '根文件系统' if local else '其他文件系统')
        if not local and name in ('项目解释器', '基础解释器') and len(sys.argv) == 3:
            backup = Path(sys.argv[2]).resolve(strict=True)
            if backup.stat().st_dev == root_device and (backup / 'bin/python3.12').is_file():
                print('旧镜像跨盘解释器已准备恢复副本，迁机后先运行 restore-env。')
                continue
        if not local:
            external.append(name)
    if external:
        raise SystemExit('跨盘依赖需核对恢复方案：' + '、'.join(external))
    print('关键路径抽查通过，镜像恢复后仍需实测。')


if __name__ == '__main__':
    main()
