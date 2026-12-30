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
        if not local:
            external.append(name)
    if external:
        raise SystemExit('跨盘依赖需核对恢复方案：' + '、'.join(external))
    print('抽查路径均在根文件系统，镜像恢复后仍需实测。')


if __name__ == '__main__':
    main()
