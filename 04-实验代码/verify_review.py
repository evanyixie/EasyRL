"""对照仓库中的 SHA-256 清单只读检查本机复习包或已解压的文件。"""
import argparse
import hashlib
import json
from pathlib import Path


def verify(manifest, source):
    record = json.loads(manifest.read_text(encoding="utf-8"))
    print("实验来源", record["source"])
    if source.is_file():
        files = {source.name: record["archive_sha256"]}
        root = source.parent
    elif source.is_dir():
        files = record["files"]
        root = source
    else:
        raise SystemExit(f"本机未找到副本：{source}")

    matched = 0
    for name, expected in files.items():
        path = root / name
        if not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
            print("缺失或路径越界", name)
            continue
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            print("内容不一致", name)
            continue
        matched += 1
    print(f"SHA-256 匹配 {matched}/{len(files)}")
    return bool(files) and matched == len(files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Git 跟踪的轮次校验清单")
    parser.add_argument("source", type=Path, help="本机压缩包或解压目录")
    args = parser.parse_args()
    raise SystemExit(0 if verify(args.manifest, args.source) else 1)
