#!/usr/bin/env python3
"""Export current source without Git history, ignored files or personal bundle IDs."""
import argparse
import importlib.util
from pathlib import Path
import shutil
import stat
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def public_namespace(text, namespace):
    # Artifacts were already checked before export. Do not run artifact regexes
    # on program source, where example strings are valid code rather than data.
    return text.replace(namespace + '.', 'com.example.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / '.build/release/Nuvex-source')
    args = parser.parse_args()
    destination = args.output.expanduser().resolve()
    if destination.exists():
        parser.error('Output already exists; choose a new --output directory.')
    if destination == ROOT or ROOT.is_relative_to(destination):
        parser.error('Output must not contain or replace the working repository.')
    archive = destination.with_suffix('.zip')
    if archive.exists():
        parser.error('Archive already exists; choose a new --output directory.')
    checks = load('release_checks', ROOT / 'Scripts/check-public-release.py')
    _, errors = checks.scan_worktree()
    if errors:
        raise SystemExit('Source export refused: run Scripts/check-public-release.py for details.')
    sanitizer = load('release_sanitizer', ROOT / 'Scripts/sanitize-release-data.py')
    namespace, _ = sanitizer.inferred_identifiers()
    files = checks.repository_files()
    destination.mkdir(parents=True)
    count = 0
    for name in files:
        source = ROOT / name
        if not source.is_file():
            continue
        if source.is_symlink() or not source.resolve().is_relative_to(ROOT):
            raise SystemExit('Refusing a symlink or a path outside the source tree.')
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        data = source.read_bytes()
        if b'\0' not in data[:8192]:
            try:
                text = data.decode('utf-8')
            except UnicodeDecodeError:
                pass
            else:
                data = public_namespace(text, namespace).encode('utf-8')
        target.write_bytes(data)
        target.chmod(stat.S_IMODE(source.stat().st_mode))
        count += 1
    (destination / 'SOURCE_SNAPSHOT.md').write_text(
        '# 开源源码快照\n\n'
        '此副本不包含原仓库 Git 历史、构建缓存、模型权重、node_modules 或隐私备份。\n\n'
        '应用身份统一使用 `com.example.Nuvex` 和 `com.example.NuvexMac`；'
        '安装前请按自己的签名需求设置 Bundle ID。\n\n'
        '日志中的个人路径和标识已匿名化；截图已清除附加元数据，图像内容保持不变。'
        '预编译库仅修改经结构验证的只读诊断路径，代码段和符号表保持不变。\n\n'
        '公开发布时请从此目录创建新仓库，不要复制原开发仓库的 `.git`。'
        '检查和复现方式见 `Docs/PrivacyReview.md`。\n', encoding='utf-8'
    )
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as output:
        for path in sorted(destination.rglob('*')):
            if not path.is_file():
                continue
            info = zipfile.ZipInfo(str(Path(destination.name) / path.relative_to(destination)), (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (stat.S_IMODE(path.stat().st_mode) | stat.S_IFREG) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            output.writestr(info, path.read_bytes())
    print(f'Exported {count} files and a snapshot notice.')
    print('Source directory:', destination)
    print('Archive:', archive)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
