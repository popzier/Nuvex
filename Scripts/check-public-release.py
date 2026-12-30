#!/usr/bin/env python3
"""Check release inputs without printing potential credential values.

This is a lightweight heuristic check, not a replacement for reviewing history
and private data before publishing. It does not change files or Git history.
"""
import argparse
import importlib.util
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = (
    'README.md', 'LICENSE', 'CONTRIBUTING.md', 'SECURITY.md',
    'THIRD_PARTY_NOTICES.md', 'MODEL_LICENSES.md', 'Core/Resources/Apache-2.0.txt', 'Docs/Development.md', 'Docs/Usage.md',
    'Docs/Inference.md', 'Apps/iOS/Nuvex.xcodeproj/project.pbxproj',
    'Apps/macOS/NuvexMac.xcodeproj/project.pbxproj',
    'Apps/macOS/NuvexMac.xcodeproj/xcshareddata/xcschemes/NuvexMac.xcscheme',
    'Apps/macOS/build-resources.sh', 'Apps/macOS/AppIcon.png', 'Apps/macOS/Info.plist',
    'Core/Resources/Pi-LICENSE.txt', 'Core/Resources/TypeBox-LICENSE.txt', 'Vendor/llama-LICENSE.txt',
)
CREDENTIALS = (
    ('private key', re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----')),
    ('API key', re.compile(r'\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{32,}\b')),
    ('GitHub token', re.compile(r'\bgh[pousr]_[A-Za-z0-9]{36,}\b')),
    ('GitHub fine-grained token', re.compile(r'\bgithub_pat_[A-Za-z0-9_]{40,}\b')),
    ('AWS access key ID', re.compile(r'\b(?:AKIA|ASIA)[A-Z0-9]{16}\b')),
)
PRIVATE_SUFFIXES = {'.p12', '.p8', '.pfx', '.mobileprovision', '.key', '.pem'}
LINK = re.compile(r'!?\[[^\]]*\]\(([^\s)]+)\)')


def find_credentials(text):
    """Return locations and categories only; never include matched values."""
    for number, line in enumerate(text.splitlines(), 1):
        for label, pattern in CREDENTIALS:
            if pattern.search(line):
                yield number, label


def repository_files():
    git_root = subprocess.run(['git', 'rev-parse', '--show-toplevel'], cwd=ROOT,
                              capture_output=True, text=True, check=False)
    if git_root.returncode != 0 or Path(git_root.stdout.strip()).resolve() != ROOT:
        excluded = {'.git', '.build', 'Models', 'node_modules', 'DerivedData', '__pycache__'}
        return sorted(str(p.relative_to(ROOT)) for p in ROOT.rglob('*')
                      if p.is_file() and not excluded.intersection(p.relative_to(ROOT).parts))
    result = subprocess.check_output(
        ['git', 'ls-files', '-z', '--cached', '--others', '--exclude-standard'], cwd=ROOT
    )
    return sorted(set(result.decode().split('\0')) - {''})


def scan_worktree():
    errors = []
    count = 0
    for name in repository_files():
        path = ROOT / name
        if not path.is_file():
            continue  # Renamed or deleted files can still be in Git's index.
        if path.is_symlink():
            errors.append(f'{name}: review symlink before release')
            continue
        if path.suffix.lower() in PRIVATE_SUFFIXES or (
            path.name.startswith('.env') and path.name != '.env.example'
        ):
            errors.append(f'{name}: private configuration or signing file is included')
            continue
        if path.stat().st_size > 100 * 1024 * 1024:
            errors.append(f'{name}: file exceeds 100 MiB; review distribution method')
            continue
        data = path.read_bytes()
        if b'\0' in data[:8192]:
            continue
        try:
            text = data.decode('utf-8')
        except UnicodeDecodeError:
            continue
        count += 1
        errors.extend(f'{name}:{line}: possible {label}' for line, label in find_credentials(text))
        if name.startswith('Scripts/') and path.suffix in {'.sh', '.py'}:
            if re.search(r'\b[0-9A-Fa-f]{8}-[0-9A-Fa-f]{16}\b', text):
                errors.append(f'{name}: hardcoded physical device identifier')
    for name in REQUIRED:
        if not (ROOT / name).is_file():
            errors.append(f'{name}: required release document or project is missing')
    for name in REQUIRED:
        path = ROOT / name
        if path.suffix != '.md' or not path.is_file():
            continue
        for target in LINK.findall(path.read_text()):
            if target.startswith(('#', '/')) or re.match(r'[a-zA-Z][a-zA-Z0-9+.-]*:', target):
                continue
            target = unquote(target.split('#', 1)[0])
            if target and not (path.parent / target).exists():
                errors.append(f'{name}: missing local link target {target}')
    spec = importlib.util.spec_from_file_location('release_artifacts', ROOT / 'Scripts/sanitize-release-data.py')
    artifacts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(artifacts)
    namespace, teams = artifacts.inferred_identifiers()
    for name in repository_files():
        path = ROOT / name
        if not path.is_file() or path.is_symlink():
            continue
        if name.startswith('Docs/'):
            data = path.read_bytes()
            if path.suffix.lower() == '.png':
                cleaned, _ = artifacts.strip_png_metadata(data)
            else:
                try:
                    text = data.decode('utf-8')
                except UnicodeDecodeError:
                    continue
                cleaned = artifacts.sanitize_text(text, namespace, teams, str(ROOT))[0].encode('utf-8')
            if cleaned != data:
                errors.append(f'{name}: private artifact data or removable image metadata remains')
        elif name.startswith('Vendor/') and path.suffix == '.a':
            data = path.read_bytes()
            cleaned, _ = artifacts.sanitize_archive(data)
            if cleaned != data:
                errors.append(f'{name}: local paths remain in diagnostic strings')
    return count, errors


def scan_history():
    git_root = subprocess.run(['git', 'rev-parse', '--show-toplevel'], cwd=ROOT,
                              capture_output=True, text=True, check=False)
    if git_root.returncode != 0 or Path(git_root.stdout.strip()).resolve() != ROOT:
        print('No Git history is attached to this source snapshot.')
        return []
    errors = []
    current = '(unknown file)'
    process = subprocess.Popen(
        ['git', 'log', '--all', '--format=', '--no-ext-diff', '-p'],
        cwd=ROOT, stdout=subprocess.PIPE, text=True, errors='replace',
    )
    assert process.stdout is not None
    for line in process.stdout:
        if line.startswith('+++ b/'):
            current = line[6:].strip()
        if line.startswith('+') and not line.startswith('+++'):
            for _, label in find_credentials(line[1:]):
                errors.append(f'Git history: {current}: possible {label}')
            if re.search(r'/(?:Users|home)/[^\s/"\x27\x00]+', line):
                errors.append(f'Git history: {current}: local home path')
            if re.search(r'\b[0-9A-Fa-f]{8}-[0-9A-Fa-f]{16}\b', line):
                errors.append(f'Git history: {current}: physical device identifier')
    if process.wait() != 0:
        errors.append('Git history: git log failed')
    metadata = subprocess.run(['git', 'log', '--all', '--format=%ae%n%ce'], cwd=ROOT,
                              capture_output=True, text=True, check=False)
    for email in metadata.stdout.splitlines():
        if '@' in email and not email.endswith(('@example.com', '@example.org', '@users.noreply.github.com')):
            errors.append('Git history: author or committer email requires privacy review')
    return sorted(set(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history', action='store_true', help='also inspect added text in Git history')
    args = parser.parse_args()
    count, errors = scan_worktree()
    if args.history:
        errors.extend(scan_history())
    if errors:
        print('\n'.join(errors))
        return 1
    print(f'Release checks passed for {count} text files' + (' and available Git history.' if args.history else '.'))
    print('Review logs, screenshots and private data manually before publishing.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
