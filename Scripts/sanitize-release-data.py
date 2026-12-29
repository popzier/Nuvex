#!/usr/bin/env python3
"""Sanitize release artifacts while retaining originals only under ignored .build.

Default is read-only. --apply updates Docs artifacts and verified read-only path
strings in Mach-O archive members; it does not rewrite Git history.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import zlib

ROOT = Path(__file__).resolve().parents[1]
BACKUP = ROOT / '.build/privacy-review/originals'
HOME = re.compile(r'/(?:Users|home)/[^\s/"\x27\x00]+')
DEVICE = re.compile(r'\b[0-9A-Fa-f]{8}-[0-9A-Fa-f]{16}\b')
UUID = r'[0-9A-Fa-f]{8}(?:-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12}'
PRIVATE_PNG_CHUNKS = {b'eXIf', b'tEXt', b'zTXt', b'iTXt', b'tIME'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sanitize_text(text, namespace, team_ids=(), repo_path=None):
    counts = Counter()
    def substitute(pattern, replacement, category):
        nonlocal text
        text, count = re.subn(pattern, replacement, text)
        counts[category] += count
    if repo_path:
        substitute(re.escape(repo_path), '<REPO_ROOT>', 'repository_path')
    substitute(HOME, '<HOME>', 'home_path')
    substitute(DEVICE, '<DEVICE_ID>', 'physical_device')
    if namespace:
        substitute(re.escape(namespace) + r'(?=\.)', 'com.example', 'application_namespace')
    substitute(r'(CoreSimulator/Devices/)' + UUID, r'\1<SIMULATOR_ID>', 'simulator_path')
    substitute(r'((?:Bundle/Application|Data/Application)/)' + UUID,
               r'\1<APP_INSTALL_ID>', 'installation_path')
    substitute(r'Apple (?:Development|Distribution):[^\r\n]+',
               'Apple Development: <DEVELOPER>', 'signing_identity')
    for value in team_ids:
        substitute(re.escape(value), 'YOUR_TEAM_ID', 'development_team')
    return text, {key: value for key, value in counts.items() if value}


def png_chunks(data):
    if not data.startswith(b'\x89PNG\r\n\x1a\n'):
        raise ValueError('Not a PNG')
    offset = 8
    while offset < len(data):
        if offset + 12 > len(data):
            raise ValueError('Truncated PNG chunk')
        length = struct.unpack_from('>I', data, offset)[0]
        end = offset + length + 12
        if end > len(data):
            raise ValueError('Truncated PNG data')
        kind = data[offset + 4:offset + 8]
        payload = data[offset + 8:end - 4]
        crc = struct.unpack_from('>I', data, end - 4)[0]
        if zlib.crc32(kind + payload) & 0xffffffff != crc:
            raise ValueError('PNG checksum mismatch')
        yield kind, payload, data[offset:end]
        offset = end
    if offset != len(data):
        raise ValueError('Invalid PNG length')


def strip_png_metadata(data):
    chunks = list(png_chunks(data))
    removed = Counter(kind.decode() for kind, _, _ in chunks if kind in PRIVATE_PNG_CHUNKS)
    result = data[:8] + b''.join(raw for kind, _, raw in chunks if kind not in PRIVATE_PNG_CHUNKS)
    # IHDR, palettes, color profiles, pixel data, and all other chunks are byte-identical.
    assert [part for part in chunks if part[0] not in PRIVATE_PNG_CHUNKS] == list(png_chunks(result))
    return result, dict(removed)


def macho_string_sections(data):
    """Yield only permitted string section ranges from little-endian 64-bit objects."""
    if data[:4] != b'\xcf\xfa\xed\xfe':
        return
    _, _, _, filetype, commands, command_bytes, _, _ = struct.unpack_from('<IiiIIIII', data)
    if filetype != 1:  # MH_OBJECT only, not executable images.
        raise ValueError('Archive member is not a relocatable Mach-O object')
    offset = 32
    if offset + command_bytes > len(data):
        raise ValueError('Invalid Mach-O load commands')
    for _ in range(commands):
        command, size = struct.unpack_from('<II', data, offset)
        if size < 8 or offset + size > len(data):
            raise ValueError('Invalid Mach-O command')
        if command == 0x1d:
            raise ValueError('Refusing to modify a signed Mach-O member')
        if command == 0x19:  # LC_SEGMENT_64
            sections = struct.unpack_from('<I', data, offset + 64)[0]
            if 72 + sections * 80 > size:
                raise ValueError('Invalid Mach-O sections')
            for i in range(sections):
                fields = struct.unpack_from('<16s16sQQIIIIIIII', data, offset + 72 + i * 80)
                name, segment, _, length, start = fields[:5]
                name, segment = name.rstrip(b'\0'), segment.rstrip(b'\0')
                permitted = (segment == b'__TEXT' and name == b'__cstring') or (
                    segment == b'__DWARF' and name in {b'__debug_str', b'__debug_line_str'}
                )
                if permitted:
                    if start + length > len(data):
                        raise ValueError('Invalid Mach-O string section')
                    yield start, start + length
        offset += size


def archive_string_ranges(data):
    if not data.startswith(b'!<arch>\n'):
        raise ValueError('Not a static archive')
    offset = 8
    while offset < len(data):
        header = data[offset:offset + 60]
        if len(header) != 60 or header[58:] != b'`\n':
            raise ValueError('Invalid archive member')
        length = int(header[48:58].strip())
        name = header[:16].strip()
        start = offset + 60
        end = start + length
        if end > len(data):
            raise ValueError('Truncated archive')
        if name.startswith(b'#1/'):
            start += int(name[3:])
        for first, last in macho_string_sections(data[start:end]):
            yield start + first, start + last
        offset = end + (length % 2)
    if offset != len(data):
        raise ValueError('Invalid archive padding')


def sanitize_archive(data):
    ranges = list(archive_string_ranges(data))
    pattern = re.compile(rb'/(?:Users|home)/[^\s/"\x27\x00]+')
    matches = list(pattern.finditer(data))
    if not matches:
        return data, {}
    result = bytearray(data)
    changed = set()
    for match in matches:
        if not any(first <= match.start() and match.end() <= last for first, last in ranges):
            raise ValueError('A local path occurs outside verified read-only string sections')
        prefix = b'/build/user' if len(match[0]) >= 11 else b'/user'
        replacement = prefix.ljust(len(match[0]), b'_')
        result[match.start():match.end()] = replacement
        changed.update(range(match.start(), match.end()))
    result = bytes(result)
    assert len(data) == len(result)
    # No executable bytes, relocation records, symbol tables or headers can change.
    assert all(i in changed for i, (a, b) in enumerate(zip(data, result)) if a != b)
    assert not pattern.search(result)
    return result, {'diagnostic_path': len(matches)} if matches else {}


def inferred_identifiers():
    project = (ROOT / 'Apps/iOS/Nuvex.xcodeproj/project.pbxproj').read_text()
    bundle = re.search(r'PRODUCT_BUNDLE_IDENTIFIER = ([\w.]+);', project)[1]
    namespace = bundle.rsplit('.', 1)[0]
    team_ids = set()
    git_root = subprocess.run(['git', 'rev-parse', '--show-toplevel'], cwd=ROOT,
                              capture_output=True, text=True, check=False)
    historical = ''
    if git_root.returncode == 0 and Path(git_root.stdout.strip()).resolve() == ROOT:
        historical = subprocess.run(
            ['git', 'show', 'HEAD:Scripts/Native/Phone/build-app.sh'], cwd=ROOT,
            capture_output=True, text=True, check=False,
        ).stdout
    team_ids.update(re.findall(r'DEVELOPMENT_TEAM:-([A-Z0-9]{10})', historical))
    return namespace, team_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true', help='apply changes, backing up originals under .build')
    args = parser.parse_args()
    namespace, teams = inferred_identifiers()
    changes = []
    files = sorted((ROOT / 'Docs').rglob('*'))
    files += [ROOT / 'Vendor' / platform / 'libllama.a' for platform in ['iphoneos', 'iphonesimulator']]
    for path in files:
        if not path.is_file() or path.is_symlink():
            continue
        original = path.read_bytes()
        if path.suffix.lower() == '.png':
            updated, counts = strip_png_metadata(original)
        elif path.suffix == '.a':
            updated, counts = sanitize_archive(original)
        else:
            try:
                text = original.decode('utf-8')
            except UnicodeDecodeError:
                continue
            text, counts = sanitize_text(text, namespace, teams, str(ROOT))
            updated = text.encode('utf-8')
        if original == updated:
            continue
        name = path.relative_to(ROOT)
        if args.apply:
            backup = BACKUP / name
            backup.parent.mkdir(parents=True, exist_ok=True)
            if not backup.exists():
                backup.write_bytes(original)
            path.write_bytes(updated)
        changes.append({'path': str(name), 'categories': counts,
                        'before_sha256': sha(original), 'after_sha256': sha(updated)})
    directory = ROOT / '.build/privacy-review'
    directory.mkdir(parents=True, exist_ok=True)
    report = directory / ('applied.json' if args.apply else 'candidates.json')
    report.write_text(json.dumps(changes, indent=2) + '\n')
    print(('Sanitized' if args.apply else 'Would sanitize'), len(changes), 'files.')
    for change in changes:
        print(change['path'], change['categories'])
    print('Originals are retained only under ignored .build/privacy-review/originals when applying.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
