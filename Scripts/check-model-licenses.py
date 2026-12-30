#!/usr/bin/env python3
"""Compare the download catalog with reviewed sources and notices, without network access."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / 'Core/Resources/Weights.json'
LICENSE = ROOT / 'Core/Resources/Apache-2.0.txt'
# SHA-256 of https://www.apache.org/licenses/LICENSE-2.0.txt
APACHE_SHA256 = 'cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30'

# Review the base license AND each quantizer's pinned model card before changing this list.
REVIEWED = {
    'Qwen4-35B-A3B': [
        ('Unsloth', '294ca79bf6aa31757eff9dd25b8598100f86d8a9'),
        ('QMint AI', '7acd7297d85b72626b40b06462dd290f5ade15d2'),
    ],
    'Qwen3.5-0.8B': [('Unsloth', '88467eb7c8e3b6e7894c794f373050d4dbc6ae8a')],
    'Qwen3.5-2B': [('Unsloth', '90057e31161eb95cc0bc1413c4f53b44de9b49c8')],
}
PUBLISHERS = {
    'Unsloth': 'https://modelscope.cn/models/unsloth',
    'QMint AI': 'https://huggingface.co/qmint-ai',
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def reviewed_notices(catalog):
    """Produce the exact public record expected for the reviewed files."""
    require(isinstance(catalog, list) and catalog, 'Missing model catalog')
    seen = set()
    notices = []
    for model in catalog:
        name = model['title']
        require(name in REVIEWED, 'Unreviewed base model. Check upstream terms before adding it.')
        require(model['id'] and model['id'] not in seen and name not in seen, f'{name}: duplicate or missing identity')
        seen.update((model['id'], name))
        base = f'https://huggingface.co/Qwen/{name}'
        require(model['baseModel'] == base and model['license'] == 'Apache-2.0', f'{name}: unapproved base or license')
        require(model['quant'].strip() and model['modification'].strip(), f'{name}: missing quantization notice')
        require(len(model['files']) == len(REVIEWED[name]), f'{name}: unexpected shard count')
        notices.extend([f'## [{name}]({base})', '', f"**{model['quant']}** · [Apache-2.0]({base}/blob/main/LICENSE)",
                        '', model['modification'], ''])
        for file, (publisher, revision) in zip(model['files'], REVIEWED[name]):
            repo = f'{PUBLISHERS[publisher]}/{name}-GGUF'
            prefix = f'{repo}/resolve/{revision}/'
            require(file['publisher'] == publisher and file['license'] == 'Apache-2.0', f'{name}: unapproved publisher or license')
            require(file['url'].startswith(prefix), f'{name}: unreviewed repository or revision')
            path = file['url'][len(prefix):]
            require(re.fullmatch(r'[\w.-]+(/[\w.-]+)*\.gguf', path) and '..' not in path, f'{name}: invalid upstream path')
            require(re.fullmatch(r'[0-9a-f]{64}', file['sha256']), f'{name}: invalid SHA-256')
            if publisher == 'Unsloth':
                card = f'https://modelscope.cn/api/v1/models/unsloth/{name}-GGUF/repo?Revision={revision}&FilePath=README.md'
            else:
                card = f'{repo}/blob/{revision}/README.md'
            notices.extend([f'- [{publisher}]({repo}) · [模型卡 {revision[:8]}]({card}) · {file["license"]}',
                            f'  - 上游文件 `{path}`',
                            f'  - SHA-256 `{file["sha256"]}`'])
        notices.append('')
    return '\n'.join(notices)


def check(catalog, notice, license_text):
    require(hashlib.sha256(license_text).hexdigest() == APACHE_SHA256, 'Missing or modified Apache-2.0 license')
    expected = reviewed_notices(catalog)
    require(notice.partition('<!-- reviewed-models -->\n')[2] == expected, 'MODEL_LICENSES.md does not match the reviewed catalog')


def check_bundle(app, platform):
    resources = app / 'Contents/Resources' if platform == 'macos' else app
    files = {
        'Weights.json': CATALOG,
        'Apache-2.0.txt': LICENSE,
        'llama-LICENSE.txt': ROOT / 'Vendor/llama-LICENSE.txt',
        ('Nuvex-LICENSE.txt' if platform == 'macos' else 'LICENSE'): ROOT / 'LICENSE',
    }
    if platform == 'ios':
        for name in ('Pi-LICENSE.txt', 'TypeBox-LICENSE.txt'):
            files[name] = ROOT / 'Core/Resources' / name
        for name in ('LICENSE', 'examples/fonts/LICENSE', 'examples/fonts/droid/NOTICE', 'examples/fonts/ttf/README.md'):
            files['three/' + name] = ROOT / 'Core/GameRuntime/Bundled/three' / name
    for name, source in files.items():
        bundled = resources / name
        require(bundled.is_file() and bundled.read_bytes() == source.read_bytes() and source.stat().st_size,
                f'{platform}: missing or stale bundled resource {name}')
    print(f'Checked {len(files)} bundled resources for {platform}.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--print-notices', action='store_true', help='Print the reviewed Markdown section for manual review')
    mode.add_argument('--ios', type=Path, metavar='APP')
    mode.add_argument('--macos', type=Path, metavar='APP')
    args = parser.parse_args()
    try:
        catalog = json.loads(CATALOG.read_text(encoding='utf-8'))
        if args.print_notices:
            print(reviewed_notices(catalog), end='')
        else:
            check(catalog, (ROOT / 'MODEL_LICENSES.md').read_text(encoding='utf-8'), LICENSE.read_bytes())
            print(f'Validated {len(catalog)} models and {sum(len(m["files"]) for m in catalog)} GGUF sources.')
            if args.ios or args.macos:
                check_bundle(args.ios or args.macos, 'ios' if args.ios else 'macos')
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        sys.exit(f'Model license check failed: {error}')
