#!/usr/bin/env python3
"""Resolve checked-in target source lists; all paths are relative to the repository root."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sources(target):
    targets = json.loads((ROOT / 'Build/targets.json').read_text())['targets']
    if target not in targets:
        raise ValueError('Unknown build target: ' + target)
    paths = set()
    for pattern in targets[target]['sources']:
        matches = [p for p in ROOT.glob(pattern) if p.is_file()]
        if not matches:
            raise ValueError('Source pattern has no files: ' + pattern)
        paths.update(str(p.relative_to(ROOT)) for p in matches)
    return sorted(paths)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target')
    args = parser.parse_args()
    try:
        print('\n'.join(sources(args.target)))
    except ValueError as error:
        parser.error(str(error))
