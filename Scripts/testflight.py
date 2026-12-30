#!/usr/bin/env python3
"""Archive and upload Nuvex from a trusted Mac using an App Store Connect team key."""
import argparse
import json
import os
from pathlib import Path
import plistlib
import re
import stat
import subprocess
import tempfile
from uuid import UUID

ROOT = Path(__file__).resolve().parents[1]
HOME = Path.home() / 'Library/Application Support/Nuvex/TestFlight'
TARGET = HOME / 'target.json'
AUTH = HOME / 'auth.json'
PROJECT = ROOT / 'Apps/iOS/Nuvex.xcodeproj'


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def private_path(path, directory=False):
    s = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    require(kind(s.st_mode) and s.st_uid == os.getuid() and not (s.st_mode & 0o077),
            f'Check owner and permissions on {path.name} (700 for folders, 600 for files).')


def save_config(path, data):
    with tempfile.NamedTemporaryFile(dir=HOME, mode='w', delete=False) as f:
        json.dump(data, f)
    os.replace(f.name, path)


def read_config(path):
    require(path.is_file(), 'Missing TestFlight ' + path.stem + ' configuration.')
    private_path(path)
    return json.loads(path.read_text())


def inspect_archive(path, target=None):
    path = path.expanduser().resolve()
    require(path.suffix == '.xcarchive', 'Expected an Xcode archive.')
    props = plistlib.loads((path / 'Info.plist').read_bytes())['ApplicationProperties']
    require(props['ApplicationPath'] == 'Applications/Nuvex.app', 'Unexpected archive product.')
    app = path / 'Products/Applications/Nuvex.app'
    info = plistlib.loads((app / 'Info.plist').read_bytes())
    for field in ('CFBundleIdentifier', 'CFBundleVersion', 'CFBundleShortVersionString'):
        require(info[field] == props[field], 'Inconsistent archive metadata.')
    require(info['CFBundleSupportedPlatforms'] == ['iPhoneOS'], 'Expected iOS device archive.')
    if target:
        require(props['Team'] == target['team'] and props['CFBundleIdentifier'] == target['bundle'],
                'Archive is for a different Apple team or app.')
    subprocess.run(['codesign', '--verify', '--deep', '--strict', app], check=True)
    signing = subprocess.run(['codesign', '-dv', '--verbose=4', app], check=True,
                             capture_output=True, text=True).stderr.splitlines()
    require('TeamIdentifier=' + props['Team'] in signing and
            'Identifier=' + props['CFBundleIdentifier'] in signing, 'Unexpected code signature.')
    print(f"Nuvex v{props['CFBundleShortVersionString']} build {props['CFBundleVersion']}: signature OK", flush=True)
    return props


def install_key(source, issuer):
    source = source.expanduser()
    match = re.fullmatch(r'AuthKey_([A-Z0-9]{10})\.p8', source.name)
    require(match and not source.is_symlink() and source.is_file(), 'Select the original AuthKey_<ID>.p8 file.')
    require(not source.resolve().is_relative_to(ROOT), 'Keep the key outside the repository.')
    key_id = match[1]
    issuer = str(UUID(issuer))
    key = HOME / source.name
    require(not key.exists(), 'Key already installed. No changes made.')
    require(source.stat().st_size < 16384, 'Unexpected key size.')
    # Let Apple validate the signing key locally. Never print or save the JWT.
    result = subprocess.run(['xcrun', 'altool', '--generate-jwt', '--api-key', key_id,
                             '--api-issuer', issuer, '--p8-file-path', source.resolve()],
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    require(result.returncode == 0, 'Apple tooling could not sign with this key.')
    with key.open('xb') as dst:
        dst.write(source.read_bytes())
    private_path(key)
    save_config(AUTH, {'id': key_id, 'issuer': issuer})
    print('Key installed locally. Use status to verify Apple access.')


def credentials():
    auth = read_config(AUTH)
    key_id = auth['id']
    require(re.fullmatch(r'[A-Z0-9]{10}', key_id), 'Invalid Key ID.')
    key = HOME / f'AuthKey_{key_id}.p8'
    private_path(key)
    return key, key_id, str(UUID(auth['issuer']))


def xcode_auth():
    path, key_id, issuer = credentials()
    return ['-allowProvisioningUpdates', '-authenticationKeyPath', path,
            '-authenticationKeyID', key_id, '-authenticationKeyIssuerID', issuer]


def upload(path, target):
    # Fail on duplicate numbers rather than silently choosing a different release.
    options = dict(method='app-store-connect', destination='upload', signingStyle='automatic',
                   teamID=target['team'], manageAppVersionAndBuildNumber=False, uploadSymbols=True)
    with tempfile.TemporaryDirectory(prefix='nuvex-export-') as folder:
        plist = Path(folder) / 'ExportOptions.plist'
        plist.write_bytes(plistlib.dumps(options))
        subprocess.run(['xcodebuild', '-exportArchive', '-archivePath', path,
                        '-exportOptionsPlist', plist, '-exportPath', Path(folder) / 'export',
                        *xcode_auth()], cwd=ROOT, check=True,
                       # Xcode's rsync requires its system counterpart for extended attributes.
                       env={**os.environ, 'PATH': '/usr/bin:/bin:/usr/sbin:/sbin'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('init', 'check', 'archive', 'upload', 'status'):
        cmd = commands.add_parser(name)
        cmd.add_argument('archive', type=Path)
        if name == 'init':
            cmd.add_argument('--apple-id', required=True, help='Numeric App Store Connect application ID')
        if name == 'archive':
            cmd.add_argument('--build', required=True, help='New numeric CFBundleVersion')
        if name == 'status':
            cmd.add_argument('--wait', action='store_true')
    cmd = commands.add_parser('configure')
    cmd.add_argument('--issuer', required=True, help='Team key Issuer ID')
    cmd.add_argument('--key', type=Path, required=True, help='Original Apple .p8 file outside the repository')
    args = parser.parse_args()
    os.umask(0o077)
    HOME.mkdir(parents=True, exist_ok=True, mode=0o700)
    private_path(HOME, directory=True)
    require(not HOME.resolve().is_relative_to(ROOT), 'Do not store credentials inside this repository.')
    if args.command == 'configure':
        install_key(args.key, args.issuer)
        return
    path = args.archive.expanduser().resolve()
    if args.command == 'init':
        require(args.apple_id.isdecimal(), 'Expected numeric Apple ID.')
        props = inspect_archive(path)
        target = dict(team=props['Team'], bundle=props['CFBundleIdentifier'], app=args.apple_id)
        require(not TARGET.exists() or read_config(TARGET) == target, 'Refusing to replace a different target.')
        save_config(TARGET, target)
        print('Local TestFlight target ready.')
        return
    target = read_config(TARGET)
    if args.command == 'archive':
        require(re.fullmatch(r'[1-9][0-9]*', args.build), 'Expected positive build number.')
        require(path.suffix == '.xcarchive' and not path.exists(), 'Choose an unused .xcarchive path.')
        subprocess.run(['xcodebuild', '-quiet', '-project', PROJECT, '-scheme', 'Nuvex',
                        '-configuration', 'Release', '-destination', 'generic/platform=iOS',
                        '-derivedDataPath', ROOT / '.build/testflight/DD', '-archivePath', path,
                        'DEVELOPMENT_TEAM=' + target['team'], 'PRODUCT_BUNDLE_IDENTIFIER=' + target['bundle'],
                        'CURRENT_PROJECT_VERSION=' + args.build, *xcode_auth(), 'archive'], cwd=ROOT, check=True)
    props = inspect_archive(path, target)
    if args.command == 'check':
        credentials()
        print('Local configuration present. Use status for an authenticated check.')
    elif args.command == 'upload':
        upload(path, target)
    elif args.command == 'status':
        key, key_id, issuer = credentials()
        subprocess.run(['xcrun', 'altool', '--build-status', '--apple-id', target['app'],
                        '--bundle-version', props['CFBundleVersion'], '--platform', 'ios',
                        '--bundle-short-version-string', props['CFBundleShortVersionString'],
                        '--api-key', key_id, '--api-issuer', issuer, '--p8-file-path', key,
                        *(['--wait'] if args.wait else [])], check=True, cwd=ROOT)


if __name__ == '__main__':
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(f'{error.cmd[0]} failed (exit {error.returncode}).') from None
    except (OSError, ValueError, KeyError, plistlib.InvalidFileException) as error:
        raise SystemExit(f'Check the archive, key or local configuration ({type(error).__name__}).') from None
