"""Fetch and verify the pinned Killfield runtime and build the local C ABI."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.neural.killfield_assets import (BRIDGE, BUILD_RECEIPT, COMMIT, REPOSITORY, TARGET,
                                       UPSTREAM, bridge_identity, digest, pins, verified, verify_bridge)


def fetch(pin):
    def one(name):
        dest = UPSTREAM / name
        if dest.exists():
            verified(name, pin)
            return
        url = f'https://raw.githubusercontent.com/{REPOSITORY}/{COMMIT}/{name}'
        with urlopen(url, timeout=45) as remote:
            data = remote.read(pin[name]['bytes'] + 1)
        if digest(data) != pin[name]:
            raise ValueError(f'Killfield asset {name} failed the pinned checksum')
        dest.parent.mkdir(parents=True, exist_ok=True)
        temporary = dest.with_name(dest.name + f'.{os.getpid()}.part')
        try:
            temporary.write_bytes(data)
            temporary.replace(dest)
        finally:
            temporary.unlink(missing_ok=True)

    with ThreadPoolExecutor(max_workers=4) as worker:
        list(worker.map(one, pin))


def compile_bridge():
    rust = ROOT / 'vendor' / 'toolchains' / 'rust'
    local_cargo = rust / 'cargo' / 'bin' / ('cargo.exe' if sys.platform == 'win32' else 'cargo')
    environment = os.environ.copy()
    if local_cargo.is_file():
        cargo = str(local_cargo)
        environment.update(RUSTUP_HOME=str(rust / 'rustup'), CARGO_HOME=str(rust / 'cargo'))
    else:
        cargo = shutil.which('cargo')
    if not cargo:
        raise FileNotFoundError('A Rust toolchain with Cargo is required to build the Killfield bridge.')
    cargo_cmd = [cargo, 'build', '--offline', '--release', '--locked', '--manifest-path',
                 str(BRIDGE / 'Cargo.toml'), '--target-dir', str(TARGET)]
    subprocess.run(cargo_cmd, env=environment, cwd=ROOT, check=True)
    sibling = Path(cargo).with_name('rustc.exe' if sys.platform == 'win32' else 'rustc')
    rustc = environment.get('RUSTC') or (str(sibling) if sibling.is_file() else 'rustc')
    compiler = subprocess.check_output([rustc, '--version'], env=environment, cwd=ROOT, text=True).strip()
    data = {'identity': bridge_identity(), 'compiler': compiler}
    temporary = BUILD_RECEIPT.with_name(BUILD_RECEIPT.name + f'.{os.getpid()}.part')
    try:
        temporary.write_text(json.dumps(data, indent=2) + '\n', encoding='utf8')
        temporary.replace(BUILD_RECEIPT)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--download-only', action='store_true', help='Fetch assets without building.')
    modes.add_argument('--verify', action='store_true', help='Verify existing assets and build without fetching.')
    args = parser.parse_args()
    pin = pins()
    if args.verify:
        for name in pin:
            verified(name, pin)
    else:
        fetch(pin)
        if not args.download_only:
            compile_bridge()

    result = {'repository': REPOSITORY, 'commit': COMMIT, 'files_verified': len(pin),
              'upstream_source_license': 'MIT', 'upstream_license_sha256': pin['LICENSE']['sha256']}
    if not args.download_only:
        from src.neural.external_league import checkpoint_parity

        parity = checkpoint_parity()
        if parity['action'] != parity['upstream_action'] or not parity['max_absolute_logit_error'] < 2e-5:
            raise ValueError('Hybrid inference failed the upstream checkpoint parity fixture')
        result.update(native_build=verify_bridge(), checkpoint_parity=parity)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
