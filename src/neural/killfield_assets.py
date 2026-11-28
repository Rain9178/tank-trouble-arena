"""Immutable identities for the upstream Killfield assets and local bridge."""
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
REPOSITORY = 'Cichlider/killfield'
COMMIT = '8577ce03532377d649412205de42f8c5f1c65564'
UPSTREAM = ROOT / 'vendor' / 'killfield' / COMMIT
TARGET = UPSTREAM.parent / 'target'
BRIDGE = ROOT / 'tools' / 'killfield_bridge'
BUILD_RECEIPT = TARGET / 'build-identity.json'
CHECKPOINT = 'viewer/assets/hybrid.bin'
MODEL = 'viewer/assets/hybrid.json'
PARITY = 'viewer/assets/hybrid-parity.json'
LIBRARY = TARGET / 'release' / {
    'win32': 'tta_killfield_bridge.dll', 'darwin': 'libtta_killfield_bridge.dylib',
}.get(sys.platform, 'libtta_killfield_bridge.so')


def digest(data):
    return {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}


def pins():
    pin = json.loads((BRIDGE / 'upstream.json').read_bytes())
    if (pin['repository'], pin['commit']) != (REPOSITORY, COMMIT):
        raise ValueError('Killfield source pin does not match this adapter')
    return pin['files']


def verified(name, pin):
    try:
        data = (UPSTREAM / name).read_bytes()
    except FileNotFoundError as err:
        raise FileNotFoundError(f'Killfield asset {name} is missing. Run tools/fetch_killfield.py.') from err
    if digest(data) != pin[name]:
        raise ValueError(f'Killfield asset {name} failed the pinned checksum')
    return data


def bridge_identity():
    return {
        'upstream_manifest': digest((BRIDGE / 'upstream.json').read_bytes()),
        'rust_manifest': digest((BRIDGE / 'Cargo.toml').read_bytes()),
        'rust_lock': digest((BRIDGE / 'Cargo.lock').read_bytes()),
        'rust_source': digest((BRIDGE / 'src/lib.rs').read_bytes()),
        'native_library': digest(LIBRARY.read_bytes()),
    }


def verify_bridge():
    try:
        actual = bridge_identity()
        receipt = json.loads(BUILD_RECEIPT.read_bytes())
    except FileNotFoundError as err:
        raise FileNotFoundError('Killfield native bridge is missing. Run tools/fetch_killfield.py.') from err
    if receipt['identity'] != actual:
        raise ValueError('Killfield native bridge identity changed. Rebuild with tools/fetch_killfield.py.')
    return receipt
