"""Compare local Hybrid inference with pinned browser policy and WASM inputs."""
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from src.neural.killfield_assets import BRIDGE, CHECKPOINT, MODEL, UPSTREAM, pins, verified
from src.neural.killfield_hybrid import HybridExport


def runtime_parity():
    pin = pins()
    for name in ('viewer/kf_engine.wasm', 'viewer/package.json', 'viewer/src/hybrid.js'):
        verified(name, pin)
    policy = HybridExport(verified(MODEL, pin), verified(CHECKPOINT, pin))
    environment = dict(os.environ, TTA_KILLFIELD_PIN_DIR=str(UPSTREAM))
    result = subprocess.check_output(['node', str(BRIDGE / 'upstream-runtime.mjs')],
                                     env=environment, text=True, timeout=15)
    samples = json.loads(result)
    mask = np.array([sample['mask'] for sample in samples], dtype=bool)
    actual = policy.logits([sample['observation'] for sample in samples], mask)
    expected = np.array([sample['logits'] for sample in samples], dtype=np.float32)
    return {'samples': len(samples), 'live_bullet_samples': int(mask.any(axis=1).sum()),
            'action_mismatches': int(np.count_nonzero(actual.argmax(axis=1) != [s['action'] for s in samples])),
            'max_absolute_logit_error': float(np.max(np.abs(actual - expected))),
            'browser_wasm_sha256': pin['viewer/kf_engine.wasm']['sha256'],
            'browser_policy_sha256': pin['viewer/src/hybrid.js']['sha256']}


if __name__ == '__main__':
    evidence = runtime_parity()
    print(json.dumps(evidence, indent=2))
    if (evidence['samples'] != 12 or evidence['action_mismatches'] or not evidence['live_bullet_samples'] or
            not evidence['max_absolute_logit_error'] < 2e-5):
        raise SystemExit('Killfield browser runtime parity failed')
