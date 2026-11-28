"""Freeze this project’s inference and training code for a reviewable cohort."""
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[2]


def freeze_sources(output,model_paths=()):
    paths=list((ROOT/'src').rglob('*.py'))+list((ROOT/'tools/official_ai').glob('*.py'))+list((ROOT/'tools/official_ai').glob('*.js'))+[ROOT/'tools/train_strong.py',ROOT/'tools/train_neural.py',ROOT/'tools/neural_dataset.py',ROOT/'tools/evaluate_neural_sim.py',ROOT/'tools/fighting_idle.py',ROOT/'configs/strong-ai.json',ROOT/'configs/neural-ai.json']+list((ROOT/'models/neural').glob('*.npz'))
    manifest={}
    paths+=list(map(Path,model_paths))+[ROOT/'tools/stream_records.py',ROOT/'tools/resource_budget.py',ROOT/'configs/local-agent.json']+list((ROOT/'tools/agents').glob('*.py'))
    for path in paths:
        path=path.resolve()
        if not path.exists():continue
        relative=path.relative_to(ROOT);raw=path.read_bytes();manifest[str(relative)]=hashlib.sha256(raw).hexdigest()
        target=output/'source'/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(raw)
    (output/'source_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    return manifest
