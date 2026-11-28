"""Generate small independent headless teacher sessions for training examples."""
import argparse
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.neural.fast_env import FastArena, maze_layout
from src.neural.rule_lane import RuleLanes
from tools.evaluate_league_neural import scenarios_for
from tools.official_ai.league import write_journal
from tools.stream_records import file_identity


def collect(out, seed, count, lanes, seconds, stride, feature_mode, teacher='proxy-pursuer', gate=None):
    out = Path(out)
    manifest = out.with_suffix('.json')
    if out.suffix != '.npz' or out.exists() or manifest.exists():
        raise FileExistsError('Choose a new dataset path ending in .npz.')
    if (not 4 <= count <= 24 or not 1 <= lanes <= 16 or not 0 < seconds <= 60 or not 1 <= stride <= 20
            or teacher not in ('proxy-pursuer', 'tactical-rule') or (teacher == 'tactical-rule' and lanes > 2)):
        raise ValueError('Invalid bounded teacher session budget.')
    vectors, moves, fires, values, sessions, splits = [], [], [], [], [], []
    training = []
    for session, (map_seed, spawn_seed, cols, rows) in enumerate(scenarios_for(seed, count)):
        layout = maze_layout(cols, rows, map_seed)
        split = int(session % 4 == 3)
        if not split:
            training.append(layout)
        arena = FastArena(lanes, seed=spawn_seed, layouts=[layout], max_seconds=seconds, feature_mode=feature_mode)
        rules = RuleLanes(period=6) if teacher == 'tactical-rule' else None
        rows_and_lanes = []
        for tick in range(math.ceil(seconds / .05)):
            if gate and not gate():
                raise RuntimeError('Teacher aborted before writing due to available resources.')
            active = np.flatnonzero(~arena.done & arena.alive[:, 0])
            if not len(active):
                break
            action = np.zeros(lanes, dtype=np.int64)
            if rules:
                for lane in active:
                    action[lane] = rules.action(lane, lambda: arena.snapshot(int(lane)))
            else:
                action[active] = arena.rule_actions(0, 'pursuer')[active]
            if tick % stride == 0:
                vectors.extend(arena.observe(0)[active])
                moves.extend(action[active] % 9)
                fires.extend(action[active] >= 9)
                rows_and_lanes.extend(active)
            arena.step(np.column_stack((action, arena.rule_actions(1, 'evader'))), return_observation=False)
        known = np.where(arena.done & ~arena.censored, arena.outcome, np.nan)
        values.extend(known[rows_and_lanes])
        sessions.extend([session] * len(rows_and_lanes))
        splits.extend([split] * len(rows_and_lanes))
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix('.npz.part')
    with temporary.open('xb') as stream:
        np.savez_compressed(stream, x=np.asarray(vectors, np.float32), move=np.asarray(moves, np.int64),
                            fire=np.asarray(fires, np.float32), value=np.asarray(values, np.float32),
                            session=np.asarray(sessions, np.int32), split=np.asarray(splits, np.int8),
                            feature_mode=np.array(feature_mode))
    temporary.replace(out)
    report = dict(format='headless-teacher-v1', seed=seed, teacher=teacher, rows=len(vectors),
                  train_rows=splits.count(0), validation_rows=splits.count(1), training_layouts=training,
                  dataset_sha256=file_identity(out)['sha256'], feature_mode=feature_mode,
                  scope='Synthetic standard-shell training. No website access, player data or official replays.')
    write_journal(manifest, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=741)
    parser.add_argument('--count', type=int, default=4)
    parser.add_argument('--lanes', type=int, default=4)
    parser.add_argument('--seconds', type=float, default=20)
    parser.add_argument('--stride', type=int, default=3)
    parser.add_argument('--feature-mode', choices=('navigation', 'direct-opponent'), default='navigation')
    parser.add_argument('--teacher', choices=('proxy-pursuer', 'tactical-rule'), default='proxy-pursuer')
    args = parser.parse_args()
    import msvcrt
    from tools.fighting_idle import FightingIdle
    gate = FightingIdle()
    if not gate():
        raise RuntimeError(f'Worker deferred: {gate.evidence}')
    (ROOT / 'experiments').mkdir(exist_ok=True)
    with (ROOT / 'experiments/official-ai-desktop.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        report = collect(**vars(args), gate=gate)
    print(f'Saved {report["train_rows"]} training and {report["validation_rows"]} validation observations.')


if __name__ == '__main__':
    main()
