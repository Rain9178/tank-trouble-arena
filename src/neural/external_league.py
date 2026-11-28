"""Use pinned Killfield policies as opponents in the approximate FastArena."""
import ctypes
import json
from pathlib import Path
import weakref

import numpy as np

from .features import MOVES
from .killfield_assets import (BUILD_RECEIPT, CHECKPOINT, COMMIT, LIBRARY, MODEL, PARITY,
                               REPOSITORY, UPSTREAM, digest, pins, verified, verify_bridge)
from .killfield_hybrid import OBS_DIM, BULLET_SLOTS, HybridExport


EXTERNAL_SPECS = ('killfield-hybrid', 'killfield-planner')
SOURCE_DT = 1 / 25
ARENA_DT = 1 / 20
UNITS = 5.0  # Killfield reference pixels per FastArena metre, 50 px per 10 m cell.
SOURCE_MOVES = tuple((move, turn) for move in (-1, 0, 1) for turn in (-1, 0, 1))
SOURCE_TO_ARENA = tuple(MOVES.index(move) + 9 * fire for move in SOURCE_MOVES for fire in (0, 1))
ARENA_TO_SOURCE = np.argsort(SOURCE_TO_ARENA)


def killfield_to_arena_action(action):
    if not 0 <= action < len(SOURCE_TO_ARENA):
        raise ValueError('Killfield has 18 actions')
    return SOURCE_TO_ARENA[action]


def project_layout(layout):
    boxes = np.asarray(layout, dtype=np.float64)
    if boxes.ndim != 2 or boxes.shape[1] != 4 or not len(boxes) or not np.isfinite(boxes).all():
        raise ValueError('Killfield needs a finite layout of rectangular walls')
    cols, rows = np.rint(boxes[:, 2:].max(axis=0) / 10).astype(int)
    if not (1 <= cols <= 12 and 1 <= rows <= 10):
        raise ValueError('Killfield schema 24 supports layouts up to 12 by 10 cells')
    extents = boxes[:, 2:] - boxes[:, :2]
    vertical = extents[:, 0] < extents[:, 1]
    thicknesses = extents.min(axis=1)
    if thicknesses[0] <= 0 or not np.allclose(thicknesses, thicknesses[0], atol=1e-4):
        raise ValueError('Killfield projection requires a common wall thickness')
    half = thicknesses[0] / 2
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    strokes = np.column_stack((np.where(vertical, centers[:, 0], boxes[:, 0] + half),
                               np.where(vertical, boxes[:, 1] + half, centers[:, 1]),
                               np.where(vertical, centers[:, 0], boxes[:, 2] - half),
                               np.where(vertical, boxes[:, 3] - half, centers[:, 1]))) * UNITS
    cells = np.zeros((cols, rows, 2), dtype=np.uint8)  # bottom and left edges
    cells[:, -1, 0] = cells[0, :, 1] = 1
    for x in range(cols):
        for y in range(rows):
            px, py = 10 * x + 5, 10 * y + 5
            if y < rows - 1:
                cells[x, y, 0] = np.any(~vertical & (boxes[:, 0] <= px) & (px <= boxes[:, 2]) &
                                        (boxes[:, 1] <= py + 5) & (py + 5 <= boxes[:, 3]))
            if x > 0:
                cells[x, y, 1] = np.any(vertical & (boxes[:, 1] <= py) & (py <= boxes[:, 3]) &
                                        (boxes[:, 0] <= px - 5) & (px - 5 <= boxes[:, 2]))
    return int(cols), int(rows), cells, strokes, half * UNITS


def external_assets_available(require_bridge=False):
    assets = (MODEL, CHECKPOINT, PARITY)
    return (all((UPSTREAM / asset).is_file() for asset in assets) and
            (not require_bridge or (LIBRARY.is_file() and BUILD_RECEIPT.is_file())))


def _checkpoint(pin):
    return HybridExport(verified(MODEL, pin), verified(CHECKPOINT, pin))


def checkpoint_parity():
    pin = pins()
    checkpoint = _checkpoint(pin)
    fixture = json.loads(verified(PARITY, pin))
    actual = checkpoint.logits(fixture['obs'], fixture['mask'], fixture['dodge'])[0]
    return {'max_absolute_logit_error': float(np.max(np.abs(actual - fixture['logits']))),
            'action': int(actual.argmax()), 'upstream_action': fixture['action']}


class _Native:
    def __init__(self):
        lib = ctypes.CDLL(str(LIBRARY))
        p = ctypes.c_void_p
        size, f64, boolean = ctypes.c_size_t, ctypes.c_double, ctypes.c_bool
        functions = {
            'schema': (ctypes.c_uint32, ()),
            'layout': (p, (size, size, p, size, p, f64)), 'layout_free': (None, (p,)),
            'lane': (p, (p, size, boolean)), 'lane_free': (None, (p,)),
            'state': (None, (p, ctypes.c_int64, ctypes.c_int32, boolean, p, size, p)),
            'observation': (None, (p, p)), 'record': (None, (p, ctypes.c_uint16)),
            'plan': (ctypes.c_uint16, (p,)),
        }
        for name, (returns, arguments) in functions.items():
            function = getattr(lib, 'tta_kf_' + name)
            function.restype, function.argtypes = returns, arguments
            setattr(self, name, function)
        if self.schema() != 24:
            raise ValueError('Killfield bridge does not implement Hybrid schema 24')


class _Layout:
    def __init__(self, native, walls):
        cols, rows, cells, strokes, thickness = project_layout(walls)
        self.handle = native.layout(cols, rows, cells.ctypes.data, len(strokes),
                                    strokes.ctypes.data, thickness)
        self._free = weakref.finalize(self, native.layout_free, self.handle)


class _Lane:
    def __init__(self, native, layout, seat, use_planner):
        self.handle = native.lane(layout.handle, seat, use_planner)
        self._free = weakref.finalize(self, native.lane_free, self.handle)
        self.layout = layout
        self.tick = -1
        self.next_decision = 0
        self.action = 8  # upstream neutral
        self.angles = None


def _source_tanks(arena, lane, previous_angles):
    angles = arena.angles[lane].astype(np.float64)
    turns = np.zeros(2) if previous_angles is None else (angles - previous_angles + np.pi) % (2 * np.pi) - np.pi
    velocity = arena.velocity[lane].astype(np.float64)
    if hasattr(arena, 'last_actions'):
        actions = ARENA_TO_SOURCE[arena.last_actions[lane]]
    else:
        ahead = velocity[:, 0] * np.sin(angles) - velocity[:, 1] * np.cos(angles)
        move = (ahead > .05).astype(int) - (ahead < -.05).astype(int)
        turn = (turns > 1e-4).astype(int) - (turns < -1e-4).astype(int)
        actions = 2 * ((move + 1) * 3 + (turn + 1)) + arena.previous_fire[lane]
    return np.column_stack((arena.positions[lane] * UNITS, np.degrees(angles), velocity * (UNITS * SOURCE_DT),
                            np.degrees(turns) * (SOURCE_DT / ARENA_DT), arena.alive[lane],
                            ~arena.previous_fire[lane], actions))


def _source_bullets(arena, lane):
    active = np.flatnonzero(arena.active[lane])
    # Native game appends projectiles on fire. Slots in FastArena can be recycled.
    active = active[np.argsort(-arena.age[lane, active], kind='stable')]
    lifetime = np.clip(np.rint((10 - arena.age[lane, active]) / SOURCE_DT), 0, 250)
    return np.column_stack((arena.bullets[lane, active] * UNITS,
                            arena.bullet_velocity[lane, active] * (UNITS * SOURCE_DT / 7),
                            lifetime, arena.owners[lane, active], arena.deadly[lane, active]))


class _Controller:
    def __init__(self, native, checkpoint, period):
        self.native, self.checkpoint, self.period = native, checkpoint, period
        self.arena = None
        self.layouts, self.lanes = {}, {}
        self.decisions = self.fallback_decisions = 0

    def reset(self, lanes):
        for lane in lanes:
            for side in (0, 1):
                self.lanes.pop((int(lane), side), None)

    def _lane(self, arena, side, lane):
        if arena is not self.arena:
            self.lanes.clear()
            self.layouts.clear()
            self.arena = arena
        layout_id = int(arena.layout_ids[lane])
        if layout_id not in self.layouts:
            self.layouts[layout_id] = _Layout(self.native, arena.layouts[layout_id])
        layout = self.layouts[layout_id]
        tick = round(float(arena.time[lane]) / ARENA_DT)
        state = self.lanes.get((lane, side))
        if state is None or state.layout is not layout or tick < state.tick:
            state = self.lanes[lane, side] = _Lane(self.native, layout, side, self.checkpoint is None)
        return state, tick

    def _state(self, arena, lane, state):
        tanks = _source_tanks(arena, lane, state.angles)
        bullets = _source_bullets(arena, lane)
        seconds = float(arena.time[lane])
        remaining = float(arena.finish[lane]) - seconds
        end_count = 50 + max(0, round(remaining / SOURCE_DT)) if np.isfinite(remaining) else -1
        self.native.state(state.handle, round(seconds / SOURCE_DT), end_count, bool(arena.done[lane]),
                          tanks.ctypes.data, len(bullets), bullets.ctypes.data)

    def _observation(self, state):
        out = np.empty(OBS_DIM + BULLET_SLOTS, dtype=np.float32)
        self.native.observation(state.handle, out.ctypes.data)
        return out

    def observation(self, arena, side, lane):
        state, _ = self._lane(arena, side, int(lane))
        self._state(arena, lane, state)
        return self._observation(state)

    def __call__(self, arena, side, rng, lanes):
        selected = np.zeros(len(lanes), dtype=np.int64)
        pending, observations, current = [], [], []
        for index, value in enumerate(lanes):
            lane = int(value)
            if arena.done[lane] or not arena.alive[lane, side]:
                continue
            state, tick = self._lane(arena, side, lane)
            if tick == state.tick:
                selected[index] = killfield_to_arena_action(state.action)
                continue
            current.append((index, lane, state, tick))
            if tick >= state.next_decision:
                self._state(arena, lane, state)
                if self.checkpoint is None:
                    state.action = self.native.plan(state.handle)
                else:
                    pending.append(state)
                    observations.append(self._observation(state))
                state.next_decision = tick + self.period
                self.decisions += 1
        if pending:
            matrix = np.asarray(observations)
            actions = self.checkpoint.logits(matrix[:, :OBS_DIM], matrix[:, OBS_DIM:]).argmax(axis=1)
            for state, action in zip(pending, actions):
                state.action = int(action)
        for index, lane, state, tick in current:
            selected[index] = killfield_to_arena_action(state.action)
            self.native.record(state.handle, state.action)
            state.angles = arena.angles[lane].copy()
            state.tick = tick
        return selected


def create_external_controller(spec, period):
    if spec not in EXTERNAL_SPECS or not isinstance(period, int) or period < 1:
        raise ValueError('Unknown external controller or invalid decision period')
    pin = pins()
    native_build = verify_bridge()
    native = _Native()
    checkpoint = _checkpoint(pin) if spec == 'killfield-hybrid' else None
    identity = {
        'kind': spec, 'repository': REPOSITORY, 'source_commit': COMMIT,
        'source_url': f'https://github.com/{REPOSITORY}/tree/{COMMIT}',
        'source_license': 'MIT (upstream source code)', 'license_sha256': pin['LICENSE']['sha256'],
        'native_build': native_build,
        'adapter_sha256': digest(Path(__file__).read_bytes())['sha256'],
        'referee': 'FastArena', 'state_projection': 'standard-shells-to-killfield-v1',
        'upstream_tick_ms': 40, 'period_ticks': period, 'arena_tick_ms': 50,
        'previous_controls': 'arena last actions if available; inferred motion and trigger latch otherwise',
        'fallback': 'none',
    }
    if checkpoint is not None:
        identity.update(checkpoint=checkpoint.manifest['checkpoint'], checkpoint_path=CHECKPOINT,
                        checkpoint_bytes=pin[CHECKPOINT]['bytes'], checkpoint_sha256=pin[CHECKPOINT]['sha256'],
                        manifest_sha256=pin[MODEL]['sha256'], inference_sha256=digest(
                            Path(__file__).with_name('killfield_hybrid.py').read_bytes())['sha256'],
                        observation_schema=24, observation_dimensions=OBS_DIM, action_mode='greedy')
    else:
        identity.update(rays=512, opponent_model='L1', seat_seeds=[7, 11])
    return lambda: _Controller(native, checkpoint, period), identity
