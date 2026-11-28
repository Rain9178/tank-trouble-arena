"""Bounded curriculum of real arena states preceding failed engagements."""

from collections import Counter, defaultdict, deque

import numpy as np

from .features import MOVES


# Layout IDs refer to the same immutable training layout table throughout a run.
STATE_FIELDS = (
    'layout_ids', 'positions', 'angles', 'velocity', 'angular', 'alive', 'time',
    'finish', 'done', 'outcome', 'censored', 'bullets', 'bullet_velocity',
    'active', 'deadly', 'age', 'previous_fire', 'nav_goal', 'goal_time',
)


def specialist_actions(arena, side):
    """Close in via the maze, then hold a close firing angle."""
    x = arena.observe(side, feature_mode='navigation')
    distance = x[:, 10] * 80
    bearing = np.arctan2(x[:, 3], x[:, 4])
    route = np.arctan2(x[:, 94], x[:, 95])
    opening = distance < x[:, 76] * 30 + 1
    close = (distance < 9) & opening
    angle = np.where(close, bearing, route)
    turn = np.sign(angle) * (np.abs(angle) > .09)
    move = (np.abs(angle) < 1.0) & (distance > 5.5)
    actions = np.zeros(arena.batch, dtype=np.int64)
    for index, (forward, direction) in enumerate(MOVES):
        actions[(move == forward) & (turn == direction)] = index
    return actions + 9 * (close & (np.abs(bearing) < .12) & ~arena.previous_fire[:, side])


class HardStarts:
    def __init__(self, fraction, seed):
        self.fraction = fraction
        self.rng = np.random.default_rng(seed)
        self.frames = defaultdict(lambda: deque(maxlen=8))
        self.pending = {}
        self.cases = defaultdict(lambda: deque(maxlen=24))
        self.active = {}
        self.saved = Counter()
        self.replayed = Counter()
        self.results = Counter()

    def observe(self, arena):
        for lane in np.flatnonzero(arena.alive.all(axis=1)):
            fields = tuple(getattr(arena, name)[lane].copy() for name in STATE_FIELDS)
            self.frames[lane].append((float(arena.time[lane]), fields))

    def hits(self, hits):
        for hit in hits:
            lane = hit['arena']
            if hit['victim'] or lane in self.pending:
                continue
            for stamp, state in reversed(self.frames.get(lane, ())):
                if stamp <= hit['time'] - .8:
                    cause = 'self-hit' if hit['shooter'] == 0 else 'enemy-hit'
                    self.pending[lane] = (cause, state)
                    break

    def settle(self, lane, opponent, outcome, censored):
        frames = self.frames.pop(lane, ())
        candidate = self.pending.pop(lane, None)
        previous = self.active.pop(lane, None)
        if previous:
            result = 'timeout' if censored else 'win' if outcome > 0 else 'loss' if outcome < 0 else 'draw'
            self.results[f'{previous}/{result}'] += 1
            return  # Keep the buffer sourced from ordinary starts.
        if censored and frames:
            candidate = ('timeout', frames[0][1])
        if candidate and (censored or outcome <= 0):
            cause, state = candidate
            self.cases[opponent, cause].append(state)
            self.saved[cause] += 1

    def restore(self, arena, lane, opponent):
        available = [(cause, states) for (name, cause), states in self.cases.items() if name == opponent and states]
        if not available or self.rng.random() >= self.fraction:
            return False
        cause, states = available[int(self.rng.integers(len(available)))]
        state = states[int(self.rng.integers(len(states)))]
        for field, value in zip(STATE_FIELDS, state, strict=True):
            getattr(arena, field)[lane] = value
        layout = arena.layouts[arena.layout_ids[lane]]
        arena.walls[lane] = 1e5
        arena.walls[lane, :len(layout)] = layout
        if arena.time[lane] > arena.max_seconds - 12:
            # Preserve goal ages and bullet ages while giving the policy time to act.
            shift = arena.time[lane] - (arena.max_seconds - 12)
            arena.time[lane] -= shift
            arena.goal_time[lane] -= shift
        self.active[lane] = cause
        self.replayed[cause] += 1
        return True

    def retain(self, opponents):
        for key in list(self.cases):
            if key[0] not in opponents:
                del self.cases[key]

    def report(self):
        return dict(fraction=self.fraction, saved=dict(self.saved), replayed=dict(self.replayed),
                    outcomes=dict(self.results), retained=sum(map(len,self.cases.values())))
