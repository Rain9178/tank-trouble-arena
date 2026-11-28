"""Score, round lifecycle, input and frozen series replay. Physics lives in Game."""
from dataclasses import asdict
import json
from pathlib import Path
from uuid import uuid4

from src.arena import Action, Game
from src.bots import act
from src.replay import make_header, sha, verify

from .levels import CLASSIC_RULES, HZ, LEVELS, VERSION

TARGET = 3
MAX_ROUNDS = 9
MODES = ("solo", "duel", "ai")
KEYS = (("w", "s", "a", "d", "space"), ("up", "down", "left", "right", "return"))


def keys_to_action(keys, side):
    forward, reverse, left, right, fire = KEYS[side]
    return Action(int(forward in keys) - int(reverse in keys),
                  int(right in keys) - int(left in keys), fire in keys)


def credit(scores, result):
    if result in ("p0", "p1"):
        scores[int(result[1])] += 1


def bot_actions(game, names):
    state = game.state()
    obs = dict(tanks=state["tanks"], bullets=state["bullets"], walls=game.map.walls,
               width=game.map.width, height=game.map.height, tick=game.tick,
               wall_blocks=[stats["wall_blocks"] for stats in game.stats])
    return [act(name, obs, side) if name != "human" else Action()
            for side, name in enumerate(names)]


class Series:
    def __init__(self, mode, seed):
        if mode not in MODES:
            raise ValueError("invalid mode")
        self.mode = mode
        self.seed = seed
        self.names = {"solo": ("human", "geometry"), "duel": ("human", "human"),
                      "ai": ("simple", "geometry")}[mode]
        self.scores = [0, 0]
        self.rounds = []
        self._open_round()

    @property
    def done(self):
        return max(self.scores) >= TARGET or len(self.rounds) >= MAX_ROUNDS

    def _open_round(self):
        number = len(self.rounds)
        level = LEVELS[(self.seed + number) % len(LEVELS)]
        swap = bool(number % 2)
        self.game = Game(level, CLASSIC_RULES, swap)
        source = Path(__file__).parent.parent
        identities = [dict(name=name, sha256=sha(source / "bots.py"),
                           geometry_sha256=sha(source / "botgeom.py"))
                      if name != "human" else dict(name=name) for name in self.names]
        self.trace = make_header(level, CLASSIC_RULES, swap, self.seed, identities)
        self.trace.update(actions=[], hashes=[])

    def step(self, actions):
        game = self.game
        game.step(actions)
        self.trace["actions"].append([asdict(action) for action in actions])
        self.trace["hashes"].append(game.digest())
        if game.result:
            credit(self.scores, game.result)
            self.trace.update(result=game.result, scores=self.scores.copy())
            self.rounds.append(self.trace)

    def next_round(self):
        if not self.game.result or self.done:
            raise ValueError("next round is unavailable")
        self._open_round()

    def freeze(self):
        return dict(version=VERSION, hz=HZ, mode=self.mode, seed=self.seed, target=TARGET,
                    max_rounds=MAX_ROUNDS, scores=self.scores.copy(), rounds=self.rounds.copy())


def verify_series(data):
    if (data["version"], data["hz"], data["target"], data["max_rounds"]) != (VERSION, HZ, TARGET, MAX_ROUNDS):
        raise ValueError("incompatible series replay")
    if data["mode"] not in MODES or not 1 <= len(data["rounds"]) <= MAX_ROUNDS:
        raise ValueError("invalid series replay")
    scores = [0, 0]
    for number, trace in enumerate(data["rounds"], 1):
        if max(scores) >= TARGET:
            raise ValueError(f"unexpected round {number}")
        bad_tick = verify(trace)
        if bad_tick is not None:
            return number, bad_tick
        credit(scores, trace["result"])
        if trace["scores"] != scores:
            raise ValueError(f"score mismatch at round {number}")
    if scores != data["scores"]:
        raise ValueError("series score mismatch")
    return None


def save_series(path, data):
    """Publish a complete JSON file after every scored or drawn round."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")),
                             encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
