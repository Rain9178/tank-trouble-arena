"""Use nearer-horizon waypoint progress with the original hybrid forecasts."""
import math

from .contact_approach import WaypointForecast
from .observation import validate_snapshot
from .reflex import ReflexController


class HybridWaypointController(ReflexController):
    def __init__(self, *, model_path, neural_blend, neural_options):
        super().__init__(variant='neural', model_path=model_path,
                         neural_blend=neural_blend, neural_options=neural_options)

    def step(self, reader, snapshot, held=()):
        return super().step(self._reader_for(reader, snapshot), snapshot, held)

    @staticmethod
    def _reader_for(reader, snapshot):
        if (not validate_snapshot(snapshot) or len(snapshot['tanks']) != 2
                or snapshot.get('upgrades') or snapshot.get('roundEnded')):
            return reader
        own = next(tank for tank in snapshot['tanks'] if tank['id'] == snapshot['own_id'])
        foe = next(tank for tank in snapshot['tanks'] if tank['id'] != own['id'])
        if own.get('locked') or math.hypot(foe['x'] - own['x'], foe['y'] - own['y']) <= 10:
            return reader
        return WaypointForecast(reader, (own['x'], own['y']), snapshot['round_id'])

    def provenance(self):
        return dict(super().provenance(), waypoint_pressure=True)
