"""Three curated grid mazes and an isolated rules preset for the classic UI."""
import math

from src.arena import MapSpec, Rules

VERSION = "classic-v1"
HZ = 60
CELL = 64
WALL = 6
CLASSIC_RULES = Rules(
    timeout=45 * HZ, tank_radius=12, bullet_radius=2.5, speed=1.7,
    turn=0.055, bullet_speed=4.2, bullet_life=320, bounce_limit=12,
    cooldown=22, max_bullets=5,
)


def maze(name, horizontal, vertical, starts):
    """Interior runs are (line, first cell, end cell), in grid coordinates."""
    width, height = 8 * CELL, 5 * CELL
    half = WALL / 2
    walls = [(0, 0, width, WALL), (0, height - WALL, width, height),
             (0, WALL, WALL, height - WALL), (width - WALL, WALL, width, height - WALL)]
    for row, start, end in horizontal:
        walls.append((start * CELL, row * CELL - half, end * CELL, row * CELL + half))
    for col, start, end in vertical:
        walls.append((col * CELL - half, start * CELL, col * CELL + half, end * CELL))
    spawns = tuple(((col + 0.5) * CELL, (row + 0.5) * CELL, angle)
                   for col, row, angle in starts)
    return MapSpec(name, width, height, tuple(walls), spawns)


LEVELS = (
    maze("交错回廊",
         [(1, 0, 2), (1, 5, 7), (2, 2, 3), (2, 4, 6), (3, 0, 2),
          (3, 4, 5), (3, 6, 8), (4, 1, 3), (4, 5, 7)],
         [(1, 1, 2), (2, 3, 4), (3, 0, 1), (3, 2, 3), (4, 1, 2),
          (4, 3, 5), (5, 0, 1), (6, 2, 3), (7, 1, 2), (7, 4, 5)],
         [(3, 1, 0), (5, 1, math.pi)]),
    maze("回字中庭",
         [(1, 1, 3), (1, 5, 7), (2, 2, 4), (2, 5, 6), (3, 2, 3),
          (3, 4, 6), (4, 1, 3), (4, 5, 7)],
         [(1, 0, 1), (1, 2, 4), (2, 1, 2), (2, 3, 4), (4, 0, 1),
          (4, 2, 3), (4, 4, 5), (6, 1, 2), (6, 3, 4), (7, 1, 3)],
         [(1, 2, 0), (6, 2, math.pi)]),
    maze("蛇形暗道",
         [(1, 2, 4), (1, 6, 8), (2, 1, 3), (2, 4, 5),
          (3, 0, 2), (3, 3, 5), (3, 6, 8), (4, 2, 4), (4, 5, 6)],
         [(1, 1, 2), (1, 3, 4), (2, 2, 3), (3, 0, 1), (3, 3, 4),
          (4, 1, 2), (5, 2, 3), (5, 4, 5), (6, 2, 3), (7, 3, 4)],
         [(0, 4, 0), (7, 0, math.pi)]),
)
