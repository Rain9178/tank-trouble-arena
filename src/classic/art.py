"""Original vector artwork rendered directly to a Tk canvas."""
import math

from .levels import CELL

WIDTH, HEIGHT = 960, 640
INK = "#202827"
MUTED = "#53615d"
PAPER = "#f1f0e8"
FIELD = "#f9f8ee"
GREEN = "#347553"
RED = "#ae4b40"
SIDES = (RED, GREEN)
LABELS = ("红方", "绿方")


class Paint:
    def __init__(self, canvas):
        self.canvas = canvas
        width, height = canvas.winfo_width(), canvas.winfo_height()
        self.scale = min(width / WIDTH, height / HEIGHT)
        self.left = (width - WIDTH * self.scale) / 2
        self.top = (height - HEIGHT * self.scale) / 2

    def coords(self, *xy):
        return tuple(value * self.scale + (self.top if i % 2 else self.left)
                     for i, value in enumerate(xy))

    def box(self, x, y, width, height, fill, outline="", stroke=1):
        self.canvas.create_rectangle(*self.coords(x, y, x + width, y + height),
                                     fill=fill, outline=outline, width=max(1, stroke * self.scale))

    def oval(self, x, y, rx, ry, fill, outline="", stroke=1):
        self.canvas.create_oval(*self.coords(x - rx, y - ry, x + rx, y + ry),
                                fill=fill, outline=outline, width=max(1, stroke * self.scale))

    def text(self, x, y, text, size, fill=INK, anchor="w", bold=False, mono=False):
        family = "Consolas" if mono else "Microsoft YaHei UI"
        font = (family, -max(5, round(size * self.scale)), "bold" if bold else "normal")
        self.canvas.create_text(*self.coords(x, y), text=text, fill=fill,
                                anchor=anchor, font=font)

    def line(self, *xy, fill=INK, width=1):
        self.canvas.create_line(*self.coords(*xy), fill=fill, width=max(1, width * self.scale))

    def polygon(self, points, fill, outline="", stroke=1):
        self.canvas.create_polygon(*self.coords(*(value for point in points for value in point)),
                                   fill=fill, outline=outline, width=max(1, stroke * self.scale))


def tank(paint, x, y, angle, zoom, side):
    cosine, sine = math.cos(angle), math.sin(angle)

    def transform(u, v):
        return x + zoom * (u * cosine - v * sine), y + zoom * (u * sine + v * cosine)

    def plate(points, fill, outline=INK):
        paint.polygon([transform(u, v) for u, v in points], fill, outline, .85)

    shade, highlight = (("#913e35", "#e58a70"), ("#315e49", "#86bb85"))[side]
    for offset in (-7, 7):
        plate([(-8, offset - 2), (8, offset - 2), (8, offset + 2), (-8, offset + 2)], "#353d39")
        for lug in (-6, -2, 2, 6):
            paint.line(*transform(lug, offset - 1), *transform(lug, offset + 1),
                       fill="#737970", width=.7 * zoom)
    plate([(-9, -5), (-6, -7), (7, -6), (9, -3), (9, 3), (7, 6), (-6, 7), (-9, 5)], SIDES[side])
    plate([(-7, -4), (-4, -5), (4, -4), (5, 0), (4, 4), (-4, 5), (-7, 4)], shade, "")
    plate([(2, -1.55), (11.6, -1.55), (11.6, 1.55), (2, 1.55)], highlight)
    paint.oval(x, y, 4.0 * zoom, 4.0 * zoom, SIDES[side], INK, .75)
    cap_x, cap_y = transform(-1, -1)
    paint.oval(cap_x, cap_y, 1.2 * zoom, 1.2 * zoom, highlight)


def arena(paint, game, x, y, width, effects=()):
    scale = width / game.map.width
    height = game.map.height * scale
    paint.box(x + 4, y + 6, width, height, "#d5d7cd")
    paint.box(x, y, width, height, FIELD)
    for row in range(CELL, game.map.height, CELL):
        for col in range(CELL, game.map.width, CELL):
            paint.oval(x + col * scale, y + row * scale, 1, 1, "#d2d6ca")
    for x1, y1, x2, y2 in game.map.walls:
        paint.box(x + x1 * scale, y + y1 * scale, (x2 - x1) * scale,
                  (y2 - y1) * scale, "#343d39")
    for bullet in game.bullets:
        bx, by = x + bullet.x * scale, y + bullet.y * scale
        radius = game.rules.bullet_radius * scale
        paint.oval(bx, by, radius, radius, INK, SIDES[bullet.owner], .85)
    for side, unit in enumerate(game.tanks):
        cx, cy = x + unit.x * scale, y + unit.y * scale
        destroyed = game.result == "draw" or (
            game.result in ("p0", "p1") and side != int(game.result[1])
        )
        if destroyed:
            paint.oval(cx, cy, 14 * scale, 14 * scale, "", "#c7774d", 1)
            for dx, dy in ((-7, -5), (5, -7), (8, 4), (-3, 8)):
                paint.line(cx + dx * scale, cy + dy * scale, cx + 1.5 * dx * scale,
                           cy + 1.5 * dy * scale, fill="#c7774d", width=1.25)
            continue
        tank(paint, cx, cy, unit.angle, scale * game.rules.tank_radius / 12, side)
        paint.text(cx, cy + 17 * scale, str(side + 1), 10, SIDES[side], anchor="center", bold=True)
    for wx, wy, kind, fraction in effects:
        radius = (4 + fraction * 7) * scale
        paint.oval(x + wx * scale, y + wy * scale, radius, radius, "",
                   "#b5aa71" if kind == "bounce" else "#c87245", 1.1)
