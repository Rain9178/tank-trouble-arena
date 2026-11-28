"""Playable Windows Classic menu, live game and deterministic replay viewer."""
from ctypes import WinDLL, wintypes
from datetime import datetime
import json
from pathlib import Path
import time
import tkinter as tk
from tkinter import filedialog
from uuid import uuid4

from src.arena import Action, Game
from src.replay import reconstruct

from .art import FIELD, GREEN, HEIGHT, INK, LABELS, MUTED, PAPER, RED, SIDES, WIDTH, Paint, arena, tank
from .levels import CLASSIC_RULES, HZ, LEVELS
from .session import MAX_ROUNDS, TARGET, Series, bot_actions, keys_to_action, save_series, verify_series
from .sound import Sound

ROOT = Path(__file__).resolve().parents[2]
REPLAYS = ROOT / "replays" / "classic"
SAMPLE = REPLAYS / "ricochet-series.json"
MODE_LABEL = {"solo": "单人对 AI", "duel": "本地双人", "ai": "AI 观战"}


def reserve_game_keyboard(root, canvas):
    """Keep IME composition out of the game surface, including under a CJK keyboard."""
    root.update_idletasks()
    associate = WinDLL("imm32").ImmAssociateContext
    associate.argtypes = (wintypes.HWND, wintypes.HANDLE)
    associate.restype = wintypes.HANDLE
    for hwnd in {root.winfo_id(), canvas.winfo_id(), int(root.wm_frame(), 0)}:
        associate(hwnd, None)
    canvas.focus_set()


class ClassicWindow:
    def __init__(self, root, size):
        self.root = root
        root.title("Tank Trouble Arena · 坦克动荡经典版")
        root.geometry(size)
        root.minsize(400, 300)
        self.canvas = tk.Canvas(root, background=INK, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.sound = Sound()
        self.buttons = []
        self.held = set()
        self.tapped = set()
        self.consumed = set()
        self.phase = "menu"
        self.level = 0
        self.notice = ""
        self.series = None
        self.playback = None
        self.game = None
        self.effects = []
        self.last = time.perf_counter()
        self.accumulator = 0.0
        self.canvas.bind("<Button-1>", self.click)
        root.bind("<KeyPress>", self.key_down)
        root.bind("<KeyRelease>", self.key_up)
        root.bind("<FocusOut>", self.focus_lost)
        reserve_game_keyboard(root, self.canvas)
        root.after(1, self.pulse)

    def clear_keys(self):
        self.held.clear()
        self.tapped.clear()

    def focus_lost(self, _event):
        self.clear_keys()
        self.consumed.clear()
        if self.phase == "live":
            self.set_phase("paused")

    def set_phase(self, phase):
        self.phase = phase
        self.clear_keys()
        self.accumulator = 0.0
        self.last = time.perf_counter()

    def key_down(self, event):
        key = event.keysym.lower()
        if key in self.held or key in self.consumed:
            return
        if self.phase == "menu":
            menu_actions = {"1": lambda: self.start("solo"), "2": lambda: self.start("duel"),
                            "3": lambda: self.start("ai"), "4": self.open_replay}
            if key in menu_actions:
                menu_actions[key]()
                return
        if key == "escape" and self.phase != "menu":
            if self.phase in ("live", "paused"):
                self.pause()
            else:
                self.menu()
        elif key == "p" and self.phase in ("live", "paused"):
            self.pause()
        elif key == "m":
            self.sound.toggle()
        elif key == "r" and self.phase not in ("menu", "error"):
            self.restart()
        elif key == "return" and self.phase in ("ready", "result", "finished"):
            self.consumed.add(key)
            self.advance()
            return
        elif self.phase == "live":
            self.tapped.add(key)
        self.held.add(key)

    def key_up(self, event):
        key = event.keysym.lower()
        self.held.discard(key)
        self.consumed.discard(key)

    def click(self, event):
        paint = Paint(self.canvas)
        x = (event.x - paint.left) / paint.scale
        y = (event.y - paint.top) / paint.scale
        for left, top, right, bottom, action in reversed(self.buttons):
            if left <= x <= right and top <= y <= bottom:
                action()
                break

    def menu(self):
        self.series = self.playback = self.game = None
        self.notice = ""
        self.set_phase("menu")

    def cycle(self):
        self.level = (self.level + 1) % len(LEVELS)

    def start(self, mode):
        self.series = Series(mode, self.level)
        self.playback = None
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.output = REPLAYS / f"{stamp}-{mode}-{uuid4().hex[:8]}.json"
        self.prepare(self.series.game)

    def prepare(self, game):
        self.game = game
        self.effects.clear()
        self.notice = ""
        self.set_phase("ready")

    def open_replay(self):
        chosen = filedialog.askopenfilename(parent=self.root, initialdir=REPLAYS,
                                           filetypes=[("Classic replay", "*.json")])
        if chosen:
            self.load_replay(Path(chosen))

    def load_replay(self, path):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            mismatch = verify_series(data)
            if mismatch:
                raise ValueError(f"第 {mismatch[0]} 局，第 {mismatch[1]} 帧出现分歧")
            self.playback = data
            self.series = None
            self.round_index = 0
            self.prepare(reconstruct(data["rounds"][0]))
        except (ValueError, OSError, TypeError, KeyError, IndexError, AttributeError) as exc:
            self.notice = f"无法打开回放 · {str(exc)[:70]}"

    def restart(self):
        if self.playback:
            self.round_index = 0
            self.prepare(reconstruct(self.playback["rounds"][0]))
        elif self.series:
            self.start(self.series.mode)

    def advance(self):
        if self.phase == "ready":
            self.set_phase("live")
        elif self.phase == "finished":
            self.restart()
        elif self.phase == "result":
            if self.playback:
                self.round_index += 1
                self.prepare(reconstruct(self.playback["rounds"][self.round_index]))
            else:
                self.series.next_round()
                self.prepare(self.series.game)

    def pause(self):
        self.set_phase("paused" if self.phase == "live" else "live")

    def live_step(self):
        game = self.game
        before = {id(bullet): (bullet, bullet.bounces) for bullet in game.bullets}
        shots = sum(stats["shots"] for stats in game.stats)
        if self.playback:
            trace = self.playback["rounds"][self.round_index]
            index = game.tick
            game.step([Action(**entry) for entry in trace["actions"][index]])
            if game.digest() != trace["hashes"][index]:
                self.notice = f"回放分歧 · 第 {self.round_index + 1} 局第 {game.tick} 帧"
                self.set_phase("error")
                return
        else:
            keys = self.held | self.tapped
            names = self.series.names
            actions = bot_actions(game, names) if names != ("human", "human") else [None, None]
            for side, name in enumerate(names):
                if name == "human":
                    actions[side] = keys_to_action(keys, side)
            self.series.step(actions)
        self.tapped.clear()

        bounced = False
        for bullet in game.bullets:
            previous = before.get(id(bullet))
            if bullet.bounces > (previous[1] if previous else 0):
                bounced = True
                self.effects.append((time.perf_counter(), bullet.x, bullet.y, "bounce"))
        if game.result:
            if game.result != "timeout":
                self.sound.play("hit")
            if self.playback:
                finished = self.round_index + 1 == len(self.playback["rounds"])
            else:
                finished = self.series.done
                try:
                    save_series(self.output, self.series.freeze())
                    self.notice = f"回放已保存 · {self.output.name}"
                except OSError as exc:
                    self.notice = f"回放保存失败 · {str(exc)[:70]}"
            self.set_phase("finished" if finished else "result")
        elif bounced:
            self.sound.play("bounce")
        elif sum(stats["shots"] for stats in game.stats) > shots:
            self.sound.play("shot")

    def pulse(self):
        now = time.perf_counter()
        elapsed, self.last = now - self.last, now
        if self.phase == "live":
            self.accumulator += min(elapsed, .10)
            while self.accumulator >= 1 / HZ and self.phase == "live":
                self.accumulator -= 1 / HZ
                self.live_step()
        self.effects = [item for item in self.effects if now - item[0] < .18]
        self.draw(now)
        self.root.after(16 if self.phase == "live" else 48, self.pulse)

    def button(self, paint, x, y, width, height, title, action, primary=False):
        self.buttons.append((x, y, x + width, y + height, action))
        paint.box(x, y, width, height, GREEN if primary else "#f9f9f1", "#aab5a8" if not primary else "")
        paint.text(x + width / 2, y + height / 2, title, 16,
                   "#ffffff" if primary else INK, anchor="center", bold=True)

    def draw(self, now):
        self.canvas.delete("all")
        self.buttons.clear()
        paint = Paint(self.canvas)
        paint.box(0, 0, WIDTH, HEIGHT, PAPER)
        if self.phase == "menu":
            self.draw_menu(paint)
        else:
            self.draw_game(paint, now)

    def header(self, p, detail):
        p.box(0, 0, WIDTH, 49, INK)
        p.text(30, 24, "TANK TROUBLE ARENA", 19, "#f1f0e8", bold=True, mono=True)
        p.text(930, 24, detail, 14, "#d5ddd2", anchor="e")

    def draw_menu(self, p):
        self.header(p, "CLASSIC  /  01")
        p.text(34, 89, "本地迷宫对决", 15, GREEN, bold=True)
        p.text(31, 142, "坦克动荡", 56, bold=True)
        p.text(35, 196, "经典版 · 双人、单挑与回放", 20, MUTED)
        entries = [("1  单人对 AI", lambda: self.start("solo")),
                   ("2  本地双人", lambda: self.start("duel")),
                   ("3  AI 观战", lambda: self.start("ai")),
                   ("4  打开回放", self.open_replay)]
        for index, (title, command) in enumerate(entries):
            self.button(p, 35, 244 + index * 57, 255, 46, title, command, index == 0)
        p.text(345, 106, f"战场 {self.level + 1:02d}   /   {LEVELS[self.level].name}", 20, bold=True)
        arena(p, Game(LEVELS[self.level], CLASSIC_RULES), 345, 137, 575)
        self.button(p, 345, 515, 152, 38, "更换迷宫", self.cycle)
        self.button(p, 515, 515, 176, 38, "反弹示例回放", lambda: self.load_replay(SAMPLE))
        self.button(p, 742, 515, 178, 38, "声音 · " + ("关" if self.sound.muted else "开"), self.sound.toggle)
        p.line(35, 584, 920, 584, fill="#c3c8bd")
        p.text(35, 608, self.notice or "无道具 1v1    /    先得 3 分    /    双方均可被自己的反弹弹丸击中", 15, MUTED)

    def draw_game(self, p, now):
        game = self.game
        if self.playback:
            mode = "冻结回放"
            number = self.round_index + 1
            scores = (self.playback["rounds"][self.round_index]["scores"] if game.result else
                      self.playback["rounds"][self.round_index - 1]["scores"] if self.round_index else [0, 0])
        else:
            mode = MODE_LABEL[self.series.mode]
            number = len(self.series.rounds) + (0 if game.result else 1)
            scores = self.series.scores
        self.header(p, f"{mode}   /   第 {number:02d} 局")
        p.text(31, 79, game.map.name, 24, bold=True)
        p.text(744, 80, f"{max(0, game.rules.timeout - game.tick) / HZ:04.1f} 秒", 17, MUTED,
               anchor="e")
        effects = [(x, y, kind, max(0, now - start) / .18) for start, x, y, kind in self.effects]
        arena(p, game, 31, 104, 714, effects)
        p.box(770, 104, 159, 446, "#e2e6dc")
        p.text(786, 127, f"计分 · 先到 {TARGET} 分", 15, bold=True)
        for side in range(2):
            y = 156 + side * 65
            p.box(784, y, 131, 55, FIELD)
            tank(p, 801, y + 27, 0, 1.06, side)
            p.text(821, y + 27, LABELS[side], 15, SIDES[side], bold=True)
            p.text(901, y + 27, str(scores[side]), 30, SIDES[side], anchor="e", mono=True, bold=True)
        if self.phase in ("result", "finished"):
            result = {"p0": "红方得分", "p1": "绿方得分", "timeout": "超时 · 无人得分", "draw": "同时击毁 · 平局"}[game.result]
            title = "回合结束" if self.phase == "result" else "回放结束" if self.playback else "整场结算"
            p.text(784, 310, title, 18, bold=True)
            p.text(784, 342, result, 15, MUTED)
            if self.phase == "finished" and not self.playback:
                outcome = "整场平局" if scores[0] == scores[1] else LABELS[int(scores[1] > scores[0])] + "获胜"
                p.text(784, 369, outcome, 17, GREEN, bold=True)
            action_label = ("下一局 ↵" if self.phase == "result" else
                            "重播 ↵" if self.playback else "再来一场 ↵")
            self.button(p, 783, 402, 132, 42, action_label, self.advance, True)
        elif self.phase == "ready":
            p.text(784, 310, "准备就绪", 18, bold=True)
            self.button(p, 783, 402, 132, 42, "开始 ↵", self.advance, True)
        elif self.phase in ("live", "paused"):
            p.text(784, 310, "暂停中" if self.phase == "paused" else "对局进行中", 18, bold=True)
            self.button(p, 783, 402, 132, 42, "继续 P" if self.phase == "paused" else "暂停 P", self.pause, True)
        self.button(p, 783, 453, 132, 37, "重开 R", self.restart)
        self.button(p, 783, 499, 132, 37, "返回菜单", self.menu)
        p.text(31, 580, "红  W/S 进退 · A/D 转向 · 空格开火", 16, RED, bold=True)
        p.text(450, 580, "绿  ↑/↓ 进退 · ←/→ 转向 · 回车开火", 16, GREEN, bold=True)
        p.text(31, 610, self.notice or "P 暂停 · R 重开 · M 声音     /     每人同时最多 5 发弹丸", 14, MUTED)
