"""Procedurally authored, short mono sound cues (no external recordings)."""
from pathlib import Path
import winsound

ASSETS = Path(__file__).with_name("audio")


class Sound:
    muted = False

    def play(self, cue):
        if self.muted:
            return
        try:
            winsound.PlaySound(str(ASSETS / f"{cue}.wav"), winsound.SND_FILENAME |
                               winsound.SND_ASYNC | winsound.SND_NODEFAULT)
        except RuntimeError:
            pass

    def toggle(self):
        self.muted = not self.muted
        if self.muted:
            winsound.PlaySound(None, 0)
