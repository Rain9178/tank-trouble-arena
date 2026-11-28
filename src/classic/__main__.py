"""Windows launcher and read-only no-window verification for Classic."""
import argparse
import json
from pathlib import Path
import sys

from src.arena import Action
from src.replay import reconstruct

from .session import verify_series


def main():
    parser = argparse.ArgumentParser(description="Tank Trouble Arena Classic")
    parser.add_argument("--replay", type=Path, help="open a Classic series replay")
    parser.add_argument("--verify", type=Path, help="verify a replay without creating a window")
    parser.add_argument("--size", default="960x640", help="initial window client size")
    args = parser.parse_args()
    if args.verify:
        data = json.loads(args.verify.read_text(encoding="utf-8"))
        mismatch = verify_series(data)
        if mismatch:
            number, tick = mismatch
            trace = data["rounds"][number - 1]
            game = reconstruct(trace)
            for pair in trace["actions"][:tick]:
                if game.result:
                    break
                game.step([Action(**entry) for entry in pair])
            hashes = trace["hashes"]
            expected = hashes[tick - 1] if tick <= len(hashes) else None
            print(f"divergence: round {number}, tick {tick}", file=sys.stderr)
            print(json.dumps(dict(expected_digest=expected, actual_digest=game.digest(),
                                  actual_state=game.state()), ensure_ascii=False), file=sys.stderr)
            return 1
        print("Classic replay verified")
        return 0

    import tkinter as tk
    from .ui import ClassicWindow

    root = tk.Tk()
    window = ClassicWindow(root, args.size)
    if args.replay:
        window.load_replay(args.replay)
    root.mainloop()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, TypeError, KeyError) as error:
        print(error, file=sys.stderr)
        sys.exit(2)
