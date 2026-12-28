"""Type sentences and see what Raxen-v3 understood. Press Enter on an empty line to quit.

    python examples/try_raxen.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raxen import Raxen  # noqa: E402


def show(result, ms):
    n = len(result["frames"])
    print(f"  type: {result['type']}  ({n} request{'' if n == 1 else 's'}, {ms:.1f} ms)")
    for f in result["frames"]:
        details = ", ".join(f"{k}={v}" for k, v in f["slots"].items()) or "no details"
        print(f"  - {f['domain']}: {f['action']}  [{details}]")


def main():
    raxen = Raxen()
    raxen("warm up")
    while True:
        try:
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            break
        t0 = time.perf_counter()
        result = raxen(text)
        show(result, (time.perf_counter() - t0) * 1000)


if __name__ == "__main__":
    main()
