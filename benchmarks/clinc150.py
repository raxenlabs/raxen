"""CLINC150 check for Raxen-v3: does it decline off-topic requests and accept home requests?

    pip install onnxruntime "tokenizers<1" numpy datasets
    python benchmarks/clinc150.py

Raxen is never trained on CLINC150. Two numbers are reported on the CLINC150 test split:
  - off-topic declined: share of the 1,000 out-of-scope requests that Raxen reads as
    out_of_scope or chitchat (higher is better)
  - home accepted: share of the 150 requests from the five home intents (smart_home, play_music,
    change_volume, timer, alarm) that Raxen reads as something to act on (higher is better)
"""
import sys
from pathlib import Path

from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raxen import Raxen  # noqa: E402

DECLINE = {"out_of_scope", "chitchat"}
HOME = {"smart_home", "play_music", "change_volume", "timer", "alarm"}


def share(results, declined):
    return 100 * sum((r["type"] in DECLINE) == declined for r in results) / len(results)


def main():
    data = load_dataset("clinc_oos", "plus", split="test")
    names = data.features["intent"].names
    off_topic = [row["text"] for row in data if names[row["intent"]] == "oos"]
    home = [row["text"] for row in data if names[row["intent"]] in HOME]

    raxen = Raxen()
    print(f"off-topic declined: {share(raxen.batch(off_topic), True):.1f}%  ({len(off_topic)} requests)")
    print(f"home accepted:      {share(raxen.batch(home), False):.1f}%  ({len(home)} requests)")


if __name__ == "__main__":
    main()
