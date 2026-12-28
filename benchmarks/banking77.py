"""BANKING77 check for Raxen-v3: does it decline banking questions, which a home assistant should not act on?

    pip install onnxruntime "tokenizers<1" numpy datasets
    python benchmarks/banking77.py

Raxen is never trained on BANKING77. The number reported is the share of the BANKING77 test requests
that Raxen reads as out_of_scope or chitchat (higher is better).
"""
import sys
from pathlib import Path

from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raxen import Raxen  # noqa: E402

DECLINE = {"out_of_scope", "chitchat"}


def main():
    texts = load_dataset("mteb/banking77", split="test")["text"]
    results = Raxen().batch(texts)
    declined = 100 * sum(r["type"] in DECLINE for r in results) / len(results)
    print(f"banking requests declined: {declined:.1f}%  ({len(texts)} requests)")


if __name__ == "__main__":
    main()
