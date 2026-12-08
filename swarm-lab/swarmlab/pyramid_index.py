"""Build a paragraph index with a truncation-trained (Matryoshka) embedder for L3.

  python -m swarmlab.pyramid_index
"""
import time

import numpy as np
from fastembed import TextEmbedding

from .config import ROOT
from .data import load_split
from .l2 import para_text

MODEL = "nomic-ai/nomic-embed-text-v1.5-Q"     # 137M parameters, 768 dimensions, trained for truncation
CACHE = ROOT / "data" / "cache"


def main() -> None:
    emb = TextEmbedding(MODEL, cache_dir=str(ROOT / "models" / "fastembed"), threads=4)
    for split in ("dev", "test"):
        index, t0 = {}, time.perf_counter()
        for item in load_split(split):
            pv = np.array(list(emb.embed(["search_document: " + para_text(p) for p in item["paragraphs"]])),
                          dtype=np.float32)
            q = np.array(next(iter(emb.embed(["search_query: " + item["question"]]))), dtype=np.float32)
            index[item["id"]] = {"pv": pv, "q": q}
        print(split, f"{(time.perf_counter() - t0) / len(index):.2f} s per document", flush=True)
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(CACHE / f"nomic_{split}.npz", index=np.array(index, dtype=object))


if __name__ == "__main__":
    main()
