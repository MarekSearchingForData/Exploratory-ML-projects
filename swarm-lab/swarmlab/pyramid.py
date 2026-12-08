"""L3: multi-depth ("pyramid") vectors, retrieval only.

Tip of the pyramid = the first few dimensions of each vector, base = all of
them. Two tests on the pooled corpus (every paragraph of the split in one
index, so the search has a real job):
  truncate   search using only the first N dimensions
  funnel     shortlist 20 candidates on N dimensions, re-rank them on all

  python -m swarmlab.pyramid [index-prefix]
"""
import csv
import sys
import time

import numpy as np

from .config import ROOT
from .data import load_split

CACHE = ROOT / "data" / "cache"
SHORTLIST = 20


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def run(prefix: str, split: str) -> list[dict]:
    index = np.load(CACHE / f"{prefix}_{split}.npz", allow_pickle=True)["index"].item()
    items = load_split(split)
    P, owner_q = [], []                       # pooled paragraph vectors
    gold_rows = {}
    for item in items:
        base = len(P)
        P.extend(index[item["id"]]["pv"])
        gold_rows[item["id"]] = {base + g for g in item["gold_paragraphs"]}
    P = np.array(P, dtype=np.float32)
    Q = np.array([index[i["id"]]["q"] for i in items], dtype=np.float32)
    full = P.shape[1]
    dims = [d for d in (8, 16, 32, 64, 128, 256, 512) if d < full] + [full]
    rows = []
    for mode in ("truncate", "funnel"):
        for d in dims:
            Pd, Qd = unit(P[:, :d]), unit(Q[:, :d])
            t0 = time.perf_counter()
            for _ in range(20):
                coarse = Qd @ Pd.T
            search_ms = (time.perf_counter() - t0) / 20 / len(items) * 1000
            hits = {"single_fact": [], "two_hop": []}
            for qi, item in enumerate(items):
                if mode == "truncate":
                    top = np.argsort(-coarse[qi])[:3]
                else:
                    cand = np.argsort(-coarse[qi])[:SHORTLIST]
                    top = cand[np.argsort(-(P[cand] @ Q[qi]))[:3]]
                k = 1 if item["type"] == "single_fact" else 3
                hits[item["type"]].append(gold_rows[item["id"]] <= set(top[:k].tolist()))
            rows.append({"index": prefix, "split": split, "mode": mode, "dims": d,
                         "corpus_paragraphs": len(P),
                         "single_fact_gold_top1": round(float(np.mean(hits["single_fact"])), 4),
                         "two_hop_both_gold_top3": round(float(np.mean(hits["two_hop"])), 4),
                         "coarse_search_ms_per_query": round(search_ms, 4),
                         "bytes_per_paragraph_coarse": d * 4})
    return rows


def main() -> None:
    prefix = sys.argv[1] if len(sys.argv) > 1 else "index"
    rows = run(prefix, "dev") + run(prefix, "test")
    out = ROOT / "results" / "L3"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"metrics_{prefix}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r["split"] == "test":
            print(r["mode"], r["dims"], r["single_fact_gold_top1"], r["two_hop_both_gold_top3"],
                  r["coarse_search_ms_per_query"])


if __name__ == "__main__":
    main()
