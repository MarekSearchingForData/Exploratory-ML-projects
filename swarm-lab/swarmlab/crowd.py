"""Crowd of ants: many weak or different ants vote, strong signals stay. Retrieval only.

Pooled index (every paragraph of the split). Two kinds of crowd:
  same-kind crowd   N ants each see a random 32-number slice of the same vector
                    and vote for their top 5; paragraphs ranked by votes
  mixed crowd       ants that differ in kind (bge paragraph view, bge sentence
                    view, nomic paragraph view) fused by reciprocal rank

  python -m swarmlab.crowd
"""
import csv

import numpy as np

from .config import ROOT
from .data import load_split

CACHE = ROOT / "data" / "cache"


def load(split: str):
    items = load_split(split)
    bge = np.load(CACHE / f"index_{split}.npz", allow_pickle=True)["index"].item()
    nom = np.load(CACHE / f"nomic_{split}.npz", allow_pickle=True)["index"].item()
    P, S, S_owner, N, gold = [], [], [], [], {}
    for item in items:
        base = len(P)
        ix = bge[item["id"]]
        P.extend(ix["pv"])
        S.extend(ix["sv"])
        S_owner.extend(base + ix["owner"])
        N.extend(nom[item["id"]]["pv"])
        gold[item["id"]] = {base + g for g in item["gold_paragraphs"]}
    f = lambda x: np.array(x, dtype=np.float32)
    return (items, f(P), f(S), np.array(S_owner), f(N),
            f([bge[i["id"]]["q"] for i in items]), f([nom[i["id"]]["q"] for i in items]), gold)


def score(items, gold, ranking) -> tuple[float, float]:
    """ranking[qi] = paragraph ids best first -> (single-fact gold first, two-hop both in top 3)."""
    sf, th = [], []
    for qi, item in enumerate(items):
        if item["type"] == "single_fact":
            sf.append(gold[item["id"]] <= set(ranking[qi][:1].tolist()))
        else:
            th.append(gold[item["id"]] <= set(ranking[qi][:3].tolist()))
    return round(float(np.mean(sf)), 4), round(float(np.mean(th)), 4)


def rrf(rankings: list[np.ndarray], n: int) -> np.ndarray:
    s = np.zeros(n)
    for r in rankings:
        s[r] += 1.0 / (60 + np.arange(len(r)))
    return np.argsort(-s)


def main() -> None:
    rows = []
    for split in ("dev", "test"):
        items, P, S, S_owner, N, Qb, Qn, gold = load(split)
        n = len(P)
        rng = np.random.default_rng(0)

        def add(name, kind, ants, ranking):
            sf, th = score(items, gold, ranking)
            rows.append({"split": split, "crowd": kind, "variant": name, "ants": ants,
                         "single_fact_gold_top1": sf, "two_hop_both_gold_top3": th})

        # --- single ants of each kind ------------------------------------------------
        r_para = np.argsort(-(Qb @ P.T), axis=1)
        sent = Qb @ S.T
        best = np.full((len(items), n), -np.inf)
        for qi in range(len(items)):
            np.maximum.at(best[qi], S_owner, sent[qi])
        r_sent = np.argsort(-best, axis=1)
        r_nom = np.argsort(-(Qn @ N.T), axis=1)
        add("bge paragraph view", "single ant", 1, r_para)
        add("bge sentence view", "single ant", 1, r_sent)
        add("nomic paragraph view", "single ant", 1, r_nom)

        # --- same-kind crowd: random 32-number slices of the bge vector, voting --------
        for ants in (1, 3, 10, 30, 100, 300):
            votes = np.zeros((len(items), n))
            for _ in range(ants):
                dims = rng.choice(P.shape[1], 32, replace=False)
                top = np.argsort(-(Qb[:, dims] @ P[:, dims].T), axis=1)[:, :5]
                for rank in range(5):
                    votes[np.arange(len(items)), top[:, rank]] += 1.0 / (1 + rank)
            add("random 32-number slices", "same-kind crowd", ants, np.argsort(-votes, axis=1))

        # --- mixed crowd: different kinds of ant, fused --------------------------------
        fuse = lambda rs: np.array([rrf([r[qi][:50] for r in rs], n) for qi in range(len(items))])
        add("bge paragraph + bge sentence", "mixed crowd", 2, fuse([r_para, r_sent]))
        add("bge paragraph + nomic", "mixed crowd", 2, fuse([r_para, r_nom]))
        add("all three", "mixed crowd", 3, fuse([r_para, r_sent, r_nom]))

    out = ROOT / "results" / "crowd"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r["split"], f"{r['crowd']:16s} {r['variant']:30s} ants={r['ants']:<4d}",
              r["single_fact_gold_top1"], r["two_hop_both_gold_top3"])


if __name__ == "__main__":
    main()
