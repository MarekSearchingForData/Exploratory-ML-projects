"""L2 variant: several vectors per paragraph (one per sentence), retrieval only.

Ants store, per paragraph, one vector for the whole paragraph plus one per
sentence (title prepended so a sentence keeps its subject). A paragraph's score
for a query is its best-matching vector. No queen here: the measure is whether
the gold paragraphs are pulled. Also re-derives which paragraphs the original
L2 variants pulled, to split L2 errors into retrieval misses and queen misses.

  python -m swarmlab.sentences
"""
import csv
import re
import time

import numpy as np
import pandas as pd
from fastembed import TextEmbedding

from .config import ROOT
from .data import load_split
from .l2 import EMBEDDER, para_text

SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(\d])")
CACHE = ROOT / "data" / "cache"


def sentences(p: dict) -> list[str]:
    parts = [s.strip() for s in SPLIT.split(p["text"]) if len(s.strip()) > 15]
    return [f"{p['title']}. {s}" for s in parts] or [para_text(p)]


def build_index(emb, split: str) -> dict:
    """Per question: paragraph vectors, sentence vectors, owner paragraph of each sentence, ant seconds."""
    path = CACHE / f"index_{split}.npz"
    items = load_split(split)
    if path.exists():
        z = np.load(path, allow_pickle=True)
        return z["index"].item()
    index = {}
    for n, item in enumerate(items):
        t0 = time.perf_counter()
        pv = np.array(list(emb.embed([para_text(p) for p in item["paragraphs"]])), dtype=np.float32)
        t1 = time.perf_counter()
        sents, owner = [], []
        for i, p in enumerate(item["paragraphs"]):
            for s in sentences(p):
                sents.append(s)
                owner.append(i)
        sv = np.array(list(emb.embed(sents)), dtype=np.float32)
        t2 = time.perf_counter()
        q = np.array(next(iter(emb.query_embed(item["question"]))), dtype=np.float32)
        index[item["id"]] = {"pv": pv, "sv": sv, "owner": np.array(owner), "q": q,
                             "para_seconds": t1 - t0, "sent_seconds": t2 - t1}
        if n % 20 == 0:
            print(f"ants {split} {n}/{len(items)}", flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, index=np.array(index, dtype=object))
    return index


def para_scores(ix: dict, q: np.ndarray, mode: str) -> np.ndarray:
    ps = ix["pv"] @ q
    if mode == "paragraph":
        return ps
    ss = ix["sv"] @ q
    best = np.full(len(ps), -np.inf)
    np.maximum.at(best, ix["owner"], ss)
    return best if mode == "sentence" else np.maximum(ps, best)


def top(scores: np.ndarray, k: int, exclude=()) -> list[int]:
    s = scores.copy()
    s[list(exclude)] = -np.inf
    return [int(i) for i in np.argsort(-s)[:k]]


def main() -> None:
    emb = TextEmbedding(EMBEDDER, cache_dir=str(ROOT / "models" / "fastembed"), threads=4)
    out = ROOT / "results" / "L2_sentences"
    out.mkdir(parents=True, exist_ok=True)
    per_q, rows = [], []
    for split in ("dev", "test"):
        items = load_split(split)
        index = build_index(emb, split)
        for item in items:
            ix = index[item["id"]]
            gold = set(item["gold_paragraphs"])
            picks = {}
            for mode in ("paragraph", "sentence", "both"):
                sc = para_scores(ix, ix["q"], mode)
                for k in (1, 2, 3):
                    picks[f"{mode}_top{k}"] = top(sc, k)
                # second round: re-query with question + the first hit's text
                first = top(sc, 1)
                q2 = np.array(next(iter(emb.query_embed(
                    item["question"] + " " + item["paragraphs"][first[0]]["text"]))), dtype=np.float32)
                picks[f"{mode}_two_round"] = first + top(para_scores(ix, q2, mode), 1, exclude=first)
            for v, p in picks.items():
                per_q.append({"split": split, "id": item["id"], "type": item["type"], "variant": v,
                              "pulled": " ".join(map(str, p)), "gold": " ".join(map(str, sorted(gold))),
                              "all_gold_pulled": gold <= set(p)})
        src = pd.read_csv(ROOT / "results" / "L0" / "metrics.csv")["queen_prompt_tokens"].mean()
        stats = {
            "paragraph": (np.mean([index[i["id"]]["para_seconds"] for i in items]),
                          np.mean([index[i["id"]]["pv"].nbytes for i in items])),
            "sentence": (np.mean([index[i["id"]]["sent_seconds"] for i in items]),
                         np.mean([index[i["id"]]["sv"].nbytes for i in items])),
        }
        stats["both"] = tuple(a + b for a, b in zip(stats["paragraph"], stats["sentence"]))
        df = pd.DataFrame([r for r in per_q if r["split"] == split])
        for (v, t), g in df.groupby(["variant", "type"]):
            mode = v.rsplit("_", 2 if v.endswith("two_round") else 1)[0]
            rows.append({"split": split, "variant": v, "type": t, "n": len(g),
                         "all_gold_pulled": round(g["all_gold_pulled"].mean(), 4),
                         "ant_seconds_per_document": round(float(stats[mode][0]), 3),
                         "storage_bytes_per_source_token": round(float(stats[mode][1]) / src, 2)})
    for name, data in (("metrics.csv", per_q), ("summary.csv", rows)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, list(data[0]))
            w.writeheader()
            w.writerows(data)

    s = pd.DataFrame(rows)
    print(s.pivot_table(index="variant", columns=["split", "type"], values="all_gold_pulled").to_string())
    print(s[s.split == "test"].groupby(s.variant.str.split("_").str[0])[
        ["ant_seconds_per_document", "storage_bytes_per_source_token"]].first())

    # --- split the original L2 errors: did the ants miss, or did the queen? ------
    l2 = pd.read_csv(ROOT / "results" / "L2" / "metrics.csv")
    pulled = pd.DataFrame(per_q)
    pulled = pulled[pulled.split == "test"].assign(
        variant=lambda d: d.variant.str.replace("paragraph_", "", regex=False))
    m = l2.merge(pulled[["id", "variant", "pulled", "all_gold_pulled"]], on=["id", "variant"])
    m[["variant", "id", "type", "pulled", "all_gold_pulled", "correct"]].to_csv(
        ROOT / "results" / "L2" / "pulled.csv", index=False)
    es = m.groupby(["variant", "type"]).apply(lambda g: pd.Series({
        "n": len(g),
        "gold_pulled": int(g.all_gold_pulled.sum()),
        "accuracy_when_gold_pulled": round(g[g.all_gold_pulled].correct.mean(), 3),
        "accuracy_when_gold_missed": round(g[~g.all_gold_pulled].correct.mean(), 3) if (~g.all_gold_pulled).any() else None,
    }), include_groups=False).reset_index()
    es.to_csv(ROOT / "results" / "L2" / "error_split.csv", index=False)
    print(es.to_string())


if __name__ == "__main__":
    main()
