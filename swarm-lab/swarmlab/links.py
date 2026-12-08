"""L2 follow-up: a second view per paragraph (who/what it names), retrieval only.

Each paragraph gets two records, both made without seeing the question:
  meaning view  one 384-d vector (as in L2)
  names view    the set of names it mentions (capitalised spans + its title)

Pull: first paragraph by meaning; then follow the names view from that
paragraph to the one sharing the rarest names with it. No queen is involved;
the measure is whether both gold paragraphs of a two-hop question are pulled.

  python -m swarmlab.links
"""
import csv
import math
import re
import time
from collections import Counter

import numpy as np
from fastembed import TextEmbedding

from .config import ROOT
from .data import load_split
from .l2 import EMBEDDER, para_text

NAME = re.compile(r"\b(?:[A-Z][\w'’.-]*|\d{4})(?:\s+(?:of|the|de|van|and|&)?\s*(?:[A-Z][\w'’.-]*|\d{4}))*")
STOP = {"The", "A", "An", "In", "It", "He", "She", "They", "This", "His", "Her", "On", "At", "As", "After",
        "During", "For", "From", "By", "With", "There", "These", "Its", "Their", "But", "And", "When"}


def names(p: dict) -> set[str]:
    found = {m.group().strip(" .") for m in NAME.finditer(p["text"])}
    found = {n for n in found if n not in STOP and len(n) > 2}
    return found | {p["title"]}


def link_scores(sets: list[set], src: int) -> np.ndarray:
    df = Counter(n for s in sets for n in s)
    out = np.zeros(len(sets))
    for j, s in enumerate(sets):
        if j != src:
            out[j] = sum(math.log(len(sets) / df[n]) + 0.1 for n in sets[src] & s)
    return out


def main() -> None:
    emb = TextEmbedding(EMBEDDER, cache_dir=str(ROOT / "models" / "fastembed"), threads=4)
    out_dir = ROOT / "results" / "L2_links"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, per_q = [], []
    for split in ("dev", "test"):
        items = [x for x in load_split(split) if x["type"] == "two_hop"]
        hits = Counter()
        name_seconds = 0.0
        for item in items:
            paras = item["paragraphs"]
            vecs = np.array(list(emb.embed([para_text(p) for p in paras])), dtype=np.float32)
            q = np.array(next(iter(emb.query_embed(item["question"]))), dtype=np.float32)
            t0 = time.perf_counter()
            sets = [names(p) for p in paras]
            name_seconds += time.perf_counter() - t0
            sim = vecs @ q
            order = [int(i) for i in np.argsort(-sim)]
            gold = set(item["gold_paragraphs"])

            def follow(start: list[int]) -> int:
                """Best paragraph linked by names to any already-pulled one; meaning breaks ties."""
                score = sum(link_scores(sets, s) for s in start) + 0.01 * sim
                score[start] = -np.inf
                return int(np.argmax(score))

            picks = {
                "meaning_top2": order[:2],
                "meaning1_plus_names1": order[:1] + [follow(order[:1])],
                "meaning_top3": order[:3],
                "meaning2_plus_names1": order[:2] + [follow(order[:2])],
                "meaning1_plus_names2": None,
            }
            first = order[:1] + [follow(order[:1])]
            picks["meaning1_plus_names2"] = first + [follow(first)]
            for v, p in picks.items():
                ok = gold <= set(p)
                hits[v] += ok
                per_q.append({"split": split, "id": item["id"], "variant": v, "pulled": " ".join(map(str, p)),
                              "gold": " ".join(map(str, sorted(gold))), "both_gold_pulled": ok})
        for v, h in hits.items():
            rows.append({"split": split, "variant": v, "paragraphs_read": 2 if v in ("meaning_top2", "meaning1_plus_names1") else 3,
                         "n": len(items), "both_gold_pulled": round(h / len(items), 4),
                         "names_view_seconds_per_document": round(name_seconds / len(items), 5)})
    for name, data in (("metrics.csv", per_q), ("summary.csv", rows)):
        with open(out_dir / name, "w", newline="") as f:
            w = csv.DictWriter(f, list(data[0]))
            w.writeheader()
            w.writerows(data)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
