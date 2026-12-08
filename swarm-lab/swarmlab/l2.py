"""L2: vector ants with a query pull.

Ants: a small embedding model turns each paragraph into one vector, once,
without seeing the question. Query pull: the question becomes a vector and the
best-matching paragraphs are pulled by dot product. The queen reads only those.

Variants
  top1 / top2 / top3   one query round, k paragraphs
  two_round            pull 1, then re-query with question + that paragraph and
                       pull 1 more (same reading load as top2)

  python -m swarmlab.l2 --split test
"""
import argparse
import csv
import time

import numpy as np
import pandas as pd
from fastembed import TextEmbedding

from .baseline import SYSTEM, queen_prompt
from .config import ROOT, load_config
from .data import load_split
from .llm import ChatClient
from .metrics import RunLogger, summarize

EMBEDDER = "BAAI/bge-small-en-v1.5"      # 33M parameters, 384 dimensions, CPU
VARIANTS = ["top1", "top2", "top3", "two_round"]


def para_text(p: dict) -> str:
    return f"## {p['title']}\n{p['text']}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    cfg = load_config()
    am = cfg["answer_model"]
    client = ChatClient(am["base_url"], am["model"], am["temperature"])
    emb = TextEmbedding(EMBEDDER, cache_dir=str(ROOT / "models" / "fastembed"), threads=4)
    items = load_split(args.split)[: args.limit]
    out_dir = ROOT / "results" / "L2"
    suffix = "" if args.split == "test" else f"_{args.split}"
    (out_dir / f"metrics{suffix}.csv").unlink(missing_ok=True)

    # source size per question = what the whole-document baseline read
    l0 = pd.read_csv(ROOT / "results" / "L0" / "metrics.csv").set_index("id")["queen_prompt_tokens"].to_dict()

    # --- ants: encode every paragraph once, question-blind, cached -------------
    index = {}
    for item in items:
        t0 = time.perf_counter()
        vecs = np.array(list(emb.embed([para_text(p) for p in item["paragraphs"]])), dtype=np.float32)
        index[item["id"]] = (vecs, time.perf_counter() - t0)

    loggers = {v: RunLogger("L2", v, args.split, cfg["cost"]["usd_per_compute_hour"],
                            filename=f"metrics{suffix}.csv") for v in VARIANTS}
    recall = {v: [] for v in VARIANTS}

    def pull(q: str, vecs: np.ndarray, k: int, exclude=()) -> list[int]:
        scores = vecs @ np.array(next(iter(emb.query_embed(q))), dtype=np.float32)
        scores[list(exclude)] = -np.inf
        return [int(i) for i in np.argsort(-scores)[:k]]

    for n, item in enumerate(items):
        vecs, ant_s = index[item["id"]]
        paras = item["paragraphs"]
        for v in VARIANTS:
            t0 = time.perf_counter()
            if v == "two_round":
                first = pull(item["question"], vecs, 1)
                picked = first + pull(item["question"] + " " + paras[first[0]]["text"], vecs, 1, exclude=first)
            else:
                picked = pull(item["question"], vecs, int(v[-1]))
            retrieval_s = time.perf_counter() - t0
            context = "\n\n".join(para_text(paras[i]) for i in sorted(picked))
            out = client.chat(SYSTEM, queen_prompt(context, item["question"]), am["max_answer_tokens"])
            row = loggers[v].log(
                item, out.text, queen_prompt_tokens=out.prompt_tokens,
                queen_completion_tokens=out.completion_tokens, queen_seconds=out.wall_seconds,
                source_tokens=l0.get(item["id"], 0), ant_seconds=ant_s, retrieval_seconds=retrieval_s,
                storage_bytes=vecs.nbytes)
            recall[v].append((item["type"], set(item["gold_paragraphs"]) <= set(picked)))
            print(f"[{n + 1}/{len(items)}] {v:9s} {item['type']:11s} ok={row['correct']!s:5s} "
                  f"gold={recall[v][-1][1]!s:5s} tok={out.prompt_tokens}", flush=True)

    rows = []
    for v in VARIANTS:
        for s in loggers[v].summary():
            hits = [h for t, h in recall[v] if s["type"] in ("all", t)]
            rows.append({"variant": v, **s, "all_gold_paragraphs_pulled": round(sum(hits) / len(hits), 4)})
    with open(out_dir / f"summary{suffix}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(pd.DataFrame(rows)[["variant", "type", "answer_accuracy", "tokens_read_by_queen",
                              "total_compute_seconds", "all_gold_paragraphs_pulled"]].to_string())


if __name__ == "__main__":
    main()
