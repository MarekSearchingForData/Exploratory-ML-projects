"""Build the fixed QA task: 100 single-fact + 100 two-hop questions, dev/test split.

Each question carries its own document as a list of titled paragraphs, so later
experiments can chunk on paragraph boundaries and score retrieval against
`gold_paragraphs`.

Sources (both CC BY-SA 4.0):
  single_fact: SQuAD v1.1 validation   (rajpurkar/squad)
  two_hop:     HotpotQA distractor validation (hotpotqa/hotpot_qa)
"""
import json
import random
from collections import defaultdict

import pandas as pd
from huggingface_hub import hf_hub_download

from .config import ROOT, load_config

QA_DIR = ROOT / "data" / "qa"


def _parquet(repo: str, filename: str) -> pd.DataFrame:
    path = hf_hub_download(repo, filename, repo_type="dataset", cache_dir=ROOT / "data" / "raw")
    return pd.read_parquet(path)


def build_single_fact(n: int, k: int, rng: random.Random) -> list[dict]:
    df = _parquet("rajpurkar/squad", "plain_text/validation-00000-of-00001.parquet")
    by_title = defaultdict(list)
    for ctx, title in zip(df["context"], df["title"]):
        if ctx not in by_title[title]:
            by_title[title].append(ctx)
    rows = df.sample(frac=1.0, random_state=rng.randrange(2**31)).to_dict("records")
    out, used_contexts = [], set()
    for r in rows:
        if len(out) == n:
            break
        others = [c for c in by_title[r["title"]] if c != r["context"]]
        if len(others) < k - 1 or r["context"] in used_contexts:
            continue
        used_contexts.add(r["context"])
        paras = rng.sample(others, k - 1)
        gold_pos = rng.randrange(k)
        paras.insert(gold_pos, r["context"])
        title = r["title"].replace("_", " ")
        out.append({
            "id": f"sf-{r['id']}",
            "type": "single_fact",
            "question": r["question"],
            "answers": sorted(set(r["answers"]["text"])),
            "paragraphs": [{"title": title, "text": p} for p in paras],
            "gold_paragraphs": [gold_pos],
        })
    return out


def build_two_hop(n: int, k: int, rng: random.Random) -> list[dict]:
    df = _parquet("hotpotqa/hotpot_qa", "distractor/validation-00000-of-00001.parquet")
    rows = df.sample(frac=1.0, random_state=rng.randrange(2**31)).to_dict("records")
    out = []
    for r in rows:
        if len(out) == n:
            break
        titles = list(r["context"]["title"])
        sents = [list(s) for s in r["context"]["sentences"]]
        gold_titles = set(r["supporting_facts"]["title"])
        gold = [i for i, t in enumerate(titles) if t in gold_titles]
        if len(titles) != k or len(gold) != 2:
            continue
        out.append({
            "id": f"th-{r['id']}",
            "type": "two_hop",
            "subtype": r["type"],            # bridge | comparison
            "question": r["question"],
            "answers": [r["answer"]],
            "paragraphs": [{"title": t, "text": "".join(s).strip()} for t, s in zip(titles, sents)],
            "gold_paragraphs": gold,
        })
    return out


def build() -> None:
    cfg = load_config()["dataset"]
    rng = random.Random(cfg["seed"])
    k = cfg["paragraphs_per_document"]
    items = build_single_fact(cfg["n_single_fact"], k, rng) + build_two_hop(cfg["n_two_hop"], k, rng)
    splits = {"dev": [], "test": []}
    for qtype in ("single_fact", "two_hop"):
        group = [x for x in items if x["type"] == qtype]
        rng.shuffle(group)
        cut = round(len(group) * cfg["test_fraction"])
        splits["test"] += group[:cut]
        splits["dev"] += group[cut:]
    QA_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        with open(QA_DIR / f"{name}.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(name, len(rows), {t: sum(r["type"] == t for r in rows) for t in ("single_fact", "two_hop")})


def load_split(name: str) -> list[dict]:
    with open(QA_DIR / f"{name}.jsonl") as f:
        return [json.loads(line) for line in f]


def document_text(item: dict) -> str:
    return "\n\n".join(f"## {p['title']}\n{p['text']}" for p in item["paragraphs"])


if __name__ == "__main__":
    build()
