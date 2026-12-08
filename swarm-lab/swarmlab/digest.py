"""Pre-digested facts: ants rewrite each paragraph into standalone facts, once,
question-blind; the queen reads the facts of the pulled paragraphs, not the text.

The ant is the same 1.5B model as the queen, so any gain comes from the
pre-digestion, not from a stronger model. Paragraph choice is the L2 `top3`
pull, so results compare directly with L2 top3 (raw text of the same paragraphs).
Only paragraphs that get pulled are digested here to save time; since ants never
see the question, the stored facts are the same as a full pre-pass would give.

  python -m swarmlab.digest [--limit N]
"""
import argparse
import json

import pandas as pd

from .baseline import queen_prompt
from .config import ROOT, load_config
from .data import load_split
from .llm import ChatClient
from .metrics import RunLogger, write_summary

ANT_SYSTEM = ("You rewrite a passage as a list of short standalone facts. One fact per line. "
              "Every fact must name its subject in full (never 'he', 'she', 'it', 'they', 'the film'). "
              "Keep every name, number, date and place. Do not add anything that is not in the passage.")
QUEEN_SYSTEM = ("You answer questions using only the provided facts. "
                "Reply with the shortest possible answer: a name, number, date, short phrase, or yes/no. "
                "No explanation, no full sentence.")
OUT = ROOT / "results" / "digest"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    cfg = load_config()
    am = cfg["answer_model"]
    client = ChatClient(am["base_url"], am["model"], am["temperature"])
    OUT.mkdir(parents=True, exist_ok=True)
    facts_path = OUT / "facts.jsonl"
    facts = {}
    if facts_path.exists():
        facts = {(r["id"], r["paragraph"]): r for r in map(json.loads, open(facts_path))}

    pulled = pd.read_csv(ROOT / "results" / "L2" / "pulled.csv")
    pulled = pulled[pulled.variant == "top3"].set_index("id")["pulled"].to_dict()
    l2 = pd.read_csv(ROOT / "results" / "L2" / "metrics.csv")
    l2 = l2[l2.variant == "top3"].set_index("id")
    log = RunLogger("digest", "facts_top3", "test", cfg["cost"]["usd_per_compute_hour"])
    done = log.done_ids()

    for n, item in enumerate(load_split("test")[: args.limit]):
        if item["id"] in done:
            continue
        picks = sorted(int(i) for i in pulled[item["id"]].split())
        ant_seconds, blocks, storage = 0.0, [], 0
        for i in picks:
            key = (item["id"], i)
            if key not in facts:
                p = item["paragraphs"][i]
                out = client.chat(ANT_SYSTEM, f"Title: {p['title']}\n\nPassage:\n{p['text']}\n\nFacts:", 260)
                facts[key] = {"id": item["id"], "paragraph": i, "title": p["title"], "facts": out.text,
                              "ant_seconds": round(out.wall_seconds, 3), "ant_prompt_tokens": out.prompt_tokens,
                              "ant_completion_tokens": out.completion_tokens, "source_chars": len(p["text"])}
                with open(facts_path, "a") as f:
                    f.write(json.dumps(facts[key], ensure_ascii=False) + "\n")
            r = facts[key]
            ant_seconds += r["ant_seconds"]
            storage += len(r["facts"].encode())
            blocks.append(f"## {r['title']}\n{r['facts']}")
        out = client.chat(QUEEN_SYSTEM, queen_prompt("\n\n".join(blocks), item["question"]).replace("Document:", "Facts:"),
                          am["max_answer_tokens"])
        row = log.log(item, out.text, queen_prompt_tokens=out.prompt_tokens,
                      queen_completion_tokens=out.completion_tokens, queen_seconds=out.wall_seconds,
                      source_tokens=int(l2.loc[item["id"], "queen_prompt_tokens"]),
                      ant_seconds=ant_seconds + float(l2.loc[item["id"], "ant_seconds"]),
                      retrieval_seconds=float(l2.loc[item["id"], "retrieval_seconds"]), storage_bytes=storage)
        print(f"[{n + 1}] {item['type']:11s} ok={row['correct']!s:5s} raw_ok={l2.loc[item['id'], 'correct']!s:5s} "
              f"tok={out.prompt_tokens} (raw {l2.loc[item['id'], 'queen_prompt_tokens']}) ant={ant_seconds:.0f}s", flush=True)

    summary = log.summary()
    write_summary(OUT / "summary.csv", summary)
    for s in summary:
        print(s)


if __name__ == "__main__":
    main()
