"""L0 baseline: the queen reads the whole document, no ants.

  python -m swarmlab.baseline --split test
"""
import argparse

from .config import load_config
from .data import document_text, load_split
from .llm import ChatClient
from .metrics import RunLogger, write_summary

SYSTEM = ("You answer questions using only the provided document. "
          "Reply with the shortest possible answer: a name, number, date, short phrase, or yes/no. "
          "No explanation, no full sentence.")


def queen_prompt(context: str, question: str) -> str:
    return f"Document:\n{context}\n\nQuestion: {question}\nAnswer:"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    cfg = load_config()
    am = cfg["answer_model"]
    client = ChatClient(am["base_url"], am["model"], am["temperature"])
    log = RunLogger("L0", "whole_document", args.split, cfg["cost"]["usd_per_compute_hour"],
                    filename="metrics.csv" if args.split == "test" else f"metrics_{args.split}.csv")
    items = load_split(args.split)[: args.limit]
    done = log.done_ids()
    for i, item in enumerate(items):
        if item["id"] in done:
            continue
        doc = document_text(item)
        truncated = len(doc) > am["max_document_chars"]
        out = client.chat(SYSTEM, queen_prompt(doc[: am["max_document_chars"]], item["question"]),
                          am["max_answer_tokens"])
        row = log.log(item, out.text, queen_prompt_tokens=out.prompt_tokens,
                      queen_completion_tokens=out.completion_tokens, queen_seconds=out.wall_seconds,
                      source_tokens=out.prompt_tokens, truncated=truncated)
        print(f"[{i + 1}/{len(items)}] {item['type']:11s} ok={row['correct']!s:5s} "
              f"tok={out.prompt_tokens} {out.wall_seconds:.1f}s  {out.text[:50]!r}", flush=True)

    summary = log.summary()
    suffix = "" if args.split == "test" else f"_{args.split}"
    write_summary(log.dir / f"summary{suffix}.csv", summary)
    for s in summary:
        print(s)


if __name__ == "__main__":
    main()
