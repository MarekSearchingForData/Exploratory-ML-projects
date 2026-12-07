"""Shared metrics logger: one CSV row per question, one summary per run.

Every experiment fills the same columns so results are comparable:
  ant_seconds / retrieval_seconds / queen_seconds  -> total_compute_seconds
  queen_prompt_tokens                              -> tokens_read_by_queen
  storage_bytes, source_tokens                     -> storage_bytes_per_source_token
Ant work that is cached and reused across questions is charged once per
document via `ant_seconds` on the questions that use that document.
"""
import csv
from pathlib import Path

from .config import ROOT
from .judge import f1, is_correct

FIELDS = [
    "experiment", "variant", "split", "id", "type", "correct", "f1",
    "queen_prompt_tokens", "queen_completion_tokens", "source_tokens",
    "ant_seconds", "retrieval_seconds", "queen_seconds", "total_compute_seconds",
    "storage_bytes", "truncated", "prediction", "gold",
]


class RunLogger:
    def __init__(self, experiment: str, variant: str, split: str, usd_per_compute_hour: float,
                 filename: str = "metrics.csv"):
        self.meta = {"experiment": experiment, "variant": variant, "split": split}
        self.rate = usd_per_compute_hour
        self.dir = ROOT / "results" / experiment
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / filename
        self.rows: list[dict] = []
        if self.path.exists():           # resume support
            with open(self.path) as f:
                self.rows = [r for r in csv.DictReader(f)
                             if r["variant"] == variant and r["split"] == split]
            for r in self.rows:
                r["correct"] = r["correct"] in ("True", "1")
                for k in FIELDS[6:15]:
                    r[k] = float(r[k])
        else:
            with open(self.path, "w", newline="") as f:
                csv.DictWriter(f, FIELDS).writeheader()

    def done_ids(self) -> set[str]:
        return {r["id"] for r in self.rows}

    def log(self, item: dict, prediction: str, *, queen_prompt_tokens: int, queen_completion_tokens: int,
            queen_seconds: float, source_tokens: int, ant_seconds: float = 0.0,
            retrieval_seconds: float = 0.0, storage_bytes: int = 0, truncated: bool = False) -> dict:
        row = {
            **self.meta, "id": item["id"], "type": item["type"],
            "correct": is_correct(prediction, item["answers"]),
            "f1": round(f1(prediction, item["answers"]), 4),
            "queen_prompt_tokens": queen_prompt_tokens,
            "queen_completion_tokens": queen_completion_tokens,
            "source_tokens": source_tokens,
            "ant_seconds": round(ant_seconds, 3), "retrieval_seconds": round(retrieval_seconds, 3),
            "queen_seconds": round(queen_seconds, 3),
            "total_compute_seconds": round(ant_seconds + retrieval_seconds + queen_seconds, 3),
            "storage_bytes": storage_bytes, "truncated": truncated,
            "prediction": prediction.replace("\n", " ")[:300], "gold": " | ".join(item["answers"]),
        }
        self.rows.append(row)
        with open(self.path, "a", newline="") as f:
            csv.DictWriter(f, FIELDS).writerow(row)
        return row

    def summary(self) -> list[dict]:
        return summarize(self.rows, self.rate)


def summarize(rows: list[dict], usd_per_compute_hour: float) -> list[dict]:
    out = []
    for label in ("single_fact", "two_hop", "all"):
        g = [r for r in rows if label == "all" or r["type"] == label]
        if not g:
            continue
        n, n_ok = len(g), sum(bool(r["correct"]) for r in g)
        secs = sum(r["total_compute_seconds"] for r in g)
        toks = sum(r["queen_prompt_tokens"] for r in g)
        src = sum(r["source_tokens"] for r in g)
        out.append({
            "type": label, "n": n,
            "answer_accuracy": round(n_ok / n, 4),
            "mean_f1": round(sum(r["f1"] for r in g) / n, 4),
            "tokens_read_by_queen": round(toks / n, 1),
            "total_compute_seconds": round(secs / n, 2),
            "storage_bytes_per_source_token": round(sum(r["storage_bytes"] for r in g) / src, 4) if src else 0.0,
            "queen_tokens_per_correct_answer": round(toks / n_ok, 1) if n_ok else float("inf"),
            "compute_seconds_per_correct_answer": round(secs / n_ok, 2) if n_ok else float("inf"),
            "cost_per_correct_answer_usd": round(secs / 3600 * usd_per_compute_hour / n_ok, 6) if n_ok else float("inf"),
        })
    return out


def write_summary(path: Path, summary: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(summary[0]))
        w.writeheader()
        w.writerows(summary)
