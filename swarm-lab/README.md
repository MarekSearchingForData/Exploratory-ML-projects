# Swarm lab

Exploratory lab from `docs/swarm-lab-brief.md`: can many cheap workers pre-digest
text so a stronger model reads far less and still answers correctly?

Self-contained in this folder. Nothing here touches the job agent.

## Layout

| Path | What |
|---|---|
| `config.yaml` | Fixed dataset, answer model, cost rate |
| `data/qa/{dev,test}.jsonl` | The frozen QA task (100 + 100 questions) |
| `swarmlab/data.py` | Rebuilds the QA task from public sources |
| `swarmlab/judge.py` | The one answer judge used everywhere |
| `swarmlab/metrics.py` | Shared per-question logger and summary |
| `swarmlab/baseline.py` | L0: queen reads the whole document |
| `swarmlab/chart.py` | Chart for a results folder |
| `results/<id>/` | `metrics.csv`, `summary.csv`, `chart.png`, `FINDING.md` |
| `LAB_NOTES.md` | One dated entry per session |

## QA task (qa-v1)

- 100 single-fact questions from SQuAD v1.1 dev: the gold paragraph plus 9 other
  paragraphs from the same Wikipedia article.
- 100 two-hop questions from HotpotQA distractor dev: 2 gold paragraphs plus 8
  distractors (bridge and comparison questions).
- Split 50/50 into dev and test, stratified by type. Tune on dev, report on test.
- Each item stores its paragraphs and `gold_paragraphs`, so retrieval experiments
  can be scored on whether the right passages were pulled.
- Both sources are CC BY-SA 4.0.

## Run on the desktop (LM Studio)

```bash
pip install -r requirements.txt
# LM Studio: load the answer model, start the server (default http://localhost:1234/v1)
export SWARMLAB_MODEL=<model id shown by LM Studio>
python -m swarmlab.baseline --split test
python -m swarmlab.chart L0
python -m pytest tests
```

Delete `results/L0/metrics.csv` first to re-run from scratch; otherwise the run
resumes and skips questions already logged.

## Run without LM Studio (CPU stand-in)

```bash
pip install "llama-cpp-python[server]"
python -c "from huggingface_hub import hf_hub_download as d; d('Qwen/Qwen2.5-1.5B-Instruct-GGUF','qwen2.5-1.5b-instruct-q4_k_m.gguf',local_dir='models')"
python -m llama_cpp.server --model models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  --model_alias qwen2.5-1.5b-instruct --n_ctx 8192 --port 1234
```

## Metrics

`answer_accuracy`, `tokens_read_by_queen`, `total_compute_seconds`
(ants + retrieval + queen, wall clock), `storage_bytes_per_source_token`, and the
headline `cost_per_correct_answer`. Cost is compute seconds priced at
`cost.usd_per_compute_hour` in `config.yaml`, which is a placeholder rate until
the owner sets a real one; `compute_seconds_per_correct_answer` and
`queen_tokens_per_correct_answer` are reported next to it and need no price.
