# Lab notes

## 2026-12-07 — L0 harness and baseline

**Ran**
- Built the fixed QA task `qa-v1`: 100 single-fact (SQuAD) + 100 two-hop (HotpotQA distractor), 10 paragraphs per document, split 50/50 dev/test.
- Built the shared judge, metrics logger and whole-document baseline runner (any OpenAI-compatible server).
- Ran the baseline on the test split in a cloud container: no GPU, no LM Studio. Answer model was a CPU stand-in, Qwen2.5-1.5B-Instruct Q4_K_M via llama.cpp.

**Learned**
- Baseline: 47% accuracy (60% single-fact, 34% two-hop), 1,552 queen tokens and 12.4 s per question, 26.4 compute seconds per correct answer.
- Documents are short (about 1,400-1,700 tokens), so nothing was truncated. There is little room to show token savings at this length; longer documents would make the test harder for the baseline and more favourable to ants.
- The deterministic judge under-counts on two-hop: several misses are near-right answers ("Mississippi" vs "Laurel, Mississippi") and a few HotpotQA gold answers are whole sentences.
- PyTorch GPU acceleration on the RX 9070 XT is still unconfirmed (brief section 4); not testable here.

**Next**
- Owner steered toward protocols and small-scale experiments before more harness work: a spec for the shared vector representation, toy binding/decompile experiments, and a small Airflow-style task runner. Waiting on confirmation of that reading.
- Re-run L0 on the desktop with the LM Studio model to get the real baseline.
- Open: compute price for the cost metric, rented-compute ceiling, own documents vs public only.
