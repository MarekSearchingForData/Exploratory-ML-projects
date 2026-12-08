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

## 2026-12-08 — L2 vector ants, one vector per paragraph

**Ran**
- Went to L2 ahead of L1 at the owner's steer toward the vector route.
- Ants: bge-small-en-v1.5 (33M parameters, 384 dimensions, CPU) encodes each paragraph once, question-blind. Query pull by dot product. Queen is the same Qwen2.5-1.5B stand-in as L0.
- Variants on the test split: 1, 2, 3 pulled paragraphs; 2 paragraphs over two query rounds.

**Learned**
- Queen reads 4-8x less at equal or slightly better accuracy (45-54% vs 47%). Best overall: two query rounds, 54% at 348 tokens.
- Single-fact: the right paragraph is pulled 92% of the time at 1 paragraph, 98% at 2.
- Two-hop: both paragraphs pulled 60% (2 paragraphs), 76% (3), 56% (two rounds). Retrieval misses the second passage often, and the queen is weak even when she has the whole document (34%).
- Differences between variants are within noise at 50 questions per type.
- Index is about 10 bytes per source token. Ant encoding is 3.9 s per document on this CPU and dominates compute once the queen reads little.
- Not yet run from the brief's L2 list: several vectors per chunk (late interaction).

**Next**
- Owner's idea: add groups and mid-level ants based on these results. The two-hop retrieval gap (second passage not pulled) is the place a linking tier would be tested.
- Per-question record of which paragraphs were pulled is not saved; add it so queen errors can be split from retrieval errors.
- Still open: re-run L0 and L2 on the desktop model; longer documents.

## 2026-12-08 — second view per paragraph (names), retrieval only

**Ran**
- Owner's idea: record more than one kind of information per paragraph. Tested a "names" view (capitalised spans plus title) next to the meaning vector; pull the first paragraph by meaning, then follow shared names. Two-hop questions, dev and test, no queen.

**Learned**
- No gain, usually a loss: both paragraphs pulled 44% (1 meaning + 1 names) against 60% (2 by meaning) on test. See `results/L2_links/`.
- Raw name overlap is too blunt here; HotpotQA distractors share names with the question by construction.

**Next**
- Candidate sharper views: questions-this-paragraph-answers vectors written by a small model; per-sentence vectors (late interaction); name links filtered by the question.

## 2026-12-08 — per-sentence vectors and L2 error split

**Ran**
- Several vectors per paragraph (one per sentence, title prepended), paragraph scored by its best vector; paragraph-only, sentence-only and both; dev and test; retrieval only.
- Re-derived which paragraphs each L2 variant pulled (`results/L2/pulled.csv`) and split queen accuracy by whether the gold paragraphs were pulled (`results/L2/error_split.csv`).

**Learned**
- Per-sentence vectors: no gain on two-hop, slightly worse, at 4-5x the storage and 2.5x the ant time. No queen run was done because retrieval did not improve.
- Error split, two-hop: queen right 42-54% when both paragraphs were pulled, 15-23% when not. Even perfect retrieval would leave this queen near 45-50% on two-hop.
- Error split, single-fact: queen right about 65-72% when the paragraph was pulled, 0% when not; the pull succeeds 92-98% of the time, so the remaining single-fact errors are the queen's (and the strict judge's).

**Next**
- The retrieval side has been pushed three ways (two rounds, names view, sentence vectors) with no gain on two-hop. The next lever is the queen: re-run with the desktop model, or test a mid tier that pre-joins the two pulled facts into one statement.
- Longer documents and L4 (binding capacity) still open.

## 2026-12-08 — L3 pyramid (multi-depth) vectors

**Ran**
- Owner's pyramid idea: simple information at the tip (few numbers), more detail lower down. Tested as truncated vectors on a pooled 1,000-paragraph index per split: tip-only search, and a funnel (shortlist 20 on the tip, re-rank on the full vector). Two embedders: bge-small (not trained for truncation) and nomic-embed-text-v1.5 (trained for it).

**Learned**
- Funnel equals full search from 128 numbers (bge-small) and from 32 (nomic). Tip-only needs a truncation-trained model to hold up.
- nomic full vectors: two-hop both-in-top-3 80% against 74% for bge-small; single-fact top-1 64% against 72%. A possible swap for the two-hop gap, not yet tested with the queen.
- Search cost is microseconds at this size; the pyramid pays off only on large pools.

**Next**
- Content pyramid (gist of a document at the tip, paragraphs, sentences) not tested; this is where mid-level ants would sit.

## 2026-12-08 — crowd of ants voting

**Ran**
- Owner's idea: hundreds of ants do the same job, strong themes stay, weak ones fade. Retrieval only, pooled index. Same-kind crowd (random 32-number slices of one vector, voting) at 1-300 ants; mixed crowd (bge paragraph view, bge sentence view, nomic) fused by reciprocal rank.

**Learned**
- Same-kind crowd converges on the single full-vector ant and stops there. An identical ant run 100 times gives 100 identical answers; the ants must differ to add anything.
- Mixed crowd of two different embedders matched or beat the best member on both question types. Costs one extra embedding pass per paragraph.
- Not tested with the queen.

**Next**
- Queen run on the mixed crowd (bge + nomic) to see whether better retrieval moves answer accuracy, given the queen is the larger limit on two-hop.

## 2026-12-08 — pre-digested facts (text ants, question-blind)

**Ran**
- Owner's framing: weak machines do the bulk ahead of time and trade storage for compute, so the model has an easier job. Tested the text version: a 1.5B ant rewrites each pulled paragraph as standalone facts (same model as the queen, same three paragraphs as L2 top3); queen answers from the facts. This is close to the brief's L1, question-blind, without a merge tier.

**Learned**
- 47% against 50% for raw text. Single-fact fell (54% vs 64%), two-hop rose slightly (40% vs 36%, 3 gained and 1 lost). 19% fewer queen tokens.
- Ant cost 8.1 s per paragraph; facts are 73% of the source length.
- The L1 gate in the brief applies: summaries from question-blind ants lose detail, so the stored form must keep the original text reachable.

**Next**
- Candidates that keep the text and add to it instead of replacing it: stored question-answer pairs per paragraph (lookup at question time), or a mid tier that joins the pulled facts once the question is known.
- Desktop re-run with a stronger queen remains the biggest open item.
