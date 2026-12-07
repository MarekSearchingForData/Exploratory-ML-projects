---
brief_id: swarm-lab
title: Swarm and exotic-architecture efficiency lab
version: 1
date: 2026-12-07
owner: Marek
priority: exploratory         # failure is acceptable here; the job agent comes first
status: ready_for_L0
depends_on: none              # separate repository from the job agent
format_notes: >
  Prose sections give intent. YAML blocks are the source of truth. Experiment
  ids are stable. Every experiment has a baseline, a metric and a stop rule.
---

# Swarm lab: exploratory brief

## 1. Goal

Find out whether many cheap workers can pre-digest information so that one
stronger model reads far less and still answers correctly, and learn what
unconventional architectures (spiking networks, Kolmogorov-Arnold networks,
hyperdimensional vectors) are worth on ordinary hardware.

The target is lower compute and cost per correct answer. Speed is secondary.

## 2. The idea under test, in the owner's terms

- **Ants.** Many cheap workers each take one chunk of source text and break it
  into vectors, as finely as needed, without knowing the question. Their work
  is cached and reused for every later question.
- **Meanings as lines.** A chunk becomes a bundle of vectors: main meaning,
  secondary meanings, and so on. Each vector is a direction in a space of
  hundreds or thousands of dimensions.
- **Modification vector.** The queen turns what she needs into a query vector.
  A cheap calculation pulls only the stored vectors that match it.
- **Levels.** Swarm, intermediate swarm, then a council or queen that reasons
  over the distilled form instead of the raw text.
- **Universal language.** The tiers share one simple representation.
- **Parallel bridge.** The ant layer runs across many cheap machines side by side.

```yaml
established_names:            # search terms for prior work
  query_pulls_matching_vectors: [attention, cross-attention, late-interaction retrieval, ColBERT]
  bundle_of_vectors_per_chunk: [multi-vector retrieval]
  multi_depth_vectors: [Matryoshka embeddings]
  key_value_binding_with_simple_arithmetic: [hyperdimensional computing, vector symbolic architectures]
  vectors_handed_to_a_model_as_tokens: [soft prompts, prompt compression, vision-encoder projection]
  compute_once_reuse: [KV cache, embedding cache]
  network_of_networks: [Kolmogorov-Arnold networks, hypernetworks]
  splitting_a_model_across_machines: [Petals, mixture of experts, speculative decoding]
```

## 3. Read this first (instructions to the coding agent)

1. Keep this repository separate from the job agent. Nothing here may touch
   real applications or the owner's mailbox.
2. Run experiments in the order given. A gate says when a later one is worth doing.
3. Fix the dataset, baseline and metric before running anything. Write results
   to `results/<experiment_id>/` as CSV plus one chart plus a three-line finding.
4. Report negative results plainly. "No saving" is a valid finding.
5. Local first. No rented compute before L5, and never above the budget in section 4.
6. Section 8 lists known limits. Design around them; do not rediscover them.

## 4. Environment and budget

```yaml
environment:
  machine: single desktop, AMD RX 9070 XT 16 GB
  framework: PyTorch
  confirm_first: PyTorch GPU acceleration works on this AMD card and OS; if not, run on CPU and say so
  local_generation: LM Studio server (OpenAI-compatible)
  cloud_models: not needed; trained vector languages only work with open local models
budget:
  rented_compute_usd_per_month: OWNER_TO_SET     # do not rent until this is filled in
  rental_style: by the hour, bounded jobs, shut down on completion
```

## 5. Shared evaluation

```yaml
qa_task:
  purpose: one fixed test of "does the queen still get the right answer"
  corpus: long documents with questions whose answers are known
  include: single-fact questions and two-hop questions (answer needs two separate passages)
  candidates: [a public multi-hop QA set, the owner's own documents with hand-written questions]
  size: 200 questions minimum, split dev / test
  answer_model: one fixed local model for every experiment
metrics:
  - answer_accuracy            # exact or judged match, same judge everywhere
  - tokens_read_by_queen
  - total_compute_seconds      # ants + retrieval + queen, wall and CPU/GPU
  - storage_bytes_per_source_token
  - cost_per_correct_answer    # the headline number
baseline: queen reads the whole document (or as much as fits) with no ants
```

## 6. Experiments

```yaml
experiments:
  - id: L0
    title: Harness and baseline
    do: build the QA task, the metrics logger and the whole-document baseline
    done_when: baseline accuracy and tokens recorded on the test split

  - id: L1
    title: Text ants (does the hierarchy keep enough information?)
    do: ants summarise each chunk in text with a small local model; an intermediate tier merges; queen answers from the merged summary
    variants: [question-blind ants, ants given the question]
    measures: accuracy lost versus baseline, queen tokens saved, total compute
    note: not expected to be efficient; it needs no training and tests the shape in an afternoon
    gate: if question-blind ants lose most two-hop answers, the vector route must keep fine-grained vectors (L2), not summaries

  - id: L2
    title: Vector ants with a query pull
    do: encoder ants turn each chunk into vectors once and cache them; the question becomes a query vector; top matches are pulled; queen answers from only those passages
    variants:
      - one vector per chunk
      - several vectors per chunk (multi-vector, late interaction)
      - several query rounds for two-hop questions
    measures: accuracy versus baseline, queen tokens, index size versus source size
    done_when: accuracy / tokens / storage curve plotted for each variant

  - id: L3
    title: Multi-depth vectors
    do: truncate embeddings to their first N dimensions (Matryoshka-style); coarse search on few dimensions, re-rank on all
    measures: retrieval quality and compute versus N
    needs: an embedding model trained for truncation; otherwise report that plain truncation degrades

  - id: L4
    title: Binding and unbinding (the higher-order dictionary)
    do: hyperdimensional vectors; bind key and value with a simple operation, sum many pairs into one vector, recover a value by applying its key, snap to nearest known item
    measures: recall versus number of pairs stored, for several dimensions; CPU time per lookup
    done_when: capacity curve plotted; state how many items one vector holds at 99% recall

  - id: L5
    title: Parallel bridge
    do: run the L2 ant encoding across N worker processes locally, then across rented cheap nodes with a simple job queue
    measures: throughput versus workers, cost per million source tokens encoded, time lost to transfer and startup
    gate: only rent if local scaling is near-linear and budget is set
    note: ants never talk to each other, so this layer should scale cleanly; measure where it stops

  - id: L6
    title: Vectors as tokens (the pre-computed token idea)
    do: train a small compressor that turns a chunk into a few vectors fed directly into an open local model's input in place of text tokens
    measures: accuracy versus tokens replaced; training cost
    gate: only if L2 shows the queen can answer from retrieved material and a hard residual remains where reading text is the cost
    note: needs training and model internals; the largest piece of work here

  - id: S1
    title: Spiking network starter
    do: small leaky integrate-and-fire classifier on handwritten digits with snnTorch, trained with surrogate gradients; compare with a same-size ordinary network
    measures: accuracy, training time, spikes per inference (the proxy for energy on neuromorphic hardware)
    expectation: slower on GPU/CPU than the ordinary network; the value is the spike count and the learning

  - id: S2
    title: Spiking network on a time signal
    do: same comparison on a load-curve or other time-series task
    measures: forecast error, spikes per step
    gate: after S1 runs end to end

  - id: K1
    title: Kolmogorov-Arnold network on tabular or forecasting data
    do: small KAN versus MLP versus gradient-boosted trees on a load-forecasting-style dataset
    measures: error, parameter count, training time, readability of the learned curves
    expectation: fewer parameters, slower per parameter; suited to smooth numeric problems, not language

  - id: P1
    title: Population search across workers
    do: generate small networks, train and score each on a worker, keep the best, mutate, repeat
    gate: after L5 provides the job queue
```

## 7. Order of work

```yaml
order: [L0, L1, L2, L4, S1, L3, K1, L5, S2, L6, P1]
first_session: [L0, L1]
```

## 8. Known limits (already understood, design around them)

```yaml
known_limits:
  - A fixed-size vector holds a limited amount. Losing nothing means keeping many vectors, about one per small piece of text; the index can exceed the source in size. Accepted trade - storage is cheap, compute is not.
  - Ants that do not know the question can distil away the one detail that matters. Mitigations - keep fine-grained vectors, keep pointers to raw text, let the queen send several rounds of queries.
  - Two-hop questions need a second query the queen can only form after the first answer.
  - Text ants are slow because each writes word by word. Vector ants do one pass. The saving lives in the vector route.
  - A learned vector language is tied to one model's internals. It works with open local models, not with ChatGPT or Gemini.
  - Inside a model layer everything depends on everything, so a swarm helps at coarse seams (chunks, experts, drafts), not inside a layer.
  - Bound hyperdimensional vectors get noisy as items are added and need a clean-up step.
  - Spiking networks simulated on CPU or GPU cost more compute than ordinary ones. Energy savings need neuromorphic hardware.
  - Multi-model scatter-and-reflect multiplies token use by models times rounds.
```

## 9. Deliverables

```yaml
deliverables:
  per_experiment: [results/<id>/metrics.csv, results/<id>/chart.png, results/<id>/FINDING.md]
  running: LAB_NOTES.md           # one dated entry per session - what ran, what was learned, what is next
  end_of_first_pass: SUMMARY.md   # cost per correct answer for baseline, L1, L2; go / no-go on L5 and L6
```

## 10. Open questions for the owner

```yaml
open_questions:
  - Monthly ceiling for rented compute?
  - Which documents matter most for the QA task - public benchmark only, or your own material too?
  - Preferred time-series dataset for S2 and K1?
```
