# L0 finding

1. Whole-document baseline on the test split (100 questions, Qwen2.5-1.5B-Instruct Q4_K_M on 4 CPU cores as a stand-in for the desktop model): 47% accuracy overall, 60% single-fact, 34% two-hop.
2. The queen reads about 1,550 tokens and spends 12.4 s per question; that is 3,301 queen tokens and 26.4 compute seconds per correct answer ($0.0015 at the placeholder $0.20/hour rate).
3. The stand-in queen is weak and the judge is strict (some two-hop misses are right answers phrased differently from the gold), so treat these as a floor to re-measure with the LM Studio model, not as the lab's reference numbers.
