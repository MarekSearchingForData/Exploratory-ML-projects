# L3 finding

1. A coarse first pass on the first N numbers of each vector, followed by a re-rank of 20 candidates on the full vector, matches full search: from N=128 with the ordinary embedder (bge-small) and from N=32 with the truncation-trained one (nomic v1.5), on a 1,000-paragraph pool.
2. Searching on the tip alone degrades as the brief predicted for an ordinary embedder (two-hop 56% at 128 numbers against 74% full) and holds up far better with the truncation-trained one (74% at 128 against 80% full).
3. The saving is search work and first-pass storage, which is negligible at this pool size (microseconds per query); it does not change what the queen reads. Differences of a few points are within noise at 50 questions per type.
