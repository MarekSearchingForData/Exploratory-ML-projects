# L2 finding

1. With one vector per paragraph and a query pull, the queen reads 4-8x fewer tokens (about 200-480 instead of 1,552) and accuracy is level with or slightly above the whole-document baseline (45-54% against 47%); compute per correct answer falls from 26.4 s to 11-14 s.
2. Two-hop is the weak spot: one query round pulls both needed paragraphs only 60% of the time at 2 paragraphs and 76% at 3; a second query round scored best on two-hop (40% against 34% baseline) without pulling both passages more often (56%).
3. With 50 questions per type the differences between variants are within noise (roughly +/-13 points), the index is about 10 bytes per source token (larger than the text), and ant time (3.9 s per document, charged in full to every question here) is most of the remaining compute, so reuse across questions is where the saving grows.
