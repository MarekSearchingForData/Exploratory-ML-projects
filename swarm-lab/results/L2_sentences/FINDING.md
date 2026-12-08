# L2 per-sentence vectors finding

1. Negative result: one vector per sentence did not pull the two needed paragraphs more often than one vector per paragraph (2 pulled: 54% against 60%; 3 pulled: 68% against 76%; using both kinds: 58% and 76%; test split, dev agrees).
2. It costs more: about 44 bytes per source token against 10, and 5.6 s of ant time per document on top of 3.7 s.
3. Splitting the earlier L2 errors shows the queen is the larger limit on two-hop: when both paragraphs were pulled she was right 42-54% of the time, and 15-23% when one was missed (`results/L2/error_split.csv`).
