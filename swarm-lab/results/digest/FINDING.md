# Pre-digested facts finding

1. No gain: with ants rewriting the three pulled paragraphs as standalone facts, the queen scored 47% against 50% on the raw text of the same paragraphs (single-fact 54% against 64%, two-hop 40% against 36%; test split, differences within noise except the single-fact drop is the larger one).
2. The queen read 19% fewer tokens (387 against 479), but each paragraph cost the ant 8.1 s to digest on this CPU, so compute per correct answer rose to 66 s when ant time is charged in full; that cost only pays back if a paragraph is reused across many questions.
3. Question-blind rewriting by a 1.5B ant drops or blurs details that single-fact questions need (10 answers lost, 5 gained), as the brief's known limits predicted; the facts are 73% of the source length, so little is saved in exchange.
