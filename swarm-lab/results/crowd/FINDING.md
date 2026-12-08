# Crowd finding

1. A crowd of weak ants (each seeing a random 32 of the 384 numbers, voting) climbs from 30% / 24% with one ant to 66% / 70% with 300 (single-fact / two-hop, test split) and levels off at about what one ant with the full vector gets (72% / 74%): voting recovers the signal, it does not exceed it.
2. A small crowd of different kinds of ant (two embedders, fused by rank) gets the better of each member on both question types at once: 76% / 82% against 72% / 74% and 66% / 82% for the two members alone; dev agrees in direction.
3. Gains of a few points are within noise at 50 questions per type; the firm part is the shape: many copies of the same view add nothing beyond one full view, and difference between ants is what helps.
