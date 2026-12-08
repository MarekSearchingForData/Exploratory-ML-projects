# L2 names-view finding

1. Negative result: adding a second view per paragraph (the names it mentions) and following shared names from the first hit did not pull the second two-hop paragraph more often than meaning alone, and usually did worse (2 paragraphs: 44% against 60%; 3 paragraphs: 74% against 76%; test split, 50 questions, dev agrees).
2. The names view was crude (capitalised spans matched as exact strings, no model), and this dataset's filler paragraphs were chosen to share names with the question, so shared names point at filler as often as at the partner paragraph.
3. This does not rule out a second view; it says a view needs to carry a sharper signal than raw name overlap, and that the question should steer which link is followed.
