"""The one judge used by every experiment. Deterministic, no model involved.

correct = normalised exact match with any gold answer, OR (for gold answers
that are not yes/no) the normalised gold appears as a whole-token span inside
the normalised prediction. The second clause forgives "Paris, France" vs
"Paris" without a model judge. Token F1 is logged alongside as a softer view.
"""
import re
import string
from collections import Counter

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans("", "", string.punctuation)


def normalize(s: str) -> str:
    s = s.lower().translate(_PUNCT)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def _contains(pred: list[str], gold: list[str]) -> bool:
    n = len(gold)
    return any(pred[i:i + n] == gold for i in range(len(pred) - n + 1))


def is_correct(prediction: str, golds: list[str]) -> bool:
    p = normalize(prediction)
    for g in golds:
        g = normalize(g)
        if not g:
            continue
        if p == g:
            return True
        if g not in ("yes", "no") and _contains(p.split(), g.split()):
            return True
    return False


def f1(prediction: str, golds: list[str]) -> float:
    best = 0.0
    p = normalize(prediction).split()
    for g in golds:
        g = normalize(g).split()
        common = sum((Counter(p) & Counter(g)).values())
        if not common:
            continue
        prec, rec = common / len(p), common / len(g)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best
