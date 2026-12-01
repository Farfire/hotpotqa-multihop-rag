"""HotpotQA answer metrics: normalized exact match and token precision/recall/F1.

Mirrors the official `hotpot_evaluate_v1.py` answer scoring (yes/no/noanswer get
no partial credit), plus stripping of numeric citations like "[1]".
"""

import re
import string
from collections import Counter


def normalize_answer(answer: str) -> str:
    """Strip numeric citations, lowercase, remove punctuation/articles/extra spaces."""
    answer = re.sub(r"\[\d+\]", "", answer).lower()
    answer = "".join(c for c in answer if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", answer).split())


def score_answer(prediction: str, gold: str) -> dict[str, float]:
    """Exact match, token precision, recall and F1 against a single reference."""
    predicted, expected = normalize_answer(prediction), normalize_answer(gold)
    exact = float(predicted == expected)
    zero = {"em": exact, "precision": exact, "recall": exact, "f1": exact}
    special = ("yes", "no", "noanswer")
    if predicted != expected and (predicted in special or expected in special):
        return zero
    overlap = sum((Counter(predicted.split()) & Counter(expected.split())).values())
    if not overlap:
        return zero
    precision, recall = overlap / len(predicted.split()), overlap / len(expected.split())
    return {
        "em": exact,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall),
    }
