"\"\"\"Evaluation metrics helpers for image captioning.\"\"\""

from __future__ import annotations

import collections
from typing import Iterable, List, Sequence

import nltk
from nltk.translate.meteor_score import meteor_score


def _ensure_nltk():
    for resource in ["wordnet", "omw-1.4"]:
        try:
            nltk.data.find(f"corpora/{resource}")
        except LookupError:
            nltk.download(resource)


def compute_meteor(
    references: Sequence[str], hypothesis: str
) -> float:
    _ensure_nltk()
    refs = [ref.lower() for ref in references]
    return float(meteor_score(refs, hypothesis.lower()))


def lcs_length(x: List[str], y: List[str]) -> int:
    m, n = len(x), len(y)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m - 1, -1, -1):
        for j in range(n - 1, -1, -1):
            if x[i] == y[j]:
                dp[i][j] = 1 + dp[i + 1][j + 1]
            else:
                dp[i][j] = max(dp[i + 1][j], dp[i][j + 1])
    return dp[0][0]


def compute_rouge_l(reference: str, hypothesis: str) -> float:
    ref_tokens = reference.lower().split()
    hyp_tokens = hypothesis.lower().split()
    lcs = lcs_length(ref_tokens, hyp_tokens)
    if lcs == 0:
        return 0.0
    recall = lcs / len(ref_tokens)
    precision = lcs / len(hyp_tokens) if hyp_tokens else 0.0
    if recall + precision == 0:
        return 0.0
    beta = precision / (recall + 1e-12)
    return ((1 + beta**2) * recall * precision) / (recall + beta**2 * precision + 1e-12)


def evaluate_corpus(
    references: Iterable[str], predictions: Iterable[str]
):
    refs = list(references)
    hyps = list(predictions)
    assert len(refs) == len(hyps), "references/predictions size mismatch"
    meteor_scores = []
    rouge_scores = []
    for ref, hyp in zip(refs, hyps):
        meteor_scores.append(compute_meteor([ref], hyp))
        rouge_scores.append(compute_rouge_l(ref, hyp))
    return {
        "METEOR": float(sum(meteor_scores) / len(meteor_scores)),
        "ROUGE-L": float(sum(rouge_scores) / len(rouge_scores)),
    }

