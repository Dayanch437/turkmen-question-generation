"""Evaluation metrics tailored for Turkmen (agglutinative) Question Generation.

Includes chrF (character n-gram F-score), ROUGE-L, and Token F1.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import List


def _tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", (text or "").lower(), flags=re.UNICODE)


def _char_ngrams(text: str, n: int) -> Counter:
    cleaned = re.sub(r"\s+", "", (text or "").lower())
    if len(cleaned) < n:
        return Counter()
    return Counter(cleaned[i : i + n] for i in range(len(cleaned) - n + 1))


def chrf_score(hypothesis: str, reference: str, max_n: int = 6, beta: float = 2.0) -> float:
    """Compute chrF score (0-100). Ideal for morphologically rich Turkic languages."""
    if not hypothesis or not reference:
        return 0.0

    precisions = []
    recalls = []
    for n in range(1, max_n + 1):
        hyp_ng = _char_ngrams(hypothesis, n)
        ref_ng = _char_ngrams(reference, n)
        if not hyp_ng or not ref_ng:
            continue
        overlap = sum((hyp_ng & ref_ng).values())
        p = overlap / sum(hyp_ng.values())
        r = overlap / sum(ref_ng.values())
        precisions.append(p)
        recalls.append(r)

    if not precisions:
        return 0.0

    avg_p = sum(precisions) / len(precisions)
    avg_r = sum(recalls) / len(recalls)
    if avg_p + avg_r == 0:
        return 0.0

    beta_sq = beta * beta
    score = (1 + beta_sq) * avg_p * avg_r / (beta_sq * avg_p + avg_r)
    return round(score * 100, 2)


def rouge_l_score(hypothesis: str, reference: str) -> float:
    """Compute ROUGE-L F1 score (0-100) via Longest Common Subsequence."""
    hyp_tokens = _tokenize(hypothesis)
    ref_tokens = _tokenize(reference)
    if not hyp_tokens or not ref_tokens:
        return 0.0

    m, n = len(hyp_tokens), len(ref_tokens)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            temp = dp[j]
            if hyp_tokens[i - 1] == ref_tokens[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = temp
    lcs = dp[n]
    if lcs == 0:
        return 0.0

    precision = lcs / m
    recall = lcs / n
    f1 = 2 * precision * recall / (precision + recall)
    return round(f1 * 100, 2)


def token_f1(prediction: str, ground_truth: str) -> float:
    """Compute token-level F1 score (0-1) for short-answer grading."""
    pred_tokens = Counter(_tokenize(prediction))
    truth_tokens = Counter(_tokenize(ground_truth))
    if not pred_tokens or not truth_tokens:
        return 0.0
    common = sum((pred_tokens & truth_tokens).values())
    if common == 0:
        return 0.0
    precision = common / sum(pred_tokens.values())
    recall = common / sum(truth_tokens.values())
    return round(2 * precision * recall / (precision + recall), 3)


def best_match_scores(generated_questions: List[str], reference_questions: List[str]) -> dict:
    """For each reference question, find the best matching generated question."""
    if not generated_questions or not reference_questions:
        return {"chrf": 0.0, "rouge_l": 0.0}

    chrf_vals = []
    rouge_vals = []
    for ref in reference_questions:
        chrf_vals.append(max(chrf_score(gen, ref) for gen in generated_questions))
        rouge_vals.append(max(rouge_l_score(gen, ref) for gen in generated_questions))

    return {
        "chrf": round(sum(chrf_vals) / len(chrf_vals), 2),
        "rouge_l": round(sum(rouge_vals) / len(rouge_vals), 2),
    }
