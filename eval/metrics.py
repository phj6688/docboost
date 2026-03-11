"""
Evaluation metrics for docboost.
IMMUTABLE after Session 3. Do not modify.
"""
import re
import string
from collections import Counter


def _normalize(text: str) -> list[str]:
    """Lowercase, strip punctuation, tokenize by whitespace."""
    text = text.lower()
    text = re.sub(r"[{}]".format(re.escape(string.punctuation)), " ", text)
    return text.split()


def compute_f1(prediction: str, ground_truth: str) -> float:
    """
    Token-level F1 score between prediction and ground truth.
    Same formula as SQuAD official eval script.
    Returns 0.0 if either string is empty.
    """
    pred_tokens = _normalize(prediction)
    gt_tokens = _normalize(ground_truth)

    if not pred_tokens or not gt_tokens:
        return 0.0

    pred_counter = Counter(pred_tokens)
    gt_counter = Counter(gt_tokens)
    common = pred_counter & gt_counter
    num_common = sum(common.values())

    if num_common == 0:
        return 0.0

    precision = num_common / len(pred_tokens)
    recall = num_common / len(gt_tokens)
    return 2 * precision * recall / (precision + recall)


def compute_token_efficiency(baseline_words: int, treatment_words: int) -> float:
    """
    Fractional overhead: (treatment - baseline) / baseline.
    Positive = treatment used more tokens.
    """
    if baseline_words == 0:
        return 0.0
    return (treatment_words - baseline_words) / baseline_words
