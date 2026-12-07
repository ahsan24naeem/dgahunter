"""Cheap, model-free features of a domain label, used for data-drift monitoring.

Every scored request is summarised by these numbers (plus the model outputs), so drift can be
measured without storing raw training data next to the service.
"""
from __future__ import annotations

import math
from collections import Counter

VOWELS = set("aeiou")
FEATURE_COLUMNS = [
    "text_length", "digit_ratio", "vowel_ratio", "max_consonant_run", "char_entropy", "n_dots",
    "lm_log_perplexity", "dga_probability",
]


def char_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    n = len(text)
    return -sum(c / n * math.log2(c / n) for c in counts.values())


def max_consonant_run(text: str) -> int:
    best = run = 0
    for ch in text:
        if ch.isalpha() and ch not in VOWELS:
            run += 1
            best = max(best, run)
        else:
            run = 0
    return best


def text_features(text: str) -> dict[str, float]:
    n = max(len(text), 1)
    return {
        "text_length": float(len(text)),
        "digit_ratio": sum(ch.isdigit() for ch in text) / n,
        "vowel_ratio": sum(ch in VOWELS for ch in text) / n,
        "max_consonant_run": float(max_consonant_run(text)),
        "char_entropy": char_entropy(text),
        "n_dots": float(text.count(".")),
    }
