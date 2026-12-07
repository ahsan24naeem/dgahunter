"""Shared fixtures: a tiny, freshly trained model bundle so API tests need no DVC data."""
from __future__ import annotations

import random
import string
from dataclasses import asdict

import joblib
import numpy as np
import pytest
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.models.charlm import CharGPT, CharLMConfig

BENIGN = ["google", "facebook", "wikipedia", "amazon", "github", "youtube", "twitter", "netflix", "linkedin",
          "reddit", "microsoft", "apple", "paypal", "dropbox", "spotify", "stackoverflow", "medium", "quora"]


def _dga(rng: random.Random) -> str:
    return "".join(rng.choices(string.ascii_lowercase + string.digits, k=rng.randint(10, 16)))


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    rng = random.Random(0)
    texts = BENIGN * 5 + [_dga(rng) for _ in range(90)]
    labels = [0] * (len(BENIGN) * 5) + [1] * 90
    pipe = Pipeline([("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(1, 3))),
                     ("clf", LogisticRegression(max_iter=500))]).fit(texts, labels)
    root = tmp_path_factory.mktemp("models")
    (root / "baseline").mkdir()
    joblib.dump({"pipeline": pipe, "threshold": 0.5}, root / "baseline" / "model.joblib")
    torch.manual_seed(0)
    cfg = CharLMConfig(d_model=32, n_layers=1, n_heads=2)
    (root / "charlm").mkdir()
    torch.save({"config": asdict(cfg), "state_dict": CharGPT(cfg).state_dict(),
                "calibration": {"coef": 1.5, "intercept": -5.0}, "threshold_score": 3.5, "threshold_prob": 0.5},
               root / "charlm" / "model.pt")
    return root


@pytest.fixture(scope="session")
def reference_csv(tmp_path_factory):
    from src.monitoring.features import text_features

    rng = random.Random(1)
    rows = []
    for t in BENIGN * 10 + [_dga(rng) for _ in range(180)]:
        r = text_features(t)
        r.update(lm_log_perplexity=float(np.random.default_rng(len(t)).normal(3, 0.3)),
                 dga_probability=0.9 if any(c.isdigit() for c in t) else 0.1)
        rows.append(r)
    import pandas as pd

    path = tmp_path_factory.mktemp("ref") / "reference_features.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path
