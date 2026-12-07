import json
import random

import pandas as pd

from src.monitoring.drift import load_current, run_drift
from src.monitoring.features import FEATURE_COLUMNS, char_entropy, max_consonant_run, text_features


def test_text_features():
    f = text_features("ab12")
    assert f["text_length"] == 4 and f["digit_ratio"] == 0.5 and f["vowel_ratio"] == 0.25
    assert char_entropy("aaaa") == 0.0 and abs(char_entropy("ab") - 1.0) < 1e-9
    assert max_consonant_run("strengths") == 5


def test_no_drift_on_same_distribution(reference_csv, tmp_path):
    ref = pd.read_csv(reference_csv)
    cur = ref.sample(n=300, random_state=0)
    s = run_drift(cur, tmp_path, trigger=False, reference_path=reference_csv, threshold=0.5)
    assert not s["dataset_drift"]
    assert (tmp_path / "drift_report.html").exists() and (tmp_path / "drift_summary.json").exists()


def test_drift_detected_and_retrain_hook_fires(reference_csv, tmp_path, monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    rng = random.Random(0)
    rows = []
    for _ in range(300):
        t = "".join(rng.choices("0123456789abcdef", k=32))
        r = text_features(t)
        r.update(lm_log_perplexity=5.5, dga_probability=0.99)
        rows.append(r)
    s = run_drift(pd.DataFrame(rows), tmp_path, trigger=True, reference_path=reference_csv, threshold=0.5)
    assert s["dataset_drift"] and s["retrain_triggered"] and s["trigger_channel"] == "file"
    trig = json.loads((tmp_path / "retrain_trigger.json").read_text())
    assert trig["reason"] == "data_drift"


def test_load_current_reads_prediction_log(tmp_path):
    log = tmp_path / "predictions.jsonl"
    row = dict.fromkeys(FEATURE_COLUMNS, 1.0)
    log.write_text("\n".join([json.dumps({"event": "prediction", **row})] * 3 + ["not json",
                                                                                    json.dumps({"event": "request"})]))
    assert len(load_current(log)) == 3
