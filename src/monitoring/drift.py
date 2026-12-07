"""Data / prediction drift with Evidently + retraining trigger.

Compares recent traffic (feature rows written by the API to logs/predictions.jsonl, or the API's
in-memory window) against the reference built from the Phase-1 test split
(monitoring/reference_features.csv, DVC stage `build_reference`).

If the share of drifted features reaches `monitoring.drift_share_threshold` (params.yaml) the
retraining hook fires:
  * with GITHUB_TOKEN + GITHUB_REPOSITORY set -> GitHub `repository_dispatch` (event `retrain`),
    which starts .github/workflows/retrain.yml (dvc pull -> dvc repro -> dvc push -> redeploy);
  * always -> writes <out>/retrain_trigger.json for auditing.

CLI:  python -m src.monitoring.drift --current logs/predictions.jsonl [--trigger]
"""
from __future__ import annotations

import argparse
import json
import os
import warnings
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import requests

from src.monitoring.features import FEATURE_COLUMNS
from src.utils import ROOT, get_logger, load_params, write_json

log = get_logger("drift")
REFERENCE_PATH = ROOT / "monitoring" / "reference_features.csv"


def load_current(path: Path) -> pd.DataFrame:
    rows = []
    with open(path) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("event") == "prediction":
                rows.append(rec)
    return pd.DataFrame(rows)


def run_drift(current: pd.DataFrame, out_dir: Path, trigger: bool = False,
              reference_path: Path = REFERENCE_PATH, threshold: float | None = None) -> dict:
    from evidently.metric_preset import DataDriftPreset
    from evidently.report import Report

    if threshold is None:
        threshold = load_params().get("monitoring", {}).get("drift_share_threshold", 0.5)
    reference = pd.read_csv(reference_path)
    cols = [c for c in FEATURE_COLUMNS if c in reference.columns and c in current.columns]
    ref, cur = reference[cols].astype(float), current[cols].astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = Report(metrics=[DataDriftPreset(drift_share=threshold)])
        report.run(reference_data=ref, current_data=cur)
    result = report.as_dict()["metrics"]
    dataset, table = result[0]["result"], result[1]["result"]
    drifted = {c: round(float(v["drift_score"]), 6)
               for c, v in table["drift_by_columns"].items() if v["drift_detected"]}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report.save_html(str(out_dir / "drift_report.html"))
    summary = {
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "reference_rows": int(len(ref)), "current_rows": int(len(cur)),
        "drift_share": round(float(dataset["share_of_drifted_columns"]), 4),
        "drift_share_threshold": threshold,
        "dataset_drift": bool(dataset["dataset_drift"]),
        "drifted_features": drifted,
        "current_mean_dga_probability": round(float(cur["dga_probability"].mean()), 4),
        "reference_mean_dga_probability": round(float(ref["dga_probability"].mean()), 4),
        "report_html": str(out_dir / "drift_report.html"),
        "retrain_triggered": False,
    }
    if summary["dataset_drift"] and trigger:
        summary["retrain_triggered"], summary["trigger_channel"] = fire_retrain(summary, out_dir)
    write_json(summary, out_dir / "drift_summary.json")
    return summary


def fire_retrain(summary: dict, out_dir: Path) -> tuple[bool, str]:
    payload = {"reason": "data_drift", "drift_share": summary["drift_share"],
               "drifted_features": list(summary["drifted_features"])}
    write_json({"requested_at_utc": summary["checked_at_utc"], **payload}, out_dir / "retrain_trigger.json")
    token, repo = os.environ.get("GITHUB_TOKEN"), os.environ.get("GITHUB_REPOSITORY")
    if not (token and repo):
        log.warning("drift detected; GITHUB_TOKEN/GITHUB_REPOSITORY not set -> wrote retrain_trigger.json only")
        return True, "file"
    r = requests.post(
        f"https://api.github.com/repos/{repo}/dispatches",
        headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
        json={"event_type": "retrain", "client_payload": payload}, timeout=20,
    )
    ok = r.status_code in (200, 204)
    log.info("repository_dispatch retrain -> HTTP %s", r.status_code)
    return ok, "github_repository_dispatch" if ok else f"github_error_{r.status_code}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--current", default="logs/predictions.jsonl", help="API prediction log (JSON lines)")
    ap.add_argument("--reference", default=str(REFERENCE_PATH))
    ap.add_argument("--out", default="reports/drift")
    ap.add_argument("--trigger", action="store_true", help="fire the retraining hook when drift is detected")
    args = ap.parse_args()
    current = load_current(Path(args.current))
    if len(current) < 30:
        raise SystemExit(f"only {len(current)} predictions in {args.current}; need >= 30")
    s = run_drift(current, Path(args.out), trigger=args.trigger, reference_path=Path(args.reference))
    log.info("drift_share=%.3f dataset_drift=%s retrain_triggered=%s drifted=%s",
             s["drift_share"], s["dataset_drift"], s["retrain_triggered"], list(s["drifted_features"]))


if __name__ == "__main__":
    main()
