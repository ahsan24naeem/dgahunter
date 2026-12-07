"""DVC stage `build_reference`: drift-monitoring reference from the Phase-1 test split.

Scores a stratified sample of the test split with the serving models and stores only numeric
features (no raw domains) in monitoring/reference_features.csv, which ships with the API image.
"""
from __future__ import annotations

import pandas as pd

from src.serving.model_service import ModelService
from src.utils import DATA_PROCESSED, MODELS, ROOT, get_logger, load_params, set_seed

log = get_logger("build_reference")


def main() -> None:
    params = load_params()
    p, seed = params["monitoring"], params["seed"]
    set_seed(seed)
    test = pd.read_csv(DATA_PROCESSED / "test.csv", keep_default_na=False)
    n = min(p["reference_rows"], len(test))
    sample = test.sample(n=n, random_state=seed)
    svc = ModelService(model_dir=MODELS, primary=p["primary_model"])
    svc.load()
    if not svc.ready:
        raise SystemExit(f"serving models missing: {svc.load_errors}")
    rows = []
    for i in range(0, n, 500):
        batch = sample["domain"].iloc[i: i + 500].tolist()
        rows += [svc.monitoring_row(pr) for pr in svc.predict(batch, explain=False)]
    out = ROOT / "monitoring" / "reference_features.csv"
    out.parent.mkdir(exist_ok=True)
    df = pd.DataFrame(rows).round(6)
    df.to_csv(out, index=False)
    log.info("reference: %d rows, mean DGA probability %.3f -> %s", len(df), df["dga_probability"].mean(), out)


if __name__ == "__main__":
    main()
