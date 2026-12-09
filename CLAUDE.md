# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

DGAHunter detects algorithmically generated (DGA) malware domains from raw characters. It is an MLOps course project in two phases:
- **Phase 1:** a reproducible DVC pipeline that trains and compares models, tracked in MLflow on DagsHub.
- **Phase 2:** production serving with FastAPI and Gradio, Docker, CI/CD to GHCR and AWS EC2, Prometheus/Grafana, and Evidently drift monitoring that triggers retraining.

Python 3.11 is the target (3.12 also works; 3.13 does not, because the pinned torch build doesn't support it).

## Commands

```bash
# Setup
pip install -r requirements.txt                      # training/pipeline deps
pip install -r requirements-serve.txt                # API/UI/monitoring deps (tests need both)

# Tests and lint (config in pyproject.toml; CI runs exactly these)
python -m pytest -q
python -m pytest tests/test_api.py::test_predict_single_and_batch -q   # single test
ruff check src tests scripts

# Pipeline (DVC; only stages whose deps/params changed re-run)
dvc repro                       # full pipeline
dvc repro train_baseline        # one stage (plus any upstream stages that are stale)
dvc exp run -S charlm.epochs=6  # experiment with overridden params
dvc metrics show / dvc params diff / dvc dag
dvc pull models/baseline models/charlm   # just the serving models

# Serving
uvicorn src.api.main:app --port 8000          # API; Gradio UI mounted at /ui, docs at /docs
docker compose up --build                     # api + drift-monitor + prometheus + grafana
python scripts/simulate_traffic.py --profile drift --n 500 --check-drift
python -m src.monitoring.drift --current logs/predictions.jsonl --out reports/drift [--trigger]
```

Every pipeline stage is a module run with `python -m src.<path>` from the repo root. Imports are absolute (`from src.x import ...`), so always run from the root.

## Architecture

### Pipeline (dvc.yaml)
`ingest → validate → preprocess → {train_baseline, train_charlm, train_canine_lora} → evaluate → register`, plus `build_reference` for monitoring.

- **All hyperparameters live in `params.yaml`.** Each stage in `dvc.yaml` declares the param keys and source files it depends on. If you add a param or an import to a stage, also add it to that stage's `params:`/`deps:` in `dvc.yaml`, or DVC won't re-run the stage when it changes.
- **Editing a Phase-1 training module invalidates its DVC stage and forces retraining.** Even a formatting-only change counts. That's why `pyproject.toml` waives some ruff rules for those files (`per-file-ignores`) instead of reformatting them. Don't reformat or "clean up" `src/evaluate.py`, `src/data/ingest.py` or `src/models/{baseline,charlm,canine_lora}.py` unless you mean to retrain.
- `validate` fails the pipeline on any data violation. `preprocess` writes the splits and holds out whole DGA families (`preprocess.holdout_families`) as an unseen-family test set.
- `register` picks whichever of `mlflow.candidates` has the best **validation** ROC-AUC, registers it as `dgahunter-detector` and moves it to Staging.
- `src/utils.py` holds the shared paths (`ROOT`, `MODELS`, …), `load_params`, `set_seed`, `resolve_device` and `setup_mlflow`. MLflow credentials come from `.env` (see `.env.example`). Without them, tracking falls back to a local store unless `REQUIRE_REMOTE_TRACKING=1` is set.

### Models
- **baseline:** char n-gram TF-IDF + LogisticRegression, saved as `models/baseline/model.joblib` (`{"pipeline", "threshold"}`).
- **charlm:** a small GPT-style char LM trained on **benign domains only**. Log-perplexity is the anomaly score, and a Platt calibration turns it into a probability. Saved as `models/charlm/model.pt` (`config`, `state_dict`, `calibration`, thresholds). `src/models/charlm.py` also exposes `load_checkpoint`, `score_texts` and `char_surprise`, which serving reuses.
- **canine_lora:** a LoRA fine-tune of `google/canine-s`. It can be turned off with `lora.enabled: false`; the stage then still succeeds, and the hybrid falls back to baseline + charlm.
- `src/models/pyfunc.py` wraps the models as MLflow pyfuncs that take raw domains.

### Domain normalisation must match between training and serving
`src.data.preprocess.domain_to_text` removes the public suffix offline (tldextract without network access) and a leading `www.`, so models never see TLDs. Serving calls the same function after `normalise_domain` (which strips the scheme, path, port and userinfo). Any change to it affects training data and live inference alike.

### Serving (`src/serving/model_service.py`, `src/api/`)
- `ModelService.from_env()` loads baseline and charlm from `MODEL_DIR`. `PRIMARY_MODEL` (default `baseline`) makes the decision. The char-LM is always scored as well, for per-character explanations and as the drift signal. CANINE is **not** served (too heavy for a free-tier CPU container). If a model fails to load, the service records it in `load_errors` and falls back to whatever did load.
- `src/api/main.py`: the `score()` function is the one scoring path shared by the API and the Gradio UI (`src/api/ui.py`). It updates the Prometheus metrics (`src/api/metrics.py`), appends to the in-memory `RECENT` window and writes JSON lines to `$LOG_DIR/predictions.jsonl`.
- Env vars: `MODEL_DIR`, `PRIMARY_MODEL`, `RISK_THRESHOLDS`, `LOG_DIR`, `MAX_BATCH`, `MONITOR_WINDOW`, `GIT_SHA`, `PORT`.

### Monitoring and retraining
- `src/monitoring/features.py::text_features` computes the drift features. `build_reference` (DVC stage) writes `monitoring/reference_features.csv` from the test split. This CSV is git-tracked (an exception in `.gitignore`) and copied into the Docker image.
- `src/monitoring/drift.py` runs Evidently against the prediction log. With `--trigger`, once the drifted-feature share reaches `monitoring.drift_share_threshold`, it sends a GitHub `repository_dispatch` (`retrain`), which needs `GITHUB_TOKEN` and `GITHUB_REPOSITORY`.
- Prometheus/Grafana config is in `monitoring/` (alert rules, a provisioned dashboard).

### Tests
`tests/conftest.py` trains a tiny baseline and a random tiny CharGPT in a temp dir. API and monitoring tests therefore need **no DVC data or real models**; they point `MODEL_DIR`/`LOG_DIR` at temp dirs. `tests/test_models.py` builds a tiny CANINE config, so it needs the training deps installed.

### CI/CD
Workflows are in `.github/workflows/`. Secrets: `DAGSHUB_USERNAME`, `DAGSHUB_TOKEN`, `AWS_ROLE_ARN` (GitHub OIDC role); variables: `AWS_REGION`, `EC2_INSTANCE_ID`, `APP_URL`.
- `ci.yml`: ruff → pytest → `dvc pull` models → docker build → smoke test → push to GHCR → deploy (main only): copy the image to ECR, then run `/opt/dgahunter/deploy.sh` on the EC2 instance through SSM, then check the live `/health` reports the commit. AWS infra is created by `deploy/aws/setup_ec2.sh`. The AWS account is on the Free plan, where App Runner is unavailable.
- `retrain.yml`: `dvc repro --force` → `dvc push` → commit `dvc.lock`.

## Data and artifacts
`data/`, `models/`, `predictions/` and all `*.pt`/`*.joblib`/`*.csv` files are DVC-managed and gitignored; the DVC remote is DagsHub. `metrics/*.json` and `reports/` are small and committed to git. The Docker build context needs `models/baseline/model.joblib` and `models/charlm/model.pt` to be present locally.
