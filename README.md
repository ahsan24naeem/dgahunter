# DGAHunter — GenAI detection of algorithmically generated (DGA) malware domains

**Course:** MLOps — Phase 1 (reproducible pipeline) + Phase 2 (production: API, Docker, CI/CD, cloud, monitoring)
**Team:** Ahsan Naeem (23L-0517) · Aaiza Iqbal (23L-0616) — Section 7A

Malware uses Domain Generation Algorithms (DGAs) to spin up thousands of random-looking
command-and-control domains, so static blocklists fall behind. DGAHunter learns what a *normal*
domain looks like directly from raw characters and flags domains that do not fit:

| Role | Model | Idea |
|---|---|---|
| Baseline | char n-gram TF-IDF + Logistic Regression | classic, non-generative reference |
| Main (generative) | **Char-level GPT language model** (~0.6M params, PyTorch, trained from scratch on benign domains only) | log-perplexity = anomaly score; per-character surprise explains *which part* looked unnatural |
| Main (fine-tuned LLM) | **CANINE-s + LoRA** (Hugging Face Transformers + PEFT, tokenizer-free) | binary benign/DGA classifier, <1% of weights trained |
| Hybrid | LR stack of LM perplexity + classifier logit | combined score |

All models are evaluated identically: threshold tuned on the validation split, precision /
recall / F1 / ROC-AUC / PR-AUC / FPR on the test split, plus an **unseen-family hold-out**
(families `matsnu`, `pykspa`, `symmi` never appear in training), CPU latency and model size.

## Pipeline

```
ingest ─► validate ─► preprocess ─┬─► train_baseline ───┐
                                  ├─► train_charlm ─────┼─► evaluate ─► register (MLflow Registry → Staging)
                                  └─► train_canine_lora ┘
```

| Stage | What it does | Main outputs (DVC-tracked) |
|---|---|---|
| `ingest` | Downloads the Tranco top-1M list (benign) and the 25-family DGA dataset extracted from the 360 Netlab feed (pinned commit). Records SHA-256 checksums. | `data/raw/` |
| `validate` | Schema, dtypes, nulls, label range, domain length range, allowed characters, class volume, #families, duplicates, label conflicts. **Fails the pipeline** on any violation. | `reports/validation_raw.json` |
| `preprocess` | Lower-cases, strips the public suffix offline (`google.co.uk → google`, so models can't cheat on TLDs), de-duplicates, samples, stratified train/val/test split, separate unseen-family hold-out; then leakage checks (no overlap between splits, hold-out families absent from train). | `data/processed/`, `reports/validation_splits.json` |
| `train_baseline` | char 1–4-gram TF-IDF + LogReg | `models/baseline/`, `metrics/baseline.json` |
| `train_charlm` | GPT-style char LM, benign-only, Platt-calibrated to a probability; logged as an MLflow **pyfunc** that accepts raw domains | `models/charlm/`, `metrics/charlm.json` |
| `train_canine_lora` | LoRA fine-tune of `google/canine-s`; logged as pyfunc | `models/canine_lora/`, `metrics/canine_lora.json` |
| `evaluate` | Comparison table, hybrid stack, ROC curves (test + unseen families) | `reports/model_comparison.md`, `reports/roc_*.png`, `metrics/evaluation.json` |
| `register` | Picks the main model with the best **validation** ROC-AUC, registers it as `dgahunter-detector`, transitions it to **Staging** | `reports/registry.json` |

Every stage logs parameters, metrics and artifacts to **MLflow on DagsHub**; all hyper-parameters
live in `params.yaml`, so changing one re-runs only the affected stages.

## Folder structure

```
.
├── dvc.yaml / dvc.lock        # pipeline definition + exact versions of every input/output
├── params.yaml                # all data, model and tracking parameters
├── requirements.txt
├── .env.example               # MLflow/DagsHub credentials template (copy to .env)
├── src/
│   ├── utils.py               # params, seeding, MLflow setup, paths
│   ├── data/
│   │   ├── ingest.py          # stage: ingest
│   │   ├── validate.py        # stage: validate (+ split leakage checks)
│   │   └── preprocess.py      # stage: preprocess
│   ├── models/
│   │   ├── baseline.py        # stage: train_baseline
│   │   ├── charlm.py          # stage: train_charlm (model + training + per-char surprise)
│   │   ├── canine_lora.py     # stage: train_canine_lora
│   │   ├── metrics.py         # shared evaluation protocol
│   │   └── pyfunc.py          # MLflow pyfunc wrappers (raw domain in → probability + risk out)
│   ├── evaluate.py            # stage: evaluate (+ hybrid)
│   └── register.py            # stage: register (Model Registry → Staging)
├── tests/                     # pytest unit tests (validation, preprocessing, models)
├── metrics/                   # small JSON metrics (git-tracked, `dvc metrics show`)
├── reports/                   # validation reports, comparison table, plots
├── data/  models/  predictions/   # DVC-managed, git-ignored
```

## Setup

Python **3.11 or 3.12** (3.11 recommended; macOS 12+ on Apple Silicon). Python 3.13 is not supported by the pinned PyTorch build.

```bash
git clone https://github.com/<github-user>/<repo-name>.git
cd <repo-name>
python3.11 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

No Python 3.11 installed (or your default `python` is 3.13)? Use conda instead:

```bash
conda create -n dgahunter python=3.11 -y
conda activate dgahunter
pip install -r requirements.txt
```

### Credentials (DagsHub = DVC remote + MLflow server)

1. On DagsHub: **Create → New repository → Connect a repository → GitHub**, pick this repo.
2. DagsHub → *User settings → Tokens*: copy your token.
3. Configure MLflow:
   ```bash
   cp .env.example .env      # then fill in user, repo name and token
   ```
4. Configure the DVC remote (credentials go to `.dvc/config.local`, which is never committed):
   ```bash
   dvc remote add -d origin https://dagshub.com/<dagshub-user>/<repo-name>.dvc   # already in .dvc/config
   dvc remote modify origin --local auth basic
   dvc remote modify origin --local user <dagshub-user>
   dvc remote modify origin --local password <dagshub-token>
   ```

## How to run

```bash
dvc pull            # (optional) fetch the exact data/models of the last committed run
dvc repro           # run / resume the full pipeline (only changed stages re-run)
dvc repro --force   # re-run everything from scratch (re-downloads and retrains)
dvc push            # upload data + models to the DagsHub DVC remote
git add dvc.lock metrics reports && git commit -m "pipeline run" && git push
```

Useful commands:

```bash
dvc dag                     # pipeline diagram
dvc metrics show            # metrics of all models
dvc params diff             # what changed vs. last commit
dvc exp run -S charlm.epochs=6 -S lora.lora_r=16    # experiment with new params
pytest -q                   # unit tests
```

Runtime on a laptop CPU: ingest+preprocess ≈ 1 min, baseline ≈ 1–2 min, char-LM ≈ 5–10 min,
CANINE-LoRA ≈ 15–30 min (much faster on Apple-Silicon `mps` or a CUDA GPU; picked automatically).
On a very slow machine set `lora.enabled: false` (or lower `lora.train_samples`) in `params.yaml`;
the stage then succeeds without training and the hybrid falls back to char-LM + baseline.

### Using the registered model

```python
import mlflow, pandas as pd
model = mlflow.pyfunc.load_model("models:/dgahunter-detector/Staging")
model.predict(pd.DataFrame({"domain": ["google.com", "xjw9qk2h1vbz3.net"]}))
#   domain  text  anomaly_score  dga_probability  is_dga  risk
```

## Data sources

* **Benign:** [Tranco](https://tranco-list.eu/) top-1M list (top 200k used). If Tranco is
  unreachable the ingest stage falls back to the Alexa benign rows of the dataset below and records
  this in `data/raw/ingest_meta.json` (`benign_source`).
* **DGA:** 337,500 domains from 25 malware families (13,500 each) extracted from the 360 Netlab
  DGA feed — Cucchiarelli et al., *Algorithmically generated malicious domain names detection based
  on n-grams features*, Expert Systems with Applications 170 (2021);
  [chrmor/DGA_domains_dataset](https://github.com/chrmor/DGA_domains_dataset) (pinned commit).

Raw data and model weights are **never committed to git** — they live in the DVC remote.

## Phase 2 - Production: API, containers, CI/CD, cloud, monitoring

![Architecture](docs/architecture.png)

**Live service:** https://100-31-52-30.sslip.io (UI at `/ui`, API docs at `/docs`) - AWS EC2 (t3.micro, us-east-1)
- MLflow / DagsHub: https://dagshub.com/ahsan24naeem/dgahunter.mlflow

### Inference API (FastAPI) and UI (Gradio)

| Endpoint | Purpose |
|---|---|
| `POST /predict` | `{"domain": "..."}` or `{"domains": [...], "explain": true}` -> DGA probability, verdict, Low/Medium/High risk, per-model scores, char-LM perplexity, per-character surprise |
| `GET /health` | status, loaded models, thresholds, git SHA, uptime |
| `GET /metrics` | Prometheus metrics (requests, latency histogram, errors, risk mix, P(DGA), perplexity, drift) |
| `GET /monitoring/summary` | live stats over the recent prediction window |
| `POST /monitoring/drift` | Evidently drift check of recent traffic vs. the training reference |
| `GET /ui` | Gradio dashboard: score domains, see which characters looked unnatural |

Serving models: the char n-gram classifier makes the decision (best Phase-1 test ROC-AUC 0.976, 4 MB,
<1 ms/domain); the generative char-LM is scored on every request for per-character explanations and as the
input-drift signal. The registered CANINE-LoRA model (MLflow Registry, Staging) needs ~530 MB of base weights
and ~45 ms/domain, so it stays the batch/offline model rather than the free-tier CPU container.

```bash
curl -X POST http://localhost:8000/predict -H 'content-type: application/json' \
     -d '{"domains": ["google.com", "xjw9qk2h1vbz3.net"], "explain": false}'
```

### Run the full stack with one command

Needs Docker Desktop and the serving models (`dvc pull models/baseline models/charlm`, or a Phase-1 `dvc repro`)
plus the drift reference (`dvc repro build_reference`).

```bash
docker compose up --build
```

| Service | URL |
|---|---|
| API + UI | http://localhost:8000 (`/ui`, `/docs`) |
| Prometheus | http://localhost:9090 (alerts: error rate, p95 latency, model not loaded, drift) |
| Grafana | http://localhost:3000 (dashboard "DGAHunter - service and model health", admin/admin) |
| drift-monitor | Evidently check every 5 min on the shared prediction log; fires the retraining hook |

Generate traffic and trigger drift:

```bash
python scripts/simulate_traffic.py --profile normal --n 500 --check-drift   # replays real test domains -> no drift
python scripts/simulate_traffic.py --profile drift  --n 500 --check-drift   # hex-like new family -> drift
```

### CI/CD (GitHub Actions)

`.github/workflows/ci.yml` on every push: **ruff lint -> pytest -> `dvc pull` models from DagsHub -> docker build ->
container smoke test -> push to GHCR (`ghcr.io/ahsan24naeem/dgahunter`) -> deploy to AWS (main)**: the tested image is
copied to ECR and the EC2 instance pulls and restarts it through AWS Systems Manager (no SSH). GitHub authenticates to AWS
with OIDC (a role that only this repo's `main` branch can assume), so no AWS keys are stored on GitHub.
Secrets: `DAGSHUB_USERNAME`, `DAGSHUB_TOKEN`, `AWS_ROLE_ARN`; variables: `AWS_REGION`, `EC2_INSTANCE_ID`, `APP_URL`.

### Monitoring, drift and retraining

- **Service health:** Prometheus metrics + Grafana dashboard + alert rules; structured JSON logs for every request and prediction (`logs/predictions.jsonl`).
- **Data/prediction drift:** `src/monitoring/drift.py` compares 8 features of recent traffic (length, digit/vowel ratio, longest consonant run, entropy, dots, char-LM log-perplexity, P(DGA)) with `monitoring/reference_features.csv` (DVC stage `build_reference`, from the test split) using Evidently; saves an HTML report and a JSON summary.
- **Retraining hook:** when the drifted-feature share reaches `monitoring.drift_share_threshold` (0.5), the monitor sends a GitHub `repository_dispatch` (`retrain`) -> `.github/workflows/retrain.yml` runs `dvc repro --force` (fresh Tranco list, all models, MLflow logging, Staging promotion), `dvc push`, commits the new `dvc.lock` and re-runs CI/CD, which redeploys. The same workflow also runs weekly and on demand.

### Cloud deployment (AWS EC2)

`deploy/aws/setup_ec2.sh` creates everything once (idempotent): an ECR repository, a t3.micro Amazon Linux 2023
instance with Docker and 2 GB swap (security group open on 80/443 only), its instance role (ECR pull + SSM), and the
GitHub OIDC deploy role. On the instance, `deploy/aws/deploy.sh` (installed as `/opt/dgahunter/deploy.sh`) pulls the
image and runs it behind Caddy, which serves `https://<public-ip>.sslip.io` with a Let's Encrypt certificate.

```bash
AWS_PROFILE=<profile> bash deploy/aws/setup_ec2.sh      # prints the GitHub secret/variables to set
aws ec2 stop-instances  --instance-ids <id>            # pause between demos (only the disk is billed)
aws ec2 start-instances --instance-ids <id>            # public IP changes: re-run the CI deploy, update APP_URL
```

`scripts/deploy_hf_space.py` deploys the same image to a Hugging Face Docker Space instead (needs HF PRO).

### Phase 2 files

```
Dockerfile, .dockerignore, docker-compose.yml, requirements-serve.txt, pyproject.toml (ruff/pytest)
.github/workflows/ci.yml, retrain.yml
src/api/          main.py (FastAPI), metrics.py (Prometheus), ui.py (Gradio)
src/serving/      model_service.py (loads DVC models, normalises domains, scores, explains)
src/monitoring/   features.py, drift.py (Evidently + retrain trigger), build_reference.py (DVC stage)
monitoring/       prometheus.yml, alert_rules.yml, grafana/ (provisioned dashboard), reference_features.csv
deploy/aws/       setup_ec2.sh (ECR, EC2, IAM/OIDC), deploy.sh (runs on the instance via SSM)
scripts/          deploy_hf_space.py, simulate_traffic.py, make_submission_zip.sh
docs/             architecture.svg / .png
tests/            test_api.py, test_monitoring.py, test_metrics.py, test_evaluate.py, ... - 51 tests
```

