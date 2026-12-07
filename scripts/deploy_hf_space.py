"""Deploy the API container to a Hugging Face Docker Space (free CPU: 2 vCPU / 16 GB).

The Space builds this repo's Dockerfile from a staged copy that contains only what the image needs:
Dockerfile, requirements-serve.txt, params.yaml, src/, monitoring/reference_features.csv and the
two serving models (pulled with DVC). Live URL: https://<owner>-<space>.hf.space

  export HF_TOKEN=hf_xxx            # write token from huggingface.co/settings/tokens
  python scripts/deploy_hf_space.py --space ahsan24naeem/dgahunter --wait
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import requests
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
FILES = ["Dockerfile", "requirements-serve.txt", "params.yaml", "monitoring/reference_features.csv",
         "models/baseline/model.joblib", "models/charlm/model.pt"]
SPACE_README = """---
title: DGAHunter
emoji: 🛡️
colorFrom: indigo
colorTo: red
sdk: docker
app_port: 8000
pinned: false
short_description: Detect malware-generated (DGA) domains from raw characters
---

# DGAHunter - DGA domain detection API

* UI: `/ui` - API docs: `/docs` - health: `/health` - Prometheus metrics: `/metrics`
* Source: {repo}

```bash
curl -X POST https://{host}/predict -H 'content-type: application/json' \\
     -d '{{"domains": ["google.com", "xjw9qk2h1vbz3.net"]}}'
```
"""


def space_host(space: str) -> str:
    owner, name = space.split("/")
    return f"{owner}-{name}".lower().replace("_", "-").replace(".", "-") + ".hf.space"


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return "dev"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", required=True, help="<hf-user>/<space-name>")
    ap.add_argument("--git-sha", default=None)
    ap.add_argument("--repo-url", default="https://github.com/ahsan24naeem/dgahunter")
    ap.add_argument("--wait", action="store_true", help="wait until /health answers on the live Space")
    args = ap.parse_args()
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("set HF_TOKEN (a write token) first")
    missing = [f for f in FILES if not (ROOT / f).exists()]
    if missing:
        raise SystemExit(f"missing {missing}: run `dvc pull models/baseline models/charlm` / `dvc repro build_reference`")

    sha = args.git_sha or git_sha()
    host = space_host(args.space)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for f in FILES:
            (stage / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / f, stage / f)
        shutil.copytree(ROOT / "src", stage / "src", ignore=shutil.ignore_patterns("__pycache__"))
        df = (stage / "Dockerfile").read_text().replace("ARG GIT_SHA=dev", f"ARG GIT_SHA={sha}")
        (stage / "Dockerfile").write_text(df)
        (stage / "README.md").write_text(SPACE_README.format(repo=args.repo_url, host=host))

        api = HfApi(token=token)
        api.create_repo(args.space, repo_type="space", space_sdk="docker", exist_ok=True)
        api.upload_folder(folder_path=str(stage), repo_id=args.space, repo_type="space",
                          commit_message=f"Deploy {sha[:7]}", delete_patterns=["src/**"])
    print(f"uploaded to https://huggingface.co/spaces/{args.space} -> live at https://{host}")

    if args.wait:
        deadline = time.time() + 20 * 60
        while time.time() < deadline:
            try:
                r = requests.get(f"https://{host}/health", timeout=10)
                if r.ok and r.json().get("git_sha") == sha:
                    print("live:", r.json())
                    return
            except Exception:  # noqa: BLE001
                pass
            time.sleep(20)
        raise SystemExit("Space did not report the new version within 20 minutes; check its build logs")


if __name__ == "__main__":
    main()
