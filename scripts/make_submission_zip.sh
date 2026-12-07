#!/usr/bin/env bash
# Build the Phase-2 submission zip (code, configs, tests, diagram, report) WITHOUT raw data,
# model weights, .git, virtualenvs or caches.
#   bash scripts/make_submission_zip.sh            -> ../23L-0517_23L-0616_Phase2.zip
set -euo pipefail
NAME="${1:-23L-0517_23L-0616_Phase2}"
cd "$(dirname "$0")/.."
[ -f docs/Phase2_Report.pdf ] || echo "WARNING: docs/Phase2_Report.pdf not found - export the report to PDF first"
OUT="$(cd .. && pwd)/${NAME}.zip"
rm -f "$OUT"
zip -rq "$OUT" . \
  -x '.git/*' '.venv/*' 'venv/*' '*__pycache__*' '.pytest_cache/*' '.ruff_cache/*' \
     'data/raw/*' 'data/processed/*' 'models/*' 'predictions/*' 'mlruns/*' 'mlflow.db' \
     'logs/*' 'reports/drift/*' '.dvc/cache/*' '.dvc/tmp/*' '.dvc/config.local' '.env' '*.zip' '.DS_Store'
echo "created $OUT ($(du -h "$OUT" | cut -f1))"
unzip -l "$OUT" | tail -1
