#!/usr/bin/env bash
# Package the precompute code for the free-GPU notebook (Colab / Kaggle), which installs it from your private
# Hugging Face repo. Upload with:
#   uv run bridgeatlas push --input dist/bridgeatlas_code.zip --output hf://datasets/<you>/bridgeatlas-data
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p dist
rm -f dist/bridgeatlas_code.zip
zip -qr dist/bridgeatlas_code.zip bridgeatlas tests scripts notebooks pyproject.toml \
    -x '*/__pycache__/*' '*.pyc' '*.DS_Store' '*.egg-info/*'
ls -lh dist/
echo "Upload: uv run bridgeatlas push --input dist/bridgeatlas_code.zip --output hf://datasets/<you>/bridgeatlas-data"
