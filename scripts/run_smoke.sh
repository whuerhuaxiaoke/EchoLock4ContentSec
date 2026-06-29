#!/usr/bin/env bash
set -euo pipefail
python scripts/make_smoke_dataset.py --out data/smoke --n 128
python -m echolock.train --config configs/smoke.yaml
python -m echolock.eval --config configs/smoke.yaml --checkpoint artifacts/smoke/checkpoint.pt --manifest data/smoke/eval.csv --out artifacts/smoke
python -m echolock.infer --checkpoint artifacts/smoke/checkpoint.pt --audio data/smoke/wav/sample_0001.wav --json
