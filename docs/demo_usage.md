# Demo Usage

Generate data and train only when training is permitted:

```bash
python scripts/make_smoke_dataset.py --out data/smoke --n 128
python -m echolock.train --config configs/smoke.yaml
```

Launch the app:

```bash
python -m echolock.demo
# or
python app.py
```

The demo accepts an uploaded audio file, displays a label and spoof score, reports frontend/privacy flags, and writes `artifacts/demo_report.json` for download. If the checkpoint is missing, it tells the user to run smoke training instead of using random weights.
