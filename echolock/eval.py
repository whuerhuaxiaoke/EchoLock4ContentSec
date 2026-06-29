from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from echolock.config import load_config, resolve_device
from echolock.data.dataset import EchoLockDataset, collate_batch
from echolock.metrics import compute_group_metrics, compute_metrics, group_metrics_to_summary
from echolock.models.echolock import EchoLockDetector
from echolock.tokenizers.speech_tokenizer_frontend import build_frontend


@torch.no_grad()
def run_eval(cfg, checkpoint: str, manifest: str, out_dir: str):
    device = resolve_device(cfg["train"].get("device", "auto"))
    ckpt = torch.load(checkpoint, map_location="cpu")
    ckpt_cfg = ckpt.get("config", cfg)
    merged = ckpt_cfg
    frontend = build_frontend(merged)
    model = EchoLockDetector(**merged["model"])
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.to(device).eval()
    ds = EchoLockDataset(
        manifest,
        frontend=frontend,
        sample_rate=merged["sample_rate"],
        max_seconds=merged["data"].get("max_seconds", 4.0),
        cache_dir=merged["frontend"].get("cache_dir"),
        use_cache=merged["frontend"].get("use_cache", True),
        augment=False,
    )
    loader = DataLoader(ds, batch_size=merged["data"].get("batch_size", 8), shuffle=False, num_workers=0, collate_fn=collate_batch)
    rows = []
    for batch in loader:
        outputs = model(batch["tokens"].to(device), batch["mask"].to(device))
        probs = outputs["prob_spoof"].detach().cpu().numpy()
        labels = batch["label"].cpu().numpy().astype(int)
        for i, utt in enumerate(batch["utt_id"]):
            rows.append({
                "utt_id": utt,
                "path": batch["path"][i],
                "label": int(labels[i]),
                "prob_spoof": float(probs[i]),
                "pred": int(probs[i] >= ckpt.get("threshold", 0.5)),
                "attack": batch["attack"][i],
                "domain": batch["domain"][i],
                "language": batch["language"][i],
                "codec": batch["codec"][i],
                "replay": batch["replay"][i],
            })
    pred_df = pd.DataFrame(rows)
    metrics = compute_metrics(pred_df["label"], pred_df["prob_spoof"], threshold=ckpt.get("threshold", 0.5))
    group_df, worst = compute_group_metrics(pred_df, threshold=ckpt.get("threshold", 0.5))
    metrics["worst_group_eer"] = worst
    metrics["groups"] = group_metrics_to_summary(group_df)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(out / "predictions.csv", index=False)
    group_df.to_csv(out / "group_metrics.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Evaluate EchoLock checkpoint.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    metrics = run_eval(load_config(args.config), args.checkpoint, args.manifest, args.out)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
