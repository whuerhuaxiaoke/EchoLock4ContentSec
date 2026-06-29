"""Batch inference from manifest: outputs one JSONL per sample."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from echolock.data.dataset import EchoLockDataset, collate_batch
from echolock.models.echolock import EchoLockDetector
from echolock.tokenizers.speech_tokenizer_frontend import build_frontend
from torch.utils.data import DataLoader


@torch.no_grad()
def batch_infer(checkpoint: str, manifest: str, out_path: str, max_samples: int = 0):
    ckpt = torch.load(checkpoint, map_location="cpu")
    cfg = ckpt.get("config", {})
    device = torch.device("cuda" if torch.cuda.is_available() and cfg.get("train", {}).get("device") != "cpu" else "cpu")
    frontend = build_frontend(cfg)
    model = EchoLockDetector(**cfg["model"])
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.to(device).eval()

    ds = EchoLockDataset(
        manifest,
        frontend=frontend,
        sample_rate=cfg.get("sample_rate", 16000),
        max_seconds=cfg.get("data", {}).get("max_seconds", 4.0),
        cache_dir=cfg.get("frontend", {}).get("cache_dir"),
        use_cache=cfg.get("frontend", {}).get("use_cache", True),
        augment=False,
    )
    if max_samples > 0:
        indices = list(range(min(max_samples, len(ds))))
        ds = torch.utils.data.Subset(ds, indices)

    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_batch)

    threshold = float(ckpt.get("threshold", 0.5))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Read manifest for metadata
    mdf = pd.read_csv(manifest)
    meta = {}
    for _, row in mdf.iterrows():
        meta[str(row["utt_id"])] = row.to_dict()

    with open(out, "w") as f:
        for batch in loader:
            tokens = batch["tokens"].to(device)
            mask = batch["mask"].to(device)
            outputs = model(tokens, mask)
            probs = outputs["prob_spoof"].detach().cpu().numpy()
            labels = batch["label"].cpu().numpy().astype(int)
            for i, utt in enumerate(batch["utt_id"]):
                prob = float(probs[i])
                pred = int(prob >= threshold)
                m = meta.get(utt, {})
                record = {
                    "utt_id": utt,
                    "audio": batch["path"][i],
                    "true_label": "bonafide" if int(labels[i]) == 0 else "spoof",
                    "predicted": "bonafide" if pred == 0 else "spoof",
                    "prob_spoof": prob,
                    "correct": int(labels[i]) == pred,
                    "backend": cfg.get("model", {}).get("sequence_backend", "unknown"),
                    "frontend": cfg.get("frontend", {}).get("name", "unknown"),
                    "domain": m.get("domain", "unknown"),
                    "attack": m.get("attack", "unknown"),
                    "language": m.get("language", "unknown"),
                }
                f.write(json.dumps(record) + "\n")
    print(f"Wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-samples", type=int, default=0)
    args = ap.parse_args()
    batch_infer(args.checkpoint, args.manifest, args.out, args.max_samples)


if __name__ == "__main__":
    main()
