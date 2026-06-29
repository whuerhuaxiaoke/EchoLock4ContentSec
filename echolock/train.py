from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from echolock.config import load_config, resolve_device, save_resolved_config
from echolock.data.dataset import EchoLockDataset, collate_batch
from echolock.data.manifest import read_manifest
from echolock.data.sampling import DomainLabelBalancedBatchSampler
from echolock.metrics import compute_metrics
from echolock.models.echolock import EchoLockDetector
from echolock.models.losses import EchoLockLoss
from echolock.privacy import write_privacy_report
from echolock.tokenizers.speech_tokenizer_frontend import build_frontend


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(cfg, manifest, frontend, train: bool):
    augment = train and cfg["data"].get("augment", False)
    noise_aug = cfg["data"].get("noise_augment") if augment else None
    augment_gate = cfg["data"].get("augment_gate", 0.5)
    ds = EchoLockDataset(
        manifest,
        frontend=frontend,
        sample_rate=cfg["sample_rate"],
        max_seconds=cfg["data"]["max_seconds"],
        cache_dir=cfg["frontend"].get("cache_dir"),
        use_cache=cfg["frontend"].get("use_cache", True),
        augment=augment,
        noise_augment=noise_aug,
        augment_gate=augment_gate,
    )
    sampler_type = cfg["data"].get("sampler", "shuffle") if train else "none"
    if sampler_type == "domain_label_balanced" and train:
        mdf = read_manifest(manifest)
        replacement = cfg["data"].get("sampler_replacement", False)
        steps = cfg["data"].get("steps_per_epoch")
        batch_sampler = DomainLabelBalancedBatchSampler(
            domains=mdf["domain"].tolist(),
            labels=mdf["label"].tolist(),
            batch_size=cfg["data"]["batch_size"],
            seed=int(cfg.get("seed", 42)),
            replacement=replacement,
            steps_per_epoch=int(steps) if steps else None,
        )
        return DataLoader(ds, batch_sampler=batch_sampler, num_workers=cfg["data"].get("num_workers", 0), collate_fn=collate_batch)
    return DataLoader(ds, batch_size=cfg["data"]["batch_size"], shuffle=train, num_workers=cfg["data"].get("num_workers", 0), collate_fn=collate_batch)


@torch.no_grad()
def evaluate_model(model, loader, device, threshold: float = 0.5):
    model.eval()
    labels, scores = [], []
    for batch in loader:
        tokens = batch["tokens"].to(device)
        mask = batch["mask"].to(device)
        out = model(tokens, mask)
        labels.extend(batch["label"].cpu().numpy().astype(int).tolist())
        scores.extend(out["prob_spoof"].detach().cpu().numpy().tolist())
    return compute_metrics(labels, scores, threshold=threshold)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Train EchoLock detector.")
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    device = resolve_device(cfg["train"].get("device", "auto"))
    frontend = build_frontend(cfg)
    train_loader = make_loader(cfg, cfg["data"]["train_manifest"], frontend, train=True)
    dev_loader = make_loader(cfg, cfg["data"].get("dev_manifest"), frontend, train=False)
    model = EchoLockDetector(**cfg["model"]).to(device)
    criterion = EchoLockLoss(
        lambda_bce=cfg["train"].get("lambda_bce", 1.0),
        lambda_supcon=cfg["train"].get("lambda_supcon", 0.0),
        lambda_ebm=cfg["train"].get("lambda_ebm", 0.0),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"].get("weight_decay", 0.0))
    out_dir = Path(cfg["train"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    history = []
    for epoch in range(1, int(cfg["train"]["epochs"]) + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"epoch {epoch}")
        for step, batch in enumerate(pbar, start=1):
            tokens = batch["tokens"].to(device)
            mask = batch["mask"].to(device)
            labels = batch["label"].to(device)
            outputs = model(tokens, mask)
            loss, parts = criterion(outputs, labels)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if step % int(cfg["train"].get("log_every", 10)) == 0:
                pbar.set_postfix({k: f"{v:.4f}" for k, v in parts.items()})
        dev_metrics = evaluate_model(model, dev_loader, device, threshold=cfg["train"].get("threshold", 0.5))
        history.append({"epoch": epoch, **dev_metrics})
        (out_dir / "train_log.jsonl").open("a", encoding="utf-8").write(json.dumps(history[-1]) + "\n")
    ckpt = {
        "model_state": model.state_dict(),
        "config": cfg,
        "threshold": cfg["train"].get("threshold", 0.5),
        "frontend_name": getattr(frontend, "frontend_name", frontend.__class__.__name__),
        "sequence_backend": model.temporal.backend,
        "history": history,
    }
    torch.save(ckpt, out_dir / "checkpoint.pt")
    save_resolved_config(cfg, out_dir / "resolved_config.yaml")
    write_privacy_report(cfg["frontend"].get("cache_dir", "artifacts/token_cache"), out_dir / "privacy_report.json")
    print(f"saved {out_dir / 'checkpoint.pt'}")


if __name__ == "__main__":
    main()
