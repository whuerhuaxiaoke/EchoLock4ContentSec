from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from echolock.data.dataset import load_audio
from echolock.models.echolock import EchoLockDetector
from echolock.tokenizers.speech_tokenizer_frontend import build_frontend


@torch.no_grad()
def infer_audio(checkpoint: str | Path, audio: str | Path) -> dict:
    ckpt = torch.load(checkpoint, map_location="cpu")
    cfg = ckpt["config"]
    device = torch.device("cuda" if torch.cuda.is_available() and cfg["train"].get("device") != "cpu" else "cpu")
    frontend = build_frontend(cfg)
    wav, sr = load_audio(audio, cfg.get("sample_rate", 16000))
    max_frames = int(cfg["data"].get("max_seconds", 4.0) / 0.010) + 4
    batch = frontend.encode(wav, sr, max_frames=max_frames)
    model = EchoLockDetector(**cfg["model"])
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.to(device).eval()
    out = model(batch.tokens.to(device), batch.mask.to(device))
    prob = float(out["prob_spoof"].detach().cpu()[0])
    threshold = float(ckpt.get("threshold", 0.5))
    return {
        "audio": str(audio),
        "label": "spoof" if prob >= threshold else "bonafide",
        "prob_spoof": prob,
        "prob_bonafide": 1.0 - prob,
        "threshold": threshold,
        "frontend": batch.frontend_name,
        "privacy_flags": batch.privacy_flags,
        "backend": {
            "sequence_backend": out["debug"].get("sequence_backend"),
            "dual_branch": True,
        },
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Run EchoLock inference on one audio file.")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    result = infer_audio(args.checkpoint, args.audio)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"{result['label']} spoof={result['prob_spoof']:.4f} frontend={result['frontend']} backend={result['backend']}")


if __name__ == "__main__":
    main()
