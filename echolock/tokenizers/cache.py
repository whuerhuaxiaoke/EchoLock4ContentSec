from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from .acoustic_fallback import AcousticTokenBatch, waveform_hash


class TokenCache:
    """Persist acoustic tokens only; raw waveforms and transcripts are never saved."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def key_for_path(self, path: str | Path, frontend_name: str, extra: str = "") -> str:
        p = Path(path)
        stat = p.stat()
        h = hashlib.sha256()
        h.update(str(p.resolve()).encode("utf-8"))
        h.update(str(stat.st_mtime_ns).encode("utf-8"))
        h.update(str(stat.st_size).encode("utf-8"))
        h.update(frontend_name.encode("utf-8"))
        h.update(extra.encode("utf-8"))
        return h.hexdigest()[:24]

    def path_for_key(self, key: str) -> Path:
        return self.root / f"{key}.pt"

    def load(self, key: str) -> Optional[AcousticTokenBatch]:
        path = self.path_for_key(key)
        if not path.exists():
            return None
        data = torch.load(path, map_location="cpu")
        if "waveform" in data or "audio" in data or "transcript" in data:
            raise ValueError(f"Token cache {path} contains forbidden raw-audio/transcript fields")
        return AcousticTokenBatch(
            tokens=data["tokens"].long(),
            mask=data["mask"].bool(),
            sample_rate=int(data["metadata"].get("sample_rate", 16000)),
            frontend_name=str(data["metadata"].get("frontend_name", "unknown")),
            privacy_flags=dict(data["metadata"].get("privacy_flags", {})),
        )

    def save(self, key: str, batch: AcousticTokenBatch, audio_hash: str | None = None, source_path: str | None = None) -> Path:
        path = self.path_for_key(key)
        metadata: Dict[str, Any] = {
            "frontend_name": batch.frontend_name,
            "sample_rate": batch.sample_rate,
            "token_shape": tuple(batch.tokens.shape),
            "mask_shape": tuple(batch.mask.shape),
            "privacy_flags": dict(batch.privacy_flags),
            "audio_hash": audio_hash,
            "source_basename": Path(source_path).name if source_path else None,
            "contains_raw_waveform": False,
            "contains_transcript": False,
        }
        torch.save({"tokens": batch.tokens.cpu(), "mask": batch.mask.cpu(), "metadata": metadata}, path)
        return path

    def get_or_encode(self, path: str | Path, load_audio_fn, frontend, sample_rate: int, max_frames: int | None = None):
        frontend_name = getattr(frontend, "frontend_name", frontend.__class__.__name__)
        key = self.key_for_path(path, frontend_name, extra=str(max_frames))
        cached = self.load(key)
        if cached is not None:
            return cached, True
        wav, sr = load_audio_fn(path, sample_rate)
        batch = frontend.encode(wav, sr, max_frames=max_frames)
        self.save(key, batch, audio_hash=waveform_hash(wav, sr), source_path=str(path))
        return batch, False
