from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from echolock.data.augment import augment_waveform
from echolock.data.manifest import LABEL_TO_INT, read_manifest
from echolock.tokenizers.cache import TokenCache


def load_audio(path: str | Path, target_sr: int = 16000):
    path = str(path)
    try:
        import soundfile as sf

        wav_np, sr = sf.read(path, always_2d=False)
        wav = torch.from_numpy(np.asarray(wav_np)).float()
        if wav.ndim == 2:
            wav = wav.mean(dim=1)
    except Exception:
        try:
            import torchaudio

            wav, sr = torchaudio.load(path)
            wav = wav.mean(dim=0)
        except Exception:
            try:
                import librosa

                wav_np, sr = librosa.load(path, sr=None, mono=True)
                wav = torch.from_numpy(wav_np).float()
            except Exception:
                try:
                    from scipy.io import wavfile

                    sr, wav_np = wavfile.read(path)
                    wav_np = np.asarray(wav_np)
                    if wav_np.ndim == 2:
                        wav_np = wav_np.mean(axis=1)
                    if np.issubdtype(wav_np.dtype, np.integer):
                        wav_np = wav_np.astype(np.float32) / max(1.0, float(np.iinfo(wav_np.dtype).max))
                    wav = torch.from_numpy(wav_np.astype(np.float32)).float()
                except Exception as exc:
                    raise RuntimeError(
                        "Could not read audio. Install soundfile, torchaudio with usable backend, librosa, or provide WAV readable by scipy."
                    ) from exc
    if sr != target_sr:
        try:
            import torchaudio.functional as AF

            wav = AF.resample(wav, sr, target_sr)
        except Exception:
            ratio = target_sr / float(sr)
            new_len = max(1, int(round(wav.numel() * ratio)))
            wav = torch.nn.functional.interpolate(
                wav.view(1, 1, -1), size=new_len, mode="linear", align_corners=False
            ).view(-1)
        sr = target_sr
    return wav.clamp(-1.0, 1.0), sr


class EchoLockDataset(Dataset):
    def __init__(
        self,
        manifest: str | Path | pd.DataFrame,
        frontend,
        sample_rate: int = 16000,
        max_seconds: float = 4.0,
        cache_dir: str | Path | None = None,
        use_cache: bool = True,
        augment: bool = False,
        noise_augment: Optional[Dict] = None,
        augment_gate: float = 0.5,
    ) -> None:
        self.df = read_manifest(manifest) if not isinstance(manifest, pd.DataFrame) else manifest.copy()
        self.frontend = frontend
        self.sample_rate = sample_rate
        self.max_samples = int(max_seconds * sample_rate) if max_seconds else None
        self.max_frames = int(max_seconds / 0.010) + 4 if max_seconds else None
        self.cache = TokenCache(cache_dir) if cache_dir and use_cache else None
        self.augment = augment
        self.noise_augment = noise_augment
        self.augment_gate = augment_gate

    def __len__(self) -> int:
        return len(self.df)

    def _encode_path(self, path: str):
        if self.cache is not None and not self.augment:
            batch, _ = self.cache.get_or_encode(path, load_audio, self.frontend, self.sample_rate, max_frames=self.max_frames)
            return batch
        wav, sr = load_audio(path, self.sample_rate)
        if self.max_samples:
            wav = wav[: self.max_samples]
        if self.augment:
            wav = augment_waveform(wav, p=self.augment_gate, noise_augment=self.noise_augment)
        return self.frontend.encode(wav, sr, max_frames=self.max_frames)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        batch = self._encode_path(row.path)
        tokens = batch.tokens.squeeze(0).long()
        mask = batch.mask.squeeze(0).bool()
        return {
            "utt_id": str(row.utt_id),
            "tokens": tokens,
            "mask": mask,
            "label": torch.tensor(float(LABEL_TO_INT[row.label]), dtype=torch.float32),
            "attack": str(row.attack),
            "domain": str(row.domain),
            "language": str(row.language),
            "codec": str(row.codec),
            "replay": str(row.replay),
            "path": str(row.path),
            "frontend": batch.frontend_name,
            "privacy_flags": batch.privacy_flags,
        }


def collate_batch(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    max_t = max(x["tokens"].shape[-1] for x in items)
    q = items[0]["tokens"].shape[0]
    tokens = torch.zeros(len(items), q, max_t, dtype=torch.long)
    mask = torch.zeros(len(items), max_t, dtype=torch.bool)
    labels = torch.zeros(len(items), dtype=torch.float32)
    out: Dict[str, Any] = {"utt_id": [], "attack": [], "domain": [], "language": [], "codec": [], "replay": [], "path": []}
    for i, item in enumerate(items):
        t = item["tokens"].shape[-1]
        tokens[i, :, :t] = item["tokens"]
        mask[i, :t] = item["mask"][:t]
        labels[i] = item["label"]
        for key in out:
            out[key].append(item[key])
    out.update({"tokens": tokens, "mask": mask, "label": labels})
    return out
