from __future__ import annotations

import hashlib
import warnings
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch


@dataclass
class AcousticTokenBatch:
    tokens: torch.Tensor
    mask: torch.Tensor
    sample_rate: int
    frontend_name: str
    privacy_flags: Dict[str, object]


def waveform_hash(wav: torch.Tensor, sample_rate: int) -> str:
    data = wav.detach().cpu().float().numpy().tobytes()
    h = hashlib.sha256()
    h.update(str(sample_rate).encode("utf-8"))
    h.update(data)
    return h.hexdigest()


class FallbackAcousticTokenizer:
    """Deterministic acoustic-token proxy based on STFT features.

    This frontend is useful for engineering smoke tests. It is not equivalent to
    SafeEar/SpeechTokenizer privacy guarantees and should not be reported as such.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        num_codebooks: int = 4,
        num_bins: int = 128,
        frame_ms: float = 25.0,
        hop_ms: float = 10.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.num_codebooks = num_codebooks
        self.num_bins = num_bins
        self.n_fft = int(round(sample_rate * frame_ms / 1000.0))
        self.hop_length = int(round(sample_rate * hop_ms / 1000.0))
        self.n_fft = max(128, 2 ** int(np.ceil(np.log2(max(64, self.n_fft)))))
        self.win_length = min(self.n_fft, int(round(sample_rate * frame_ms / 1000.0)))
        self.window = torch.hann_window(self.win_length)
        warnings.warn(
            "Fallback acoustic tokenizer is an engineering smoke demo only; it is not equivalent to SafeEar privacy guarantees.",
            RuntimeWarning,
            stacklevel=2,
        )

    @property
    def frontend_name(self) -> str:
        return "privacy_proxy_tokenizer"

    def _resample_if_needed(self, wav: torch.Tensor, sr: int) -> torch.Tensor:
        if sr == self.sample_rate:
            return wav
        try:
            import torchaudio.functional as AF

            return AF.resample(wav, sr, self.sample_rate)
        except Exception:
            ratio = self.sample_rate / float(sr)
            new_len = max(1, int(round(wav.numel() * ratio)))
            return torch.nn.functional.interpolate(
                wav.view(1, 1, -1), size=new_len, mode="linear", align_corners=False
            ).view(-1)

    def encode(self, waveform: torch.Tensor, sample_rate: int, max_frames: Optional[int] = None) -> AcousticTokenBatch:
        wav = waveform.detach().float().cpu()
        if wav.ndim == 2:
            wav = wav.mean(dim=0)
        wav = wav.view(-1)
        wav = self._resample_if_needed(wav, sample_rate)
        if wav.numel() < self.win_length:
            wav = torch.nn.functional.pad(wav, (0, self.win_length - wav.numel()))
        window = self.window.to(wav.device)
        spec = torch.stft(
            wav,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            return_complex=True,
            center=True,
        )
        mag = spec.abs().clamp_min(1e-6)
        log_mag = torch.log(mag)
        freq_bins, frames = log_mag.shape
        splits = torch.linspace(0, freq_bins, self.num_codebooks + 1).long()
        qs = []
        for q in range(self.num_codebooks):
            lo, hi = int(splits[q].item()), int(splits[q + 1].item())
            band = log_mag[lo:max(hi, lo + 1), :]
            if band.numel() == 0:
                feat = torch.zeros(frames)
            elif q == 0:
                feat = band.mean(dim=0)
            elif q == 1:
                feat = band.std(dim=0)
            elif q == 2:
                feat = torch.diff(band.mean(dim=0), prepend=band.mean(dim=0)[:1])
            else:
                weights = torch.linspace(0.0, 1.0, band.shape[0]).view(-1, 1)
                feat = (band * weights).mean(dim=0)
            feat = torch.nan_to_num(feat)
            lo_v = torch.quantile(feat, 0.02)
            hi_v = torch.quantile(feat, 0.98)
            denom = (hi_v - lo_v).clamp_min(1e-6)
            token = torch.floor(((feat - lo_v) / denom).clamp(0, 0.9999) * self.num_bins).long()
            qs.append(token.clamp(0, self.num_bins - 1))
        tokens = torch.stack(qs, dim=0)
        if max_frames is not None:
            tokens = tokens[:, :max_frames]
        mask = torch.ones(tokens.shape[-1], dtype=torch.bool)
        return AcousticTokenBatch(
            tokens=tokens.unsqueeze(0),
            mask=mask.unsqueeze(0),
            sample_rate=self.sample_rate,
            frontend_name=self.frontend_name,
            privacy_flags={
                "semantic_token_discarded": True,
                "raw_audio_persisted": False,
                "transcript_used": False,
                "fallback_warning": "Engineering smoke demo only; not equivalent to SafeEar privacy guarantees.",
            },
        )
