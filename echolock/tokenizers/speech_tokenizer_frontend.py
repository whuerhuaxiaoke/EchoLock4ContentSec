from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Optional

import torch

from .acoustic_fallback import AcousticTokenBatch, FallbackAcousticTokenizer


class _NoopSummaryWriter:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def __getattr__(self, name: str):
        def _noop(*args, **kwargs):
            return None

        return _noop

    def close(self) -> None:
        return None


class SpeechTokenizerFrontend:
    """SpeechTokenizer wrapper that returns acoustic RVQ layers only."""

    def __init__(
        self,
        sample_rate: int = 16000,
        num_codebooks: int = 7,
        num_bins: int = 1024,
        checkpoint_path: Optional[str] = None,
        config_path: Optional[str] = None,
        checkpoint: Optional[str] = None,
        config: Optional[str] = None,
        strict: bool = False,
        allow_fallback: Optional[bool] = None,
        discard_semantic: bool = True,
        max_frames: Optional[int] = None,
        **fallback_kwargs,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.num_codebooks = int(num_codebooks)
        self.num_bins = int(num_bins)
        self.checkpoint_path = checkpoint_path or checkpoint
        self.config_path = config_path or config
        self.strict = bool(strict)
        self.discard_semantic = bool(discard_semantic)
        self.max_frames = int(max_frames) if max_frames is not None else None
        self._model = None
        self._load_error: Optional[str] = None
        if allow_fallback is None:
            allow_fallback = not self.strict
        self._fallback = (
            FallbackAcousticTokenizer(
                sample_rate=self.sample_rate,
                num_codebooks=self.num_codebooks,
                num_bins=self.num_bins,
                **fallback_kwargs,
            )
            if allow_fallback
            else None
        )

    @property
    def frontend_name(self) -> str:
        return "speechtokenizer" if self.strict or self.checkpoint_path or self.config_path else "privacy_proxy_tokenizer"

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    @property
    def available(self) -> bool:
        return self._model is not None

    def _install_tensorboard_stub(self) -> None:
        if "torch.utils.tensorboard" in sys.modules:
            return
        module = types.ModuleType("torch.utils.tensorboard")
        module.SummaryWriter = _NoopSummaryWriter
        sys.modules["torch.utils.tensorboard"] = module

    def _load_model(self):
        if self._model is not None:
            return self._model
        if not self.config_path or not self.checkpoint_path:
            self._load_error = "SpeechTokenizer config_path/checkpoint_path were not provided"
            raise RuntimeError(self._load_error)
        config = Path(self.config_path)
        checkpoint = Path(self.checkpoint_path)
        if not config.exists() or not checkpoint.exists():
            self._load_error = f"SpeechTokenizer weights missing: config={config} checkpoint={checkpoint}"
            raise FileNotFoundError(self._load_error)
        try:
            self._install_tensorboard_stub()
            from speechtokenizer import SpeechTokenizer  # type: ignore

            model = SpeechTokenizer.load_from_checkpoint(str(config), str(checkpoint))
            model.eval().cpu()
            self._model = model
            self._load_error = None
            return model
        except Exception as exc:  # pragma: no cover - exercised by strict integration tests when deps break
            self._load_error = f"SpeechTokenizer load failed: {exc}"
            raise RuntimeError(self._load_error) from exc

    def _resample_if_needed(self, wav: torch.Tensor, sr: int) -> torch.Tensor:
        if int(sr) == self.sample_rate:
            return wav
        try:
            import torchaudio.functional as AF

            return AF.resample(wav, int(sr), self.sample_rate)
        except Exception:
            ratio = self.sample_rate / float(sr)
            new_len = max(1, int(round(wav.numel() * ratio)))
            return torch.nn.functional.interpolate(
                wav.view(1, 1, -1), size=new_len, mode="linear", align_corners=False
            ).view(-1)

    def _fallback_encode(self, waveform: torch.Tensor, sample_rate: int, max_frames: Optional[int]) -> AcousticTokenBatch:
        if self._fallback is None:
            raise RuntimeError(self._load_error or "SpeechTokenizer unavailable")
        batch = self._fallback.encode(waveform, sample_rate, max_frames=max_frames)
        batch.privacy_flags["speechtokenizer_unavailable"] = self._load_error or True
        return batch

    def _normalise_codes(self, codes: torch.Tensor) -> torch.Tensor:
        codes = torch.as_tensor(codes).long().detach().cpu()
        while codes.ndim > 3 and codes.shape[0] == 1:
            codes = codes.squeeze(0)
        if codes.ndim != 3:
            raise ValueError(f"Expected SpeechTokenizer codes [Q,B,T] or [B,Q,T], got {tuple(codes.shape)}")
        if codes.shape[1] == 1:
            codes = codes.permute(1, 0, 2).contiguous()
        elif codes.shape[0] == 1:
            codes = codes.contiguous()
        else:
            raise ValueError(f"Cannot infer SpeechTokenizer code layout from {tuple(codes.shape)}")
        return codes

    @torch.no_grad()
    def encode(self, waveform: torch.Tensor, sample_rate: int, max_frames: Optional[int] = None) -> AcousticTokenBatch:
        effective_max_frames = self.max_frames if max_frames is None else max_frames
        if self.max_frames is not None and max_frames is not None:
            effective_max_frames = min(self.max_frames, max_frames)
        try:
            model = self._load_model()
        except Exception:
            if self.strict:
                raise
            return self._fallback_encode(waveform, sample_rate, effective_max_frames)

        wav = waveform.detach().float().cpu()
        if wav.ndim == 2:
            wav = wav.mean(dim=0)
        wav = self._resample_if_needed(wav.view(-1), sample_rate).view(1, 1, -1)
        requested_layers = self.num_codebooks + (1 if self.discard_semantic else 0)
        total_layers = int(getattr(model, "n_q", requested_layers))
        if requested_layers > total_layers:
            raise ValueError(f"Requested {requested_layers} RVQ layers but SpeechTokenizer exposes {total_layers}")
        codes = model.encode(wav, n_q=requested_layers)
        if isinstance(codes, (tuple, list)):
            codes = codes[0]
        codes_bqt = self._normalise_codes(codes)
        if self.discard_semantic:
            acoustic = codes_bqt[:, 1 : 1 + self.num_codebooks, :]
        else:
            acoustic = codes_bqt[:, : self.num_codebooks, :]
        if acoustic.shape[1] != self.num_codebooks:
            raise ValueError(f"Expected {self.num_codebooks} acoustic RVQ layers, got {acoustic.shape[1]}")
        if acoustic.numel() and (int(acoustic.min()) < 0 or int(acoustic.max()) >= self.num_bins):
            raise ValueError(f"SpeechTokenizer code out of configured vocab range [0, {self.num_bins})")
        if effective_max_frames is not None:
            acoustic = acoustic[:, :, : int(effective_max_frames)]
        mask = torch.ones(acoustic.shape[-1], dtype=torch.bool)
        return AcousticTokenBatch(
            tokens=acoustic.long().contiguous(),
            mask=mask.unsqueeze(0),
            sample_rate=self.sample_rate,
            frontend_name="speechtokenizer",
            privacy_flags={
                "semantic_token_discarded": bool(self.discard_semantic),
                "raw_audio_persisted": False,
                "transcript_used": False,
                "frontend": "speechtokenizer",
                "acoustic_rvq_layers": int(self.num_codebooks),
                "warning": None,
                "speech_tokenizer_checkpoint": str(Path(self.checkpoint_path).name) if self.checkpoint_path else None,
            },
        )


def build_frontend(config: dict) -> SpeechTokenizerFrontend | FallbackAcousticTokenizer:
    fe = config.get("frontend", config)
    name = fe.get("name", "auto")
    kwargs = {
        "sample_rate": int(config.get("sample_rate", fe.get("sample_rate", 16000))),
        "num_codebooks": int(fe.get("num_codebooks", 4)),
        "num_bins": int(fe.get("num_bins", 128)),
        "frame_ms": float(fe.get("frame_ms", 25.0)),
        "hop_ms": float(fe.get("hop_ms", 10.0)),
    }
    if name in {"fallback", "privacy_proxy_tokenizer"}:
        return FallbackAcousticTokenizer(**kwargs)
    strict = bool(fe.get("strict", name == "speechtokenizer"))
    return SpeechTokenizerFrontend(
        checkpoint_path=fe.get("checkpoint_path", fe.get("checkpoint")),
        config_path=fe.get("config_path", fe.get("config")),
        strict=strict,
        allow_fallback=not strict,
        discard_semantic=bool(fe.get("discard_semantic", True)),
        max_frames=fe.get("max_frames"),
        **kwargs,
    )
