from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import pandas as pd

MANIFEST_FIELDS = [
    "utt_id",
    "path",
    "label",
    "attack",
    "domain",
    "language",
    "codec",
    "replay",
    "split",
    "transcript",
]

LABEL_TO_INT = {"bonafide": 0, "spoof": 1, "0": 0, "1": 1, 0: 0, 1: 1}
INT_TO_LABEL = {0: "bonafide", 1: "spoof"}


@dataclass(frozen=True)
class ManifestRow:
    utt_id: str
    path: str
    label: str | int
    attack: str = "none"
    domain: str = "unknown"
    language: str = "unknown"
    codec: str = "wav"
    replay: str = "none"
    split: str = "unknown"
    transcript: str = ""

    @property
    def label_int(self) -> int:
        if self.label not in LABEL_TO_INT:
            raise ValueError(f"Unsupported label {self.label!r}; expected bonafide/spoof or 0/1")
        return LABEL_TO_INT[self.label]


def normalize_manifest(df: pd.DataFrame, base_dir: str | Path | None = None) -> pd.DataFrame:
    out = df.copy()
    for field in MANIFEST_FIELDS:
        if field not in out.columns:
            default = ""
            if field == "attack":
                default = "none"
            elif field == "domain":
                default = "unknown"
            elif field == "language":
                default = "unknown"
            elif field == "codec":
                default = "wav"
            elif field == "replay":
                default = "none"
            elif field == "split":
                default = "unknown"
            out[field] = default
    out = out[MANIFEST_FIELDS]
    out["utt_id"] = out["utt_id"].astype(str)
    out["path"] = out["path"].astype(str)
    if base_dir is not None:
        base = Path(base_dir)
        out["path"] = out["path"].map(lambda p: str((base / p).resolve()) if not Path(p).is_absolute() else p)
    out["label"] = out["label"].map(lambda x: INT_TO_LABEL[LABEL_TO_INT[x]] if x in LABEL_TO_INT else str(x).lower())
    for col in ["attack", "domain", "language", "codec", "replay", "split", "transcript"]:
        out[col] = out[col].fillna("").astype(str)
    return out


def read_manifest(path: str | Path, base_dir: str | Path | None = None) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_csv(path)
    return normalize_manifest(df, base_dir=base_dir)


def write_manifest(rows: Sequence[ManifestRow] | pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(rows, pd.DataFrame):
        df = normalize_manifest(rows)
    else:
        df = normalize_manifest(pd.DataFrame([r.__dict__ for r in rows]))
    df.to_csv(path, index=False)


def iter_rows(df: pd.DataFrame) -> Iterable[ManifestRow]:
    for row in normalize_manifest(df).itertuples(index=False):
        yield ManifestRow(**{field: getattr(row, field) for field in MANIFEST_FIELDS})
