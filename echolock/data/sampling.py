"""Balanced subset generation and domain-aware sampling for manifests."""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

import pandas as pd

from .manifest import normalize_manifest, MANIFEST_FIELDS


def make_balanced_subset(
    manifest_path: str | Path,
    per_label: int,
    seed: int = 42,
    group_by: Optional[str] = None,
) -> pd.DataFrame:
    """Sample a balanced subset from a manifest."""
    df = normalize_manifest(pd.read_csv(manifest_path))
    parts = []
    for label in ["bonafide", "spoof"]:
        sub = df[df["label"] == label]
        if group_by and group_by in sub.columns:
            groups = sub.groupby(group_by, dropna=False)
            group_parts = []
            for gname, gdf in groups:
                n_group = max(1, int(round(per_label * len(gdf) / max(1, len(sub)))))
                n_group = min(n_group, len(gdf))
                group_parts.append(gdf.sample(n=n_group, random_state=seed))
            sampled = pd.concat(group_parts)
            if len(sampled) > per_label:
                sampled = sampled.sample(n=per_label, random_state=seed)
            elif len(sampled) < per_label:
                remaining = sub.drop(sampled.index)
                if len(remaining) > 0:
                    fill = remaining.sample(n=min(per_label - len(sampled), len(remaining)), random_state=seed)
                    sampled = pd.concat([sampled, fill])
        else:
            if len(sub) < per_label:
                sampled = sub
            else:
                sampled = sub.sample(n=per_label, random_state=seed)
        parts.append(sampled)
    result = pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    return result


def generate_split_subsets(
    manifest_dir: str | Path,
    out_dir: str | Path,
    train_per_class: int = 4000,
    dev_per_class: int = 800,
    eval_per_class: int = 800,
    seed: int = 20260609,
    group_by: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate balanced train/dev/eval subsets from a manifest directory."""
    manifest_dir = Path(manifest_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    split_counts = {"train": train_per_class, "dev": dev_per_class, "eval": eval_per_class}
    report = {"seed": seed, "group_by": group_by, "splits": {}}

    for split, per_class in split_counts.items():
        src = manifest_dir / f"{split}.csv"
        if not src.exists():
            report["splits"][split] = {"status": "missing", "path": str(src)}
            continue
        balanced = make_balanced_subset(src, per_label=per_class, seed=seed, group_by=group_by)
        out_path = out_dir / f"{split}.csv"
        balanced.to_csv(out_path, index=False)
        label_counts = balanced["label"].value_counts().to_dict()
        report["splits"][split] = {
            "status": "ok",
            "total": len(balanced),
            "labels": label_counts,
            "output": str(out_path),
        }
        if group_by and group_by in balanced.columns:
            report["splits"][split]["groups"] = balanced[group_by].value_counts().to_dict()

    report_path = out_dir / "sampling_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    report["report_path"] = str(report_path)
    return report


class DomainLabelBalancedBatchSampler:
    """Batch sampler that balances domain and label within each batch.

    Two modes:

    replacement=False (default, "grouped balanced until exhaustion"):
        Groups samples by (domain, label) and draws evenly from each group
        per batch. Once the smallest group is exhausted, remaining batches
        may not cover all groups. This is NOT per-batch balanced for the
        entire epoch — it is best-effort until one group runs out.

    replacement=True ("cycling balanced"):
        Each batch draws evenly from all (domain, label) groups with
        replacement (cycles through shuffled groups). Continues for
        ``steps_per_epoch`` batches. Every batch covers all groups.
        **Requires** ``batch_size >= n_groups`` so that every group can
        be represented in each batch.
    """

    def __init__(
        self,
        domains: Sequence[str],
        labels: Sequence[str | int],
        batch_size: int,
        seed: int = 42,
        drop_last: bool = False,
        replacement: bool = False,
        steps_per_epoch: Optional[int] = None,
    ):
        assert len(domains) == len(labels)
        self.batch_size = batch_size
        self.seed = seed
        self.drop_last = drop_last
        self.n_samples = len(domains)
        self.replacement = replacement
        self.steps_per_epoch = steps_per_epoch

        self.groups: dict[tuple, list[int]] = defaultdict(list)
        for idx, (d, l) in enumerate(zip(domains, labels)):
            key = (str(d), str(l))
            self.groups[key].append(idx)

        self.group_keys = sorted(self.groups.keys())
        self.n_groups = len(self.group_keys)

        if replacement and steps_per_epoch is None:
            raise ValueError("steps_per_epoch is required when replacement=True")

        if replacement and batch_size < self.n_groups:
            raise ValueError(
                f"replacement=True requires batch_size ({batch_size}) >= "
                f"n_groups ({self.n_groups}). Each batch must be able to "
                f"hold at least one sample per (domain, label) group."
            )

    def __len__(self) -> int:
        if self.replacement:
            return self.steps_per_epoch
        if self.drop_last:
            return self.n_samples // self.batch_size
        return (self.n_samples + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[List[int]]:
        if self.replacement:
            yield from self._iter_replacement()
        else:
            yield from self._iter_exhaustion()

    def _iter_exhaustion(self) -> Iterator[List[int]]:
        """Default mode: grouped balanced until exhaustion."""
        rng = random.Random(self.seed)

        shuffled = {k: list(v) for k, v in self.groups.items()}
        for k in shuffled:
            rng.shuffle(shuffled[k])

        pointers = {k: 0 for k in self.group_keys}
        base_per_group = self.batch_size // self.n_groups
        extra = self.batch_size - base_per_group * self.n_groups

        batches = []
        while True:
            batch = []
            available_groups = [k for k in self.group_keys if pointers[k] < len(shuffled[k])]
            if not available_groups:
                break

            draw_groups = list(available_groups)
            if len(draw_groups) > self.n_groups:
                rng.shuffle(draw_groups)
                draw_groups = draw_groups[:self.n_groups]

            n_extra_used = 0
            for k in draw_groups:
                n = base_per_group
                if n_extra_used < extra:
                    n += 1
                    n_extra_used += 1
                end = min(pointers[k] + n, len(shuffled[k]))
                batch.extend(shuffled[k][pointers[k]:end])
                pointers[k] = end

            while len(batch) < self.batch_size:
                filled = False
                for k in draw_groups:
                    if pointers[k] < len(shuffled[k]):
                        batch.append(shuffled[k][pointers[k]])
                        pointers[k] += 1
                        filled = True
                        if len(batch) >= self.batch_size:
                            break
                if not filled:
                    break

            if len(batch) > 0:
                if self.drop_last and len(batch) < self.batch_size:
                    break
                batches.append(batch)

            if all(pointers[k] >= len(shuffled[k]) for k in self.group_keys):
                break

        rng.shuffle(batches)
        for batch in batches:
            yield batch

    def _iter_replacement(self) -> Iterator[List[int]]:
        """Replacement mode: cycle through groups for steps_per_epoch batches."""
        rng = random.Random(self.seed)

        # Each group gets a pool; when exhausted, reshuffle a new copy
        pools: dict[tuple, list[int]] = {}
        for k in self.group_keys:
            pool = list(self.groups[k])
            rng.shuffle(pool)
            pools[k] = pool

        cursors: dict[tuple, int] = {k: 0 for k in self.group_keys}

        base_per_group = self.batch_size // self.n_groups
        extra = self.batch_size - base_per_group * self.n_groups

        for _ in range(self.steps_per_epoch):
            batch = []
            # Deterministic extra-slot allocation by sorted group key
            ordered = sorted(self.group_keys)
            for i, k in enumerate(ordered):
                n = base_per_group + (1 if i < extra else 0)
                for _ in range(n):
                    if cursors[k] >= len(pools[k]):
                        # Exhausted: reshuffle new pool
                        new_pool = list(self.groups[k])
                        rng.shuffle(new_pool)
                        pools[k] = new_pool
                        cursors[k] = 0
                    batch.append(pools[k][cursors[k]])
                    cursors[k] += 1
            yield batch
