"""Lightweight experiment utilities for EchoLock."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch


def load_metrics(metrics_path: str | Path) -> dict:
    with open(metrics_path) as f:
        return json.load(f)


def metrics_row(metrics: dict, label: str = '') -> dict:
    return {
        'label': label,
        'accuracy': metrics.get('accuracy'),
        'f1': metrics.get('f1'),
        'eer': metrics.get('eer'),
        'auc': metrics.get('auc'),
        'worst_group_eer': metrics.get('worst_group_eer'),
        'num_samples': metrics.get('num_samples'),
    }


def inspect_checkpoint(checkpoint_path: str | Path) -> dict:
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    return {
        'sequence_backend': ckpt.get('sequence_backend'),
        'frontend_name': ckpt.get('frontend_name'),
        'threshold': ckpt.get('threshold'),
        'config': ckpt.get('config'),
        'history': ckpt.get('history'),
    }


def sample_for_inference(manifest_path: str | Path, n_per_class: int = 5, seed: int = 42) -> pd.DataFrame:
    df = pd.read_csv(manifest_path)
    parts = []
    for label in ['bonafide', 'spoof']:
        sub = df[df['label'] == label]
        parts.append(sub.sample(n=min(n_per_class, len(sub)), random_state=seed))
    return pd.concat(parts).reset_index(drop=True)


def run_batch_infer(checkpoint: str, manifest: str, out_path: str, n_per_class: int = 5, seed: int = 42):
    from echolock.infer import infer_audio
    samples = sample_for_inference(manifest, n_per_class, seed)
    results = []
    for _, row in samples.iterrows():
        try:
            r = infer_audio(checkpoint, row['path'])
            r['utt_id'] = row['utt_id']
            r['true_label'] = row['label']
            r['correct'] = r['label'] == row['label']
            results.append(r)
        except Exception as e:
            results.append({'utt_id': row['utt_id'], 'true_label': row['label'], 'error': str(e)})
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as f:
        for r in results:
            f.write(json.dumps(r) + '\n')
    correct = sum(1 for r in results if r.get('correct'))
    return {'total': len(results), 'correct': correct, 'accuracy': correct / len(results) if results else 0}


def summarize_experiments(experiments: list[dict]) -> str:
    """Generate markdown table from list of {name, metrics_path} dicts."""
    rows = []
    for exp in experiments:
        m = load_metrics(exp['metrics_path'])
        rows.append(metrics_row(m, exp.get('name', '')))
    df = pd.DataFrame(rows)
    return df.to_markdown(index=False)


def compare_groups(group_csv_1: str, group_csv_2: str, label1: str, label2: str) -> pd.DataFrame:
    df1 = pd.read_csv(group_csv_1)
    df2 = pd.read_csv(group_csv_2)
    df1['source'] = label1
    df2['source'] = label2
    return pd.concat([df1, df2], ignore_index=True)
