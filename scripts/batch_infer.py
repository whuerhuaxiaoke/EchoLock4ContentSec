"""Batch inference for EchoLock."""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from echolock.infer import infer_audio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-samples', type=int, default=10)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.manifest)
    # sample balanced
    parts = []
    for label in ['bonafide', 'spoof']:
        sub = df[df['label'] == label]
        n = min(args.max_samples // 2, len(sub))
        parts.append(sub.sample(n=n, random_state=args.seed))
    samples = pd.concat(parts).reset_index(drop=True)

    results = []
    for _, row in samples.iterrows():
        try:
            r = infer_audio(args.checkpoint, row['path'])
            r['utt_id'] = row['utt_id']
            r['true_label'] = row['label']
            results.append(r)
            print(f"{row['utt_id']}: pred={r['label']} prob={r['prob_spoof']:.4f} true={row['label']}")
        except Exception as e:
            print(f"ERROR {row['utt_id']}: {e}", file=sys.stderr)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        for r in results:
            f.write(json.dumps(r) + '\n')
    print(f'Saved {len(results)} results to {out_path}')

if __name__ == '__main__':
    main()
