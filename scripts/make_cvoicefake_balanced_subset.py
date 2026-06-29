"""Generate balanced subsets from CVoiceFake manifests."""
import argparse
import pandas as pd
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest-dir', default='data/CVoiceFake_small/manifests')
    parser.add_argument('--out-dir', default='data/CVoiceFake_small/balanced_subset')
    parser.add_argument('--train-per-class', type=int, default=4000)
    parser.add_argument('--dev-per-class', type=int, default=800)
    parser.add_argument('--eval-per-class', type=int, default=800)
    parser.add_argument('--seed', type=int, default=20260609)
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    for split, n in [('train', args.train_per_class), ('dev', args.dev_per_class), ('eval', args.eval_per_class)]:
        df = pd.read_csv(f'{args.manifest_dir}/{split}.csv')
        parts = []
        for label in ['bonafide', 'spoof']:
            sub = df[df['label'] == label]
            if len(sub) < n:
                print(f'WARNING: {split}/{label} has only {len(sub)} rows, requested {n}, using all')
                parts.append(sub)
            else:
                parts.append(sub.sample(n=n, random_state=args.seed))
        balanced = pd.concat(parts).sample(frac=1, random_state=args.seed).reset_index(drop=True)
        balanced.to_csv(out / f'{split}.csv', index=False)
        print(f'{split}: {len(balanced)} rows, labels: {balanced["label"].value_counts().to_dict()}')

if __name__ == '__main__':
    main()
