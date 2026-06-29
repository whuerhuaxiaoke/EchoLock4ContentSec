python -m echolock.eval \
  --config configs/experiments/mixed_domain_eval.yaml \
  --checkpoint artifacts/strong_aug_5epoch_crossdomain_20260616/strong_aug_5epoch/checkpoint.pt \
  --manifest data/mixed_domain/cvoice_asv_balanced_v1/eval_combined.csv \
  --out artifacts/eval_results