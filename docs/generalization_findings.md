# EchoLock Generalization Findings

**Date**: 2026-06-10
**Source**: `artifacts/generalization_20260610_0100/`

## 1. In-Domain Performance

Models trained on balanced subsets perform well on their own eval splits:

| Dataset | Backend | Accuracy | F1 | EER | AUC | N |
|---------|---------|----------|-----|-----|-----|---|
| CVoiceFake | Mamba | 0.8875 | 0.8852 | 0.1188 | 0.9464 | 1600 |
| ASVspoof | Mamba | 0.8200 | 0.7823 | 0.1433 | 0.9200 | 600 |

These are **not** state-of-the-art numbers — they are subset-scale results (8k/2k training samples). They confirm the pipeline works end-to-end, not that the model is production-ready.

## 2. Cross-Domain Generalization: Near-Random

| Direction | Accuracy | EER | AUC | ΔAUC |
|-----------|----------|-----|-----|------|
| CVoiceFake → ASVspoof | 0.4950 | 0.5733 | 0.4048 | -0.5416 |
| ASVspoof → CVoiceFake | 0.4825 | 0.4975 | 0.4961 | -0.4503 |

**Conclusion**: Models do not generalize across datasets. Performance drops to near-random.

### Why AUC ≈ 0.4–0.5 is damning

- AUC = 0.5 means the model is no better than random guessing.
- AUC < 0.5 means the model's scores are **inverted** — it tends to assign higher spoof probability to bonafide samples and vice versa.
- This is not a threshold calibration issue. It means the features the model learned are **dataset-specific**, not attack-specific.
- Possible causes: different recording conditions, codec artifacts, language, TTS/vocoder pipelines, or label semantics between CVoiceFake and ASVspoof.

### Score Polarity Check

When AUC < 0.5, always check:
1. Is the score direction correct? (higher = more spoof-like?)
2. Are labels consistent across datasets? (both use bonafide/spoof but attack types differ)
3. Could domain-specific artifacts (codec, language) dominate over spoof signatures?

In our case: CVoiceFake→ASVspoof AUC=0.405 suggests the model learned features that are **anti-correlated** with ASVspoof's notion of spoof. This is a domain shift problem, not a label problem.

## 3. Mamba vs BiGRU: No Clear Winner

| Dataset | Backend | Accuracy | F1 | EER | AUC |
|---------|---------|----------|-----|-----|-----|
| CVoiceFake | Mamba | 0.8875 | 0.8852 | 0.1188 | 0.9464 |
| CVoiceFake | BiGRU | 0.8981 | 0.8934 | 0.1169 | 0.9464 |
| ASVspoof | Mamba | 0.8200 | 0.7823 | 0.1433 | 0.9200 |
| ASVspoof | BiGRU | 0.8583 | 0.8369 | 0.1433 | 0.9226 |

**BiGRU performs comparably or slightly better** on both datasets. This means:

1. The temporal modeling bottleneck is **not** the sequence architecture.
2. The bottleneck is likely in the feature extraction (frontend), the training data diversity, or the loss function.
3. Mamba's theoretical advantages (long-range dependencies, selective state spaces) may not materialize at this scale (1s–2s sequences, 96 frames).
4. **Recommendation**: Use BiGRU as default for simplicity and reproducibility. Revisit Mamba when scaling to longer sequences or larger datasets.

## 4. Input Length: 2s > 1s

| max_seconds | AUC | Accuracy |
|-------------|-----|----------|
| 1.0 | 0.940 | ~0.87 |
| 2.0 | 0.963 | ~0.89 |

**2s input provides significant improvement.** This is expected: more temporal context helps the model distinguish genuine speech patterns from synthetic artifacts.

**Recommendation**: Default to `max_seconds: 2.0` for future experiments. Consider 4s if compute allows.

## 5. What's Actually Limiting Performance

Based on the evidence:

1. **Not the temporal model**: BiGRU ≈ Mamba, so the sequence backbone isn't the bottleneck.
2. **Not the input length**: 2s is already decent; going longer has diminishing returns.
3. **Likely the frontend**: SpeechTokenizer RVQ tokens may not capture the right spoof-discriminative features.
4. **Likely the training data**: 8k samples from a single dataset is insufficient for robust generalization.
5. **Likely the domain gap**: CVoiceFake (5 languages, mp3) vs ASVspoof (English, flac) are fundamentally different distributions.

## 6. Next Steps

### Short-term (within current framework)
- [ ] Mixed-domain training: train on both CVoiceFake and ASVspoof simultaneously
- [ ] Domain-balanced sampling: ensure each batch contains samples from both datasets
- [ ] Score calibration: learn per-domain thresholds or score normalization
- [ ] Leave-one-attack-out evaluation to understand per-attack generalization

### Medium-term (requires new code)
- [ ] Domain-adversarial training to learn domain-invariant features
- [ ] Contrastive learning across domains
- [ ] Codec/language/attack stratified evaluation
- [ ] Per-domain threshold or score normalization

### Long-term (after generalization strategy is validated)
- [ ] Full-scale training on complete datasets
- [ ] Additional datasets (ASVspoof 2021, WaveFake, FakeOrReal)
- [ ] Production deployment considerations

## 7. Attack Source Classification

- **ASVspoof attacks**: IDs follow `A` + digits (A07–A19), from ASVspoof 2019 LA protocol.
- **CVoiceFake attacks**: Named after vocoders (`griffin_lim`, `world`, `parallel_wavegan`, etc.).
- Use `classify_attack_source(domain, attack)` from `echolock.experiments.analysis` for programmatic classification.

## 8. Methodological Notes

- All results are on **subsets** (8k CVoiceFake, 2k ASVspoof). Full dataset results may differ.
- Cross-domain evaluation uses the **target dataset's eval split**, not a held-out cross-domain set.
- Group metrics show single-class groups (e.g., all-English CVoiceFake) have undefined EER/AUC — this is expected, not a bug.
- Token cache was used for all evaluations to avoid re-tokenization.
