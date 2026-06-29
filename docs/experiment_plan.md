# Experiment Plan

## Main Experiments

1. Train on ASVspoof-style source data and evaluate in-domain.
2. Cross-domain evaluation on CVoiceFake and ReplayDF manifests.
3. Compare SpeechTokenizer acoustic tokens against fallback acoustic proxy and raw-feature baselines.
4. Report EER, AUC, F1, accuracy, and worst-group EER by domain, attack, codec, and replay condition.

## Ablations

- Mamba backend vs fallback BiGRU.
- Temporal branch only vs spectral/codebook branch only vs fused model.
- BCE only vs BCE plus supervised contrastive loss vs BCE plus EBM-style loss.
- Token cache on/off to validate deterministic frontend behavior.

## Privacy Tests

- Verify semantic token discard in SpeechTokenizer wrapper.
- Audit token cache files for absence of waveform and transcript fields.
- Attempt transcript leakage checks by confirming manifest transcript is not read by dataset/model paths.

## Robustness Tests

- Codec-like distortion, replay/noisy groups, high-frequency attenuation, modulation, and phase anomalies.
- Cross-language and cross-codec group metrics when real metadata is available.
