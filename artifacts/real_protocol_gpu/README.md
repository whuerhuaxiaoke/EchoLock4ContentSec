# Real protocol GPU follow-up

This directory records the remote-only follow-up phase for ASVspoof/CVoiceFake/GPU Mamba.

Constraints:
- GPU target: CUDA_VISIBLE_DEVICES=4.
- Downloads are performed directly on the remote host. The local machine is not used as a dataset relay.
- New outputs live under `artifacts/real_protocol_gpu`, `data/asvspoof_hf`, and `data/cvoicefake_small`.
- Existing smoke artifacts are not overwritten.
