# szl-nedo

SZL NeDO — Blackwell-wired lane for the Neural Deformable Optimizer.

Upstream: [zhojyu/nedo](https://github.com/zhojyu/nedo) (Apache-2.0), paper [zhoujingyu.com/nedo.pdf](https://zhoujingyu.com/nedo.pdf). Study receipt: wave-logs mesh/2026-12-08/ouroboros/frontier-push/lap104n-nedo-study/ (commit 67c5d995) + AMEND1 (commit 2c13e630, owner ruling: everything wired to Blackwell).

## What this lane does

1. Governed reproduction of NeDO on the owner Blackwell (98GB RTX PRO 6000), wired via szl-gpu-bridge DSSE job specs. Salad is dropped from this lane per owner ruling.
2. Rebuild of the training loop from the paper + appendix (upstream releases a simplified inference-only implementation; training code is NOT released).
3. Simulation receipts for every run (proposed governed receipt type v0: residual curve with Merkle root, DAT truncation count + magnitude, weights/scene sha256, energy monotonicity, ABSTAIN on truncation-rate threshold).
4. Estate extensions per LAP104N evolution plan (Burgers first gate, PDE path, cosmos solver service once reproduction PASSes).

## Guards (fail-closed)

- Numerics pinned to the paper regime: bf16/fp32 accumulation, no FP8 paths.
- Per-run receipts: hardware, CUDA/Warp versions, numerical config.
- Residual-parity check against the paper's published curves required for PASS; parity miss = receipted STOP.
- FIRE_LOCK / VRAM / tenant discipline: the Blackwell runs tenants; the dojo chain owns fires; seats report.
- No gate loosening, anywhere, ever.

## Provenance

See PROVENANCE.json. Upstream HEAD verified: df8f8945dabcc45cb35e5b664cddb71f00b40c61. Checkpoint sha256: see PROVENANCE.json.

## Status

LAP104N-EXEC1 (2026-12-08): lane bootstrapped. Upstream cloned to the box lane dir, checkpoint sha-verified, lane venv bootstrapping (warp-lang + torch), GitHub issues filed (.github #1123 repo creation blocked by integration 403, owner one-click; governed-receipt-spec #69 sim receipt v0; acoustic-validation #28 Burgers gate).