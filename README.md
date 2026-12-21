---
license: apache-2.0
tags:
- szl-holdings
- nedo
- neural-deformable-optimizer
- governed-reproduction
---

# szl-nedo

SZL NeDO: the Blackwell-wired lane for the Neural Deformable Optimizer. Backend (trainer, gates, tests, CI) and frontend (this card + the proof index) are wired in this repo; the Hugging Face mirror is [SZLHOLDINGS/szl-nedo](https://huggingface.co/SZLHOLDINGS/szl-nedo).

Upstream: [zhojyu/nedo](https://github.com/zhojyu/nedo) (Apache-2.0), paper [zhoujingyu.com/nedo.pdf](https://zhoujingyu.com/nedo.pdf). The upstream project is not authored by SZL Holdings; upstream releases an inference-only implementation, the training loop here is an independent rebuild from the paper + appendix.

## The lane (backend)

- `lane/train_nedo_v2_tel.py`: the production trainer (rev63, sha16 2e626308d16089c0). Fail-closed by construction: state guards, hard caps, clamp-storm abort, periodic + on-abort checkpointing.
- `lane/test_accumulator_bound_r23_ci.py`: the gate-1 accumulator-bound tests, run in CI on every push and PR (`.github/workflows/lane-tests.yml`).
- `lane/analysis/`: the cap-coherence gate scorer, run health checker, held-out eval and eval checker, and the owner-adjudicated caps v3 + preregistration.
- `lane/lap139r10_chain.sh`, `lane/lap139r10b_continuation.sh`: the preregistered verification chain (caps freeze, cohort re-score, dryrun, stress, fault battery, canary, held-out eval, staged fire).
- `lane/r23_patch.py`, `lane/r23_patch2.py`: the exact-match patch record of the R23 accumulator-bound fix (auditable diff history).

## Proof (frontend)

See [lane/PROOF.md](lane/PROOF.md): the full receipt ladder R1 through R23 with wave-logs commits, the 500K fire and fail-closed abort verdict, both Kimi adjudication nonces, the R23 root cause and fix, and the honest status line. Every claim is receipted in the private dataset SZLHOLDINGS/wave-logs with byte-exact readback verification.

Key facts, honestly stated:

1. The training environment learns: 500-step probe loss 2027.61 to 173.48; 20K canary median loss 205 to 56, zero faults.
2. The first 500K fired (owner-adjudicated) and self-aborted fail-closed at step 30839: a 0.1199 m correction breached the 0.1 m hard cap at the horizon-64 unlock. No checkpoint existed. The fail-closed design worked as intended.
3. Root cause was the unbounded log_scale accumulator. The R23 fix bounds it persistently at log(CORRECTION_CAP); the breach is structurally unreachable now. Gate-1 tests prove it.
4. No model weights exist yet. The fresh 500K on the fixed trainer fires only after the validation gates pass. When it does, checkpoints land every 5000 steps.

## Limitations

- No model weights have been produced yet; this repository contains code, tests, and receipts, not trained artifacts.
- The training loop is an independent rebuild from the paper and appendix, not upstream code; upstream releases inference-only.
- Simulation research only. Clinical status UNKNOWN; not a medical device; no patient data, no PHI, no clinical claims.
- The caps and gates are calibrated on this lane's recorded cohorts; the amplitude limb is advisory per the owner-adjudicated one-attempt rule.
- Receipts live in the private dataset SZLHOLDINGS/wave-logs; public readers see this index, not the underlying corpus.

## Guards (fail-closed)

- Numerics pinned to the paper regime: bf16/fp32 accumulation, no FP8 paths.
- Per-run receipts: hardware, CUDA/Warp versions, numerical config, seeds, schedule.
- Hard caps: correction 0.1 m, model output bound 0.5 m, raw_max hard gate; clamp-storm abort (TRAIN_V2_FAIL_REV63_CLAMP_STORM).
- Owner-adjudicated caps v3 gate every release; no gate loosening, anywhere, ever.
- The Blackwell runs tenants; fires are gated and receipted.

## Scope and data boundary

Governed NeDO reproduction, training-loop rebuild, simulation receipts, and gated estate extensions. Clinical status UNKNOWN: this lane is simulation research; no patient data, no PHI, no clinical claims.

## Provenance

- Study receipt: wave-logs mesh/2026-12-08/ouroboros/frontier-push/lap104n-nedo-study/ (commit 67c5d995) + AMEND1 (2c13e630, owner ruling: everything wired to Blackwell).
- Pre-registration: [PREREGISTRATION-blackwell-repro.md](PREREGISTRATION-blackwell-repro.md).
- Receipt ladder: [lane/PROOF.md](lane/PROOF.md).
- This repo is the source of truth; the HF repo is its mirror.