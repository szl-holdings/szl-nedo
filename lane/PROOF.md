# NEDO Lane Proof Index

Every claim in this lane is backed by an immutable receipt in the private dataset SZLHOLDINGS/wave-logs (mesh/ paths). Receipts are published before ledger entries; every publish is verified by byte-exact readback.

## Receipt ladder (LAP139-NEDO)
| Receipt | Wave-logs commit | What it proves |
|---|---|---|
| Study (LAP104N) | 67c5d995 (+AMEND1 2c13e630) | Upstream study, owner ruling: everything wired to Blackwell |
| R2-R17 series | lap139-vibe-web-r2..r17 paths | Environment builds, cohort runs, caps evolution v1 to v3 |
| R18 | 2c2b3f31 | Brev node repaired, 500-step learning probe VERDICT_LEARNING (loss 2027.61 to 173.48) |
| R19 | 9d039c2c | 500K v2 fired owner-adjudicated; early health verified |
| R21 | 314b2140 | 500K v2 self-aborted fail-closed at step 30839: hard raw_max 0.1199 m at the horizon-64 unlock; no checkpoint existed |
| R22 | 7126e8ed | Kimi adjudication NO-GO re-fire; gated accumulator-bound fix program required (nonce SZL-KIMI-LAP139-R21-500K-ABORT-ADJUDICATION-20261216) |
| R23 | 1a3fee43 | Accumulator-bound fix landed (Kimi nonce SZL-KIMI-LAP139-R23-ACCUMULATOR-FIX-20261221, CONCUR); gate-1 tests pass; 66K fatal+max-horizon validation launched on the forever-home box |

## The R23 fix (trainer sha 2e626308d16089c0)
- Root cause (R21): the log_scale accumulator was unbounded above; a correction of 0.1199 m breached the 0.1 m hard cap at the horizon-64 unlock.
- Fix: persistent accumulator bound at log(CORRECTION_CAP) = -2.302585 in the live Triton kernel, the eager path, and the stored history. The per-iteration correction = exp(log_scale) * tanh(direction) <= 0.1 m by construction; the R21 abort is structurally unreachable.
- Kimi refinements adopted in full: clamp-sufficiency unit tests, clamp-storm abort (fault code TRAIN_V2_FAIL_REV63_CLAMP_STORM at >100 consecutive or >1 percent per 1000-step window), per-step clamp telemetry, periodic checkpoints every 5000 steps (3 retained) plus on-abort checkpoint.
- Gate 1 (unit tests) PASS: clamp-sufficiency, adversarial controller (+1000 cannot breach), healthy band untouched, source assertions, compile clean.

## Honest status
- No model weights have been produced yet. The 500K v2 aborted before its first save (R21); the fresh 500K on sha 2e626308 fires only after the validation gates pass.
- The validation run (66K steps, exact production config and seed, covering the R21 abort point and the horizon-128 unlock) is the current gate.
- This class of loss cannot recur: the R23 trainer checkpoints every 5000 steps and saves on abort.