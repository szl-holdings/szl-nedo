# Teach-the-Models Lane Design (R25 staging, owner directive 2026-12-21)

Goal: the NEDO learned optimizer (the 500K checkpoint) becomes the teacher for the model fleet.

Sequence (gated, fail-closed):
1. The 66K validation passes (R21 abort point + h128 unlock covered, zero hard-cap events, clamp activations below threshold).
2. The fresh 500K fires on the box (checkpoints every 5000 steps, 3 retained, on-abort save).
3. The 500K passes its post-run gates (trainer health, caps v3 windowed scoring, E5 horizon-128 held-out eval on the final ckpt).
4. Teacher data generation: nedo_teacher_gen.py rolls the trained optimizer over the 840-scene pool and records (state features, correction) pairs as JSONL. Receipt with ckpt hash, scene count, iteration count.
5. The pairs are packaged as an SZLHOLDINGS dataset (private) for fleet SFT mixes.
6. The fleet models (chaski, salad-ring lineage) train on the mix; eval receipts per the estate standard.

Honest boundary: steps 4-6 cannot start until the checkpoint exists. This note + the generator are staged now so the lane executes the moment the gates pass.