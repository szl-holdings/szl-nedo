# Pre-registration: Blackwell reproduction (LAP104N-EXEC1, owner GREEN LIGHT 2026-12-08)

Owner ruling verbatim: "EVEYHTING WIRED TO BLACKWEL DONT FUCK AROUND WITH SALAD". Salad is dropped from this lane. Owner green light verbatim: "GREEN LIGHT NOW".

## Steps (in order, each receipted)

1. Lane venv: warp-lang + torch pinned (install log receipted; Warp + CUDA versions recorded).
2. Inference smoke on the upstream checkpoint (sha 2be06733...) on the Blackwell: infer.py on the downloaded examples (assets NOT in repo, download separately), numerics pinned bf16/fp32.
3. Training-loop rebuild from paper section 3.3 + appendix (self-supervised incremental-potential loss, instance sampling, curricula). This is engineering work; no shortcuts, no invented hyperparameters: everything from the paper or explicitly marked ESTIMATE and gated.
4. Reproduction run on the Blackwell via szl-gpu-bridge nedo-train job spec: 500K steps target, 98-minute budget class, receipts every run (weights hash, scene hash, config, energy curve, DAT truncation telemetry).
5. Quantitative reproduction gates for PASS: 100:1 stiffness and mass ratios, 225-to-501K vertex scaling, breakdancing at 20 iterations penetration-free, residual-parity vs the paper's published curves.
6. Any miss = receipted STOP. No gate loosening, no recipe tuning to force a pass.

## Discipline

- The Blackwell runs tenants (llama-server, eval lanes). FIRE_LOCK / VRAM-floor gates apply; the dojo chain owns the actual fire; seats report.
- One train attempt at a time; no parallel fires.
- Receipts to wave-logs BEFORE any ledger line (IRON RULE).