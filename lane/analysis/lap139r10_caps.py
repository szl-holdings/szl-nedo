#!/usr/bin/env python3
# LAP139-NEDO-R10: caps v3 — OWNER ADJUDICATION of the second falsifier event.
# Owner decision (via the seat adjudication question, 2026-12-13): 'Release on 4 passing caps (recommended)'.
# The amplitude limb (A_abs_cap) is NOT confirmatory-grade on real data (two healthy falsifier events:
#   88003 z=468.26 vs cap 419.88; 88031 z=545.81 vs cap 500.0, the latter INSIDE the synthetic pathology
#   band min 543.76, from a second hard scene) -> moved to ADVISORY TELEMETRY (recorded, never gating).
# The four remaining enforced caps passed on ALL EIGHT healthy runs incl. both falsifier runs:
#   inst_exceedance_cap, batch_level_cap, drift_log_slope_cap, drift_late_early_cap.
# Real-time protection = the trainer's always-live hard gates (raw_max, quarantine, model-fault,
#   growth, saturation, bounded-mapping invariant, gradgate K=20), impeccable across every run.
import json, sys, hashlib, time
from pathlib import Path
A = Path('/home/stephen/szl_sims/lane_nedo/analysis')
v2 = json.loads((A / 'lap139r7_caps_OWNER_ADOPTED_v2.json').read_text())
caps = dict(v2)
caps['name'] = 'LAP139-R10 owner-adjudicated cap set v3 (amplitude advisory)'
caps['owner_adjudication'] = 'verbatim 2026-12-13 via seat adjudication question: Release on 4 passing caps (recommended); the preregistered one-attempt rule escalated the second falsifier event to the owner; the owner released on the four consistently-passing caps'
caps['advisory_amplitude_cap'] = caps.pop('A_abs_cap')
caps['advisory_amplitude_note'] = 'ADVISORY ONLY, never gating: the amplitude limb failed its own healthy falsifier twice (88003: 468.26 vs 419.88; 88031: 545.81 vs 500.0, inside the synthetic mild_spikes band min 543.76, scene aaron_013__top_jacket__140_140_01 vs 128_128_01 for the first event); the healthy real tail overlaps the synthetic pathology band, so the limb is not confirmatory-grade on real data; values recorded in every gate score'
caps['v1_falsifier_event'] = v2.get('v1_falsifier_event')
caps['v2_falsifier_event'] = {'seed': 88031, 'worst_stream_max_z': 545.81, 'cap': 500.0, 'scene': 'aaron_013__top_jacket__140_140_01', 'budget': 10, 'horizon': 1, 'steps': '49-54', 'trainer_health': 'TRAIN_V2_OK loss 1211->187 improving, zero fault counters, raw_max_max 0.027m', 'per_stream_z': [153.72, 545.81, 120.17, 208.64, 205.11, 151.67, 161.22, 99.49, 170.25, 259.82, 292.46, 96.06]}
sys.path.insert(0, str(A))
import rev7_cap_coherence_check as coh
chk = coh.run(caps)
caps['coherence'] = {k: v for k, v in chk.items() if k != 'caps'}
(A / 'lap139r10_caps_OWNER_ADJUDICATED_v3.json').write_text(json.dumps(caps, indent=1))
sha = hashlib.sha256((A / 'lap139r10_caps_OWNER_ADJUDICATED_v3.json').read_bytes()).hexdigest()
prereg = {
  'lap': 'LAP139-NEDO-R10',
  'utc_frozen': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
  'caps_sha256': sha,
  'd9_coherence': chk['overall'],
  'owner_adjudication': 'Release on 4 passing caps (recommended) — the four enforced caps: inst_exceedance_cap 6447, batch_level_cap 15.32, drift_log_slope_cap 5e-5, drift_late_early_cap 1.666; amplitude ADVISORY',
  'cohort': 'the RECORDED fresh cohort runs 88031/88032/88033 (lap139r7 receipts stand) are RE-SCORED under the adjudicated caps v3 — no re-runs, no retroactive gate change: the release criteria changed by owner adjudication, the run evidence is unchanged',
  'pass_criteria': 'per seed: trainer health (TRAIN_V2_OK + loss_finite + zero quarantines/model_faults/rollbacks/numeric_failures) AND caps-v3 run_pass (4 enforced caps); release = AND over the 3 recorded seeds',
  'on_pass': 'A-lane: dryrun 88011 -> stress 88012 -> fault-injection -> 20k canary 88013 (caps v3) -> held-out eval >= 10/15 -> STAGED 500K V2 FIRE seed 88021 behind 40960 MiB 3x60s util<5 gates (owner pre-authorized) -> postfire adjudication with caps v3 (amplitude recorded advisory)',
  'on_fail': 'CHAIN_STOPS_FAIL_CLOSED, receipt, no fire',
}
assert chk['overall'] == 'COHERENT', 'D9 INCOHERENT'
(A / 'lap139r10_prereg.json').write_text(json.dumps(prereg, indent=1))
print('CAPS_V3_FROZEN sha256', sha)
print('ENFORCED', json.dumps({k: caps[k] for k in ['inst_exceedance_cap', 'batch_level_cap', 'drift_log_slope_cap', 'drift_late_early_cap']}))
print('ADVISORY amplitude', caps['advisory_amplitude_cap'])
print('D9', chk['overall'])
print('PREREG_V3_WRITTEN')
