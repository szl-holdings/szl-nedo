'''LAP135 rev6.2.2-tel: train_nedo_v2_tel.py - logging-only episode-identity telemetry patch (D11 closure, staged 2026-12-12, NOT the frozen rev6.2.2 trainer; training dynamics byte-identical code path, adds inst_episodes list + series-out episodes key). Base: LAP135 rev6.2 train_nedo_v2.py - Kimi rev6.2 criterion ruling (nonce KIMI-REV62-RULING-20261210-2f8e94b6,
echo exact; forensic attribution nonce SZL-KIMI-LAP135-REV62-TUNING-7E4C19 verdict RELAX_SPIKE_CRITERION).
rev6.2 vs rev6: the batch-mean 3x-running-median zero-exceedance veto is REPLACED by the ruled 3-part
fail-closed spike gate; OPTION B bounded mapping and all fourteen other rev6.1 criteria are FROZEN.
Forensic attribution (CTO seat, published mesh/2026-12-10/ouroboros/cto-rev62-forensics/): composition
hypothesis FALSIFIED (per-instance heavy tails 82-127x on every instance, LOO kill rate 0.845); ruling
A = dynamic transients (reset recovery + heavy tail), NOT model pathology. NEW GATE per the ruling:
(1) excursion = per-instance robust z-score (loss-median)/(1.4826*MAD) > 6 computed ONLY on
reset-free samples (rev6.2.2: FIVE post-reset steps r..r+5 inclusive, 200-step windows); (2) recovery bound: >= 90 pct of
excursions back below 1.5x pre-spike median within 50 steps; (3) hard gates: raw_max > 0.1 or
grad_rms gate spec-v2 (nonce SZL-KIMI-LAP135-REV62-GRADGATE-RECAL): warmup steps 0-500
inclusive excluded, then K=20 CONSECUTIVE steps with grad_rms > 5.0 required to fail (any <= 5.0
resets the streak; missing/negative/NaN/Inf telemetry = immediate fail); any quarantine = fail,
rising 1000-step rolling median = fail. The gate lives in module-level compute_rev62_gate() so the offline validator runs the
EXACT production code path against the forensic series (fire-chain condition (i): reset timestamps
aligned to the loss series, rev6.2.2 5-step exclusion validated). DISCLOSED INTERPRETATIONS: (a) reset events
= reinit AND frame-advance AND grad-emergency reinit, all step-stamped per instance (a frame advance
resets the energy scale the same way a reinit does); (b) recovery failure = GATE failure, NOT
instance quarantine (fault-domain separation: loss excursions never strike instances, the rev3
misattribution class stays dead); (c) rising 1000-step rolling median = net test
median(last1000) > median(steps 1001-2000) after warmup (frozen before the run,
oscillation-tolerant); (d) grad_rms = the per-step persisted per-instance raw pre-normalization gradient norm (the last
computed instance of the step; the exact ordered series replayed from nedo_v2_dryrun_rev6.pt:
n=5000 min 0.0073 med 0.0930 p95 2.17 p99 10.92 max 45.19, 127/5000 steps > 5 incl step 0 = 10.64
- the forensic receipt 0.01-2.4 claim had NO records and was unverifiable; the step-0 abort is
adjudicated GATE_SPEC_MISCALIBRATION / FALSE_POSITIVE_FAIL_CLOSED per the gradgate ruling), NOT
the normalized accumulated global norm; (e) the original
batch-mean 3x count stays REPORTED as telemetry per the rev6.2 tuning ruling; (f) reset-free
coverage is computed and reported per instance and run with eligible-window counts (rev6.2.2,
Kimi nonce SZL-KIMI-LAP135-REV63-RECONCILIATION Q2, owner-frozen 2026-12-11): the 50-step post-reset
exclusion is replaced by FIVE post-reset steps (reset step r through r+5 inclusive, z resumes r+6,
all reset types); an instance with fewer than 25 eligible samples is INSUFFICIENT_DATA and any
unresolved insufficient window makes the run-level z_result DEGENERATE_INCOMPLETE rather than PASS
- never a silent pass; (g) hard gates are guarded by not-model_fault so HANDLED
injected faults (fault-injection tests) roll back per the rev4 fault-domain spec instead of
misfiring the hard gate.
Previously rev6 (nonce SZL-KIMI-LAP135-REV61-ADJUDICATION).
rev6 vs rev5: OPTION B DIRECT BOUNDED MAPPING approved. log_scale = log(STEP_MIN) +
sigmoid(raw scale_head output) * log(STEP_MAX/STEP_MIN), memoryless per iteration (NO
accumulation) - eliminates the SRUOC ratchet class STRUCTURALLY at train AND eval.
bounded_scale=True for v2; the v1 path (bounded_scale=False) is bit-for-bit unchanged so the
v1 15/15 receipts stay valid. Interpretation note, disclosed: the sigmoid input is the RAW
scale_head output (pre-tanh-squash) so the full [log(1e-4), log(0.5)] range is reachable; the
squashed scale_controller output (range (-3,1)) would compress sigmoid to (0.047,0.731) and
make STEP_MAX unreachable. Initial-scale note, disclosed: zero-init direction head means
updates start at exactly 0; the initial scale CEILING is sigmoid(log(3.0))-mapped ~0.0596 m
(below CORRECTION_CAP 0.1 m, so no clamp-storm at start); the dry-run adjudicates empirically.
New telemetry: per-step controller (scale_head) gradient norm + live-step count; ls_min
tracking; sigmoid saturation (|raw|>4, both rails) detection with renamed fail-closed abort
TRAIN_V2_FAIL_CONTROLLER_SATURATION_DEAD_GRADIENT (rev6.1 tension-1 ruling: the rev5 abort
was CORRECT, relabeled); bounded-mapping invariant abort if ls ever leaves
[log(1e-4), log(0.5)] or the 0.5 m model-out bound ever fires (structurally impossible).
Pass criteria per rev6.1: all steps completed, 0 quarantines/faults/rollbacks/guard-skips,
ls bounds hold, raw_max <= 0.5 every step, model_out_bound_activations == 0 exactly,
grad clip rate < 1 pct, controller grad norm > 0 on > 95 pct of steps, loss@5000 < loss@1000
(medians), no loss spike > 3x running median in any 100-step window. clamp_activations
(0.1 m sim cap) stays telemetry-only per rank3/rank7; the exactly-zero clamp criterion maps
to model_out_bound_activations (the 0.5 m bound clamp) - counter-name mapping disclosed.
Previously rev5 (nonce SZL-KIMI-LAP135-REV5-LOGSCALE-RULING).
rev5 vs rev4: (1) RANK1 accepted-history log_scale cap at log(0.5): stored history.log_scale
clamped to <= log(0.5) after each accepted iteration; the current step update computation is
unchanged per the ruling placement note; principled alignment with the enforced 0.5 m bound,
NOT renormalization. (2) RANK2 grad clip 1.0 -> 10.0 (1.0 sat below the clean unclipped norm
5.2-7.8 and clipped 1180/1180 steps = uniform 6-8x effective-LR cut on the AdamW group).
(3) RANK3 decoupled weight decay 1e-4 on scale_head params ONLY (separate optimizer groups).
Ranks 4-6 (controller centering, objective penalty, renormalization) deferred/rejected.
Pass criteria adjusted: ls_cap_holds, grad clip rate < 1 pct, grad p99 < 10, relaxed loss
divergence bound. NOTE the ruling tension, disclosed: the placement note caps only the STORED
value, so a single +1 controller increment can transiently push raw_max to exp(log(0.5)+1)
~ 1.36 m; the p99 < 0.5 criterion adjudicates empirically and honestly.
Previously rev4 (nonce SZL-KIMI-LAP135-REV4-ROOTCAUSE).
rev4 changes vs rev3, per Kimi ranked ruling:
(1) RANK1 instrumentation: per-step raw model output max (pre-bound), log_scale max, unclipped
    global grad norm, param/optimizer-state finiteness; all in records + guard log.
    NORMALIZATION INARIANT VERIFIED BY CODE INSPECTION (release-blocking item): the network
    output is exp(log_scale)*tanh(direction); log_scale is an ACCUMULATED controller
    (history.log_scale + controller each iteration, clamp_min -20 only, NO upper bound);
    unit-RMS normalization (free_rms) applies to INPUT features only, NOT the final output.
    raw_max measures the true final per-iteration correction. The explosion mechanism is the
    unbounded log_scale accumulator, so the rev3 raw_max 209.7 m is CONSISTENT with the code.
(2) RANK2 (e+c) global model-fault domain: nonfinite update/grad/param/optimizer-state OR raw
    output > 10 m -> reject optimizer update, roll back network+optimizer to last known-good
    snapshot (every 100 clean steps); budget 3 rollbacks per 500-step window; abort on
    exhaustion or repeat fault within 20 steps after the 3rd. Model faults NEVER strike or
    quarantine instances (fault-domain separation).
(3) RANK3 (c) clamp_rate strike REMOVED as instance-strike source; clamp counters kept as
    telemetry only; global clamp-health abort: clamp on >= 80 percent of steps for 2
    consecutive 100-step windows after step 500 with raw_max > 0.5 m -> fail-closed abort.
(4) RANK4 (a) defense-in-depth model-output bound 0.5 m component-wise (same convention as
    the 0.1 m sim cap), applied BEFORE the sim cap; pre-bound and post-bound both logged.
    CORRECTION_CAP stays 0.1 m (rank 7: do not raise).
(5) gradient safety: global grad-norm clip 1.0 before optimizer step (unclipped logged);
    nonfinite grad -> global model fault.
(6) persistent growth abort: raw_max > 0.5 m on > 5 percent of steps in any 500-step window
    after step 500 -> fail-closed abort.
(7) production LR prefix: --schedule-steps decouples LR schedule length from train length
    (dry-run gate = first 5000 steps of the EXACT 500k production schedule).
NO weight decay, NO output penalty, NO per-step output renorm, NO tanh head (ranks 5-7 rejected
for the minimal rev4).'''
import argparse, copy, json, math, random, sys, time
from dataclasses import replace
from pathlib import Path
import torch
REPO = Path('/home/stephen/szl_sims/lane_nedo/nedo')
sys.path.insert(0, str(REPO))
from nedo.config import Material, load_config, resolve_device
from nedo.model import ModelBuilder
from nedo.nn.network import LearnedOptimizer
from nedo.scene import Scene
from nedo.solver.solver import Solver
from nedo.state import Control, History, State
HORIZONS = [1, 2, 4, 8, 16, 32, 64, 128]
UNLOCK_EVERY = 5000
HORIZON_WINDOW = 6
LR_HI = 1e-4
LR_LO = 1e-7
EXTENT_MULT = 20.0
CORRECTION_CAP = 0.1
MODEL_OUT_BOUND = 0.5
MODEL_FAULT_RAW_MAX = 10.0
LOG_SCALE_CAP = math.log(0.1)  # R23: stored-history bound aligned to CORRECTION_CAP (Kimi SZL-KIMI-LAP139-R23-ACCUMULATOR-FIX-20261221)
BOUNDED_SCALE = True
STEP_MIN = 1e-4
STEP_MAX = 0.5
LOG_STEP_MIN = math.log(STEP_MIN)
LOG_STEP_MAX = math.log(STEP_MAX)
LOG_STEP_RANGE = math.log(STEP_MAX / STEP_MIN)
SIGMOID_SAT_ABS = 4.0
SIG_SAT_LO = LOG_STEP_MIN + (1.0 / (1.0 + math.exp(SIGMOID_SAT_ABS))) * LOG_STEP_RANGE
SIG_SAT_HI = LOG_STEP_MIN + (1.0 / (1.0 + math.exp(-SIGMOID_SAT_ABS))) * LOG_STEP_RANGE
SPIKE_Z = 6.0
SPIKE_WIN = 200
SPIKE_WIN_MIN = 25
RESET_EXCLUDE = 6  # rev6.2.2: five post-reset steps, reset step r through r+5 inclusive (6 positions), z resumes r+6 (Kimi SZL-KIMI-LAP135-REV63-RECONCILIATION Q2, owner-frozen 2026-12-11)
RECOVERY_STEPS = 50
RECOVERY_FRAC = 1.5
RECOVERY_MIN_OK = 0.90
HARD_RAW_MAX = 0.1
HARD_GRAD_RMS = 5.0
GRAD_GATE_AFTER_STEP = 500
GRAD_RMS_K = 20
GATE_SPEC_VERSION = 'rev622-gate-spec-v3 (Kimi nonce SZL-KIMI-LAP135-REV63-RECONCILIATION)'


def _med(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return None
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def rev62_grad_gate_step(step, grad_rms, used, model_fault, grad_rms_run,
                         first_breach_step, counters, shadow):
    '''rev62-gate-spec-v2 per-step grad gate decision (Kimi nonce
    SZL-KIMI-LAP135-REV62-GRADGATE-RECAL). Returns (abort_reason_or_None, grad_rms_run,
    first_breach_step). Warmup steps 0..GRAD_GATE_AFTER_STEP excluded; K=20 consecutive
    breaches post-warmup required to fail; any <=5.0 resets the streak; missing (None with
    used>0) / negative / NaN / Inf telemetry = immediate INVALID fail; model_fault steps
    reset the streak and never fail (frozen rev4 fault-domain spec: HANDLED injected faults
    roll back instead of misfiring the hard gate). Module-level so the synthetic tests run
    the EXACT production code path.'''
    if not model_fault and ((grad_rms is None and used > 0)
                           or (grad_rms is not None and (not math.isfinite(grad_rms) or grad_rms < 0))):
        if shadow:
            counters['grad_gate_shadow_would_fire'] = counters.get('grad_gate_shadow_would_fire', 0) + 1
            return None, grad_rms_run, first_breach_step
        return 'TRAIN_V2_FAIL_REV62_HARD_GRAD_RMS_INVALID', grad_rms_run, first_breach_step
    if step <= GRAD_GATE_AFTER_STEP or model_fault:
        if grad_rms is not None and math.isfinite(grad_rms) and grad_rms > HARD_GRAD_RMS:
            counters['grad_rms_warmup_breaches'] = counters.get('grad_rms_warmup_breaches', 0) + 1
        return None, 0, None
    if grad_rms is not None and grad_rms > HARD_GRAD_RMS:
        if grad_rms_run == 0:
            first_breach_step = step
        grad_rms_run += 1
        counters['grad_rms_breaches'] = counters.get('grad_rms_breaches', 0) + 1
        if grad_rms_run >= GRAD_RMS_K:
            if shadow:
                counters['grad_gate_shadow_would_fire'] = counters.get('grad_gate_shadow_would_fire', 0) + 1
                return None, grad_rms_run, first_breach_step
            return 'TRAIN_V2_FAIL_REV62_HARD_GRAD_RMS', grad_rms_run, first_breach_step
        return None, grad_rms_run, first_breach_step
    return None, 0, None


def compute_rev62_gate(inst_series, inst_resets, raw_max_hist, batch_means,
                       batch_mean_3x_spikes, max_grad_rms_seen):
    '''rev6.2.2 fail-closed spike gate (Kimi nonces KIMI-REV62-RULING-20261210-2f8e94b6 +
    SZL-KIMI-LAP135-REV63-RECONCILIATION Q2, owner-frozen 2026-12-11). Returns (gate_dict,
    excursions_list). Module-level so the offline validator against the forensic series runs the
    exact production code path. rev6.2.2: 5-step post-reset exclusion (r..r+5 inclusive, z resumes
    r+6) with a mandatory coverage gate: per-instance eligible samples/coverage/window counts; an
    instance with fewer than 25 eligible samples is INSUFFICIENT_DATA; any unresolved insufficient
    window makes the run-level z_result DEGENERATE_INCOMPLETE, never a silent PASS.'''
    excursions = []
    reset_free_samples = 0
    total_samples = 0
    per_inst = {}
    insufficient_instances = 0
    windows_evaluated_run = 0
    windows_insufficient_run = 0
    for idx in sorted(inst_series.keys()):
        series = inst_series[idx]
        resets = [r[0] for r in inst_resets.get(idx, [])]
        total_samples += len(series)
        kept = []
        for st, fv in series:
            excluded = False
            for r in resets:
                d = st - r
                if 0 <= d < RESET_EXCLUDE:
                    excluded = True
                    break
            if not excluded:
                kept.append((st, fv))
        reset_free_samples += len(kept)
        inst_windows_eval = 0
        inst_windows_insuff = 0
        for j in range(len(kept)):
            st, fv = kept[j]
            win = [k[1] for k in kept[max(0, j - SPIKE_WIN + 1):j + 1]]
            if len(win) < SPIKE_WIN_MIN:
                inst_windows_insuff += 1
                continue
            inst_windows_eval += 1
            wmed = _med(win)
            mad = _med(sorted(abs(x - wmed) for x in win))
            if mad is None or mad <= 0:
                continue
            z = (fv - wmed) / (1.4826 * mad)
            if z > SPIKE_Z:
                pre = [k[1] for k in kept[max(0, j - SPIKE_WIN + 1):j]]
                pre_med = _med(pre) if pre else wmed
                recovered = False
                for st2, fv2 in kept[j + 1:j + 1 + RECOVERY_STEPS]:
                    if fv2 <= RECOVERY_FRAC * pre_med:
                        recovered = True
                        break
                excursions.append({'inst': idx, 'step': st, 'z': round(z, 2), 'recovered': recovered})
        adjudicable = len(kept) >= SPIKE_WIN_MIN
        if not adjudicable:
            insufficient_instances += 1
        windows_evaluated_run += inst_windows_eval
        windows_insufficient_run += inst_windows_insuff
        per_inst[idx] = {'eligible_samples': len(kept), 'total_samples': len(series),
                         'coverage': round(len(kept) / max(len(series), 1), 4),
                         'windows_evaluated': inst_windows_eval,
                         'windows_insufficient': inst_windows_insuff,
                         'z_adjudicable': adjudicable}
    excursion_count = len(excursions)
    recovered_count = sum(1 for e in excursions if e['recovered'])
    recovery_rate = (recovered_count / excursion_count) if excursion_count else 1.0
    rolling_rising = False
    if len(batch_means) >= 2000:
        rolling_rising = _med(batch_means[-1000:]) > _med(batch_means[1000:2000])
    coverage = reset_free_samples / max(total_samples, 1)
    if insufficient_instances > 0 or coverage < 0.10:
        z_result = 'DEGENERATE_INCOMPLETE'
    elif recovery_rate >= RECOVERY_MIN_OK:
        z_result = 'PASS'
    else:
        z_result = 'FAIL'
    gate = {
        'z_result': z_result,
        'z_insufficient_instances': insufficient_instances,
        'windows_evaluated_run': windows_evaluated_run,
        'windows_insufficient_run': windows_insufficient_run,
        'per_instance_coverage': per_inst,
        'excursions_z_gt_6_reset_free': excursion_count,
        'recovery_rate_within_50': round(recovery_rate, 4),
        'recovery_bound_met': recovery_rate >= RECOVERY_MIN_OK,
        'hard_raw_max_within_0p1': (max(raw_max_hist) <= HARD_RAW_MAX) if raw_max_hist else False,
        'hard_grad_rms_max_seen': max_grad_rms_seen,
        'hard_grad_rms_single_step_veto': 'WITHDRAWN per Kimi SZL-KIMI-LAP135-REV62-GRADGATE-RECAL (telemetry only)',
        'no_rising_1000_rolling_median': not rolling_rising,
        'reset_free_coverage': round(reset_free_samples / max(total_samples, 1), 4),
        'reset_free_samples': reset_free_samples,
        'total_samples': total_samples,
        'batch_mean_3x_spikes_telemetry': batch_mean_3x_spikes,
        'exclusion_degenerate': coverage < 0.10,
        'spec': 'rev622-gate-spec-v3: z>(loss-median)/(1.4826*MAD) 6.0, win 200 (min 25), reset-exclude 5 post-reset steps (r..r+5 incl, z resumes r+6, all reset types), coverage gate (per-inst eligible/window counts, <25 eligible = INSUFFICIENT_DATA, unresolved => z_result DEGENERATE_INCOMPLETE not PASS), recovery<=1.5x pre-spike median within 50, >=90pct, hard raw_max<=0.1 every step, grad_rms warmup<=500 + K=20 consecutive >5.0 from step 501 + invalid-telemetry immediate fail, no rising 1000-roll-median (Kimi nonce SZL-KIMI-LAP135-REV63-RECONCILIATION)',
        'gate_spec_version': GATE_SPEC_VERSION,
    }
    return gate, excursions
SCALE_HEAD_WD = 1e-4
VEL_RMS_HARD = 10.0
VEL_RMS_SOFT = 5.0
ENERGY_ABS_BOUND = 1e9
BASELINE_WINDOW = 64
BASELINE_GROWTH_FACTOR = 1e4
STEP_JUMP_FACTOR = 100.0
RAW_GRAD_SOFT = 1e5
RAW_GRAD_EMERGENCY = 1e8
GRAD_GLOBAL_CLIP = 10.0
ROLLBACK_BUDGET = 3
ROLLBACK_WINDOW = 500
ROLLBACK_REPEAT_STEPS = 20
CKPT_EVERY = 100
GROWTH_WINDOW = 500
GROWTH_FRAC = 0.05
GROWTH_AFTER_STEP = 500
CLAMP_WINDOW = 100
CLAMP_ABORT_RATE = 0.8
STRIKE_LIMIT = 3

def zeropower_via_newtonschulz5(G, steps):
    assert G.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    if G.size(-2) > G.size(-1):
        X = X.mT
    return X

def muon_update(grad, momentum, beta=0.95, ns_steps=5, nesterov=True):
    momentum.lerp_(grad, 1 - beta)
    update = grad.lerp_(momentum, beta) if nesterov else momentum
    if update.ndim == 4:
        update = update.view(len(update), -1)
    update = zeropower_via_newtonschulz5(update, steps=ns_steps)
    update *= max(1, update.size(-2) / update.size(-1)) ** 0.5
    return update

class SingleDeviceMuon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, weight_decay=0, momentum=0.95):
        defaults = dict(lr=lr, weight_decay=weight_decay, momentum=momentum)
        super().__init__(params, defaults)
    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                state = self.state[p]
                if len(state) == 0:
                    state['momentum_buffer'] = torch.zeros_like(p)
                update = muon_update(p.grad, state['momentum_buffer'], beta=group['momentum'])
                p.mul_(1 - group['lr'] * group['weight_decay'])
                p.add_(update.reshape(p.shape), alpha=-group['lr'])
        return None

def cosine_lr(step, total):
    if total <= 1:
        return LR_LO
    return LR_LO + 0.5 * (LR_HI - LR_LO) * (1.0 + math.cos(math.pi * step / (total - 1)))

def horizon_window(step):
    unlocked = 1 + min(step // UNLOCK_EVERY, len(HORIZONS) - 1)
    return HORIZONS[max(0, unlocked - HORIZON_WINDOW):unlocked]

class Source:
    def __init__(self, path, base_config_path, device):
        self.path = Path(path)
        self.name = self.path.name
        self.device = device
        self.config = load_config(base_config_path)
        self.scene = Scene.from_dir(self.path, device)
        self.builder = ModelBuilder(
            self.scene.rest, self.scene.faces, pinned=self.scene.pin_mask,
            stitches=(self.scene.stitch_indices, self.scene.stitch_ratios))
        span = float(self.scene.times[-1] - self.scene.times[0])
        self.max_steps = max(int(math.floor(span / self.config.physics.dt + 1e-7)), 2)
    def build(self, rng):
        material = Material(
            density=rng.uniform(0.1, 1.0), tri_ke=rng.uniform(5.0, 25.0),
            tri_ka=rng.uniform(10.0, 50.0), edge_ke=rng.uniform(1e-6, 0.005),
            friction=rng.uniform(0.1, 1.5),
        )
        config = replace(self.config, material=material)
        model = self.builder.build(material, config.physics, filter_rings=config.solver.filter_rings)
        return config, model

class Instance:
    def __init__(self, idx, rng, sources, horizons, device):
        self.idx = idx
        self.rng = rng
        self.sources = sources
        self.horizons = horizons
        self.device = device
        self.solver = None
        self.strikes = 0
        self.quarantined = False
        self.reinits = 0
        self.reinit()
    def reinit(self):
        self.source = self.rng.choice(self.sources)
        self.horizon = self.rng.choice(self.horizons)
        self.budget = self.rng.choice([10, 20, 30])
        self.config, self.model = self.source.build(self.rng)
        solver_config = replace(
            self.config.solver, dat=False, cuda_graph=False, reuse_contacts=False,
            iterations=self.budget, initialization='adaptive',
        )
        self.config = replace(self.config, solver=solver_config)
        self.solver = None
        self.state = State(self.source.scene.positions.clone(), self.source.scene.velocity.clone())
        self.frame = 0
        self.iteration = 0
        self.numeric_failures = 0
        self.reinits += 1
        self.extent_bound = EXTENT_MULT * float(self.state.positions.abs().max())
        self.baseline_energies = []
        self.prev_energy = None
        self.frame_clamps = 0
    def attach(self, network):
        self.solver = Solver(self.model, network, self.source.scene.body_faces, config=self.config.solver)
    def control(self):
        dt = self.config.physics.dt
        scene = self.source.scene
        return Control(scene.body_at(self.frame * dt), scene.body_at((self.frame + 1) * dt))

def train(args):
    device = resolve_device()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    sources = [Source(p, args.base_config, device)
               for p in sorted(Path(args.pool).iterdir()) if (p / 'garment.npz').exists()]
    if not sources:
        raise SystemExit('no sources with garment.npz in pool')
    network = LearnedOptimizer(width=96, depth=1, initial_scale=1e-4, bounded_scale=BOUNDED_SCALE,
                               step_min=STEP_MIN, step_max=STEP_MAX).to(device)
    network.train()
    param_count = sum(p.numel() for p in network.parameters())
    scale_ids = {id(p) for p in network.scale_head.parameters()}
    matrix_params = [p for p in network.parameters() if p.ndim >= 2 and id(p) not in scale_ids]
    other_params = [p for p in network.parameters() if p.ndim < 2 and id(p) not in scale_ids]
    scale_matrix = [p for p in network.scale_head.parameters() if p.ndim >= 2]
    scale_other = [p for p in network.scale_head.parameters() if p.ndim < 2]
    muon = SingleDeviceMuon(matrix_params, lr=LR_HI)
    adamw = torch.optim.AdamW(other_params, lr=LR_HI)
    muon_scale = SingleDeviceMuon(scale_matrix, lr=LR_HI, weight_decay=SCALE_HEAD_WD)
    adamw_scale = torch.optim.AdamW(scale_other, lr=LR_HI, weight_decay=SCALE_HEAD_WD)
    instances = [Instance(i, rng, sources, horizon_window(0), device) for i in range(args.pool_size)]
    accum = [torch.zeros_like(p) for p in network.parameters()]
    records = []
    guard_log = open(args.guard_log, 'a') if args.guard_log else None
    counters = {'clamp_activations': 0, 'state_guard_skips': 0, 'gradient_skips': 0, 'gradient_soft_warnings': 0,
                'velocity_soft_warnings': 0, 'successful_steps': 0, 'reinits': 0,
                'quarantines': 0, 'clamp_activations': 0, 'controller_live_steps': 0,
                'sigmoid_saturation_steps': 0,
                'model_out_bound_activations': 0, 'model_faults': 0, 'rollbacks': 0,
                'grad_clips': 0}
    schedule_steps = args.schedule_steps if args.schedule_steps else args.steps
    def log_guard(evt):
        if guard_log is not None:
            guard_log.write(json.dumps(evt) + chr(10))
            guard_log.flush()
    def strike(inst, guard, extra):
        counters['state_guard_skips'] += 1
        log_guard(dict({'step': step, 'inst': inst.idx, 'guard': guard,
                        'source': inst.source.name, 'frame': inst.frame, 'iter': inst.iteration}, **extra))
        inst.strikes += 1
        if inst.strikes >= STRIKE_LIMIT:
            inst.quarantined = True
            counters['quarantines'] += 1
        inst.reinit()
        counters['reinits'] += 1
        inst_resets[inst.idx].append((step, 'strike'))
        inst_episodes[inst.idx].append((step, inst.source.name, inst.budget, inst.horizon))
    def take_snapshot():
        return ({k: v.detach().clone() for k, v in network.state_dict().items()},
                copy.deepcopy(muon.state_dict()), copy.deepcopy(adamw.state_dict()),
                copy.deepcopy(muon_scale.state_dict()), copy.deepcopy(adamw_scale.state_dict()))
    def restore_snapshot(snap):
        network.load_state_dict(snap[0])
        muon.load_state_dict(snap[1])
        adamw.load_state_dict(snap[2])
        muon_scale.load_state_dict(snap[3])
        adamw_scale.load_state_dict(snap[4])
    def params_finite():
        return all(bool(torch.isfinite(p.detach()).all()) for p in network.parameters())
    def opt_state_finite():
        for st in list(muon.state.values()) + list(adamw.state.values()) + list(muon_scale.state.values()) + list(adamw_scale.state.values()):
            if isinstance(st, torch.Tensor) and not bool(torch.isfinite(st).all()):
                return False
        return True
    snapshot = None
    fault_steps = []
    raw_max_hist = []
    step_clamp_prev = 0
    clamp_streak = 0
    clamp_window = []
    def save_ckpt(tag):
        torch.save({'network': {k: v.detach().cpu().clone() for k, v in network.state_dict().items()},
                    'step': step, 'counters': dict(counters), 'args': vars(args), 'tag': tag},
                   args.out + '.ckpt_' + tag + '.pt')
    clamp_step_hist = []
    ls_stored_hist = []
    ls_min_hist = []
    sat_hist = []
    sat_high_windows = 0
    clamp_high_windows = 0
    inst_series = {i: [] for i in range(args.pool_size)}
    inst_resets = {i: [] for i in range(args.pool_size)}
    inst_episodes = {i: [] for i in range(args.pool_size)}
    for inst in instances:
        inst_episodes[inst.idx].append((-1, inst.source.name, inst.budget, inst.horizon))
    max_grad_rms_seen = 0.0
    grad_rms_run = 0
    first_breach_step = None
    abort = None
    started = time.monotonic()
    for step in range(args.steps):
        lr = cosine_lr(step, schedule_steps)
        for group in muon.param_groups + adamw.param_groups + muon_scale.param_groups + adamw_scale.param_groups:
            group['lr'] = lr
        for a in accum:
            a.zero_()
        active = [i for i in instances if not i.quarantined]
        if not active:
            receipt = {'status': 'TRAIN_V2_FAIL_CLOSED_ALL_QUARANTINED', 'step': step,
                       'counters': counters}
            Path(args.receipt).write_text(json.dumps(receipt, indent=2))
            save_ckpt('abort')
            raise SystemExit(json.dumps(receipt))
        batch = rng.sample(active, min(args.batch, len(active)))
        losses = []
        used = 0
        grad_rms = None
        step_grad_rms_list = []
        step_raw_max = 0.0
        step_ctrl_gn = 0.0
        step_ls_max = None
        step_ls_min = None
        step_ls_stored_max = None
        step_clamped = False
        step_out_bound_fired = False
        model_fault = False
        for inst in batch:
            if inst.solver is None:
                inst.attach(network)
            state = inst.state
            if state.candidate is None:
                inst.solver.prepare(state, inst.control())
            inputs = inst.solver.network_inputs(state, state.candidate.detach())
            update, history = network(**inputs)
            upd = update[0]
            if not bool(torch.isfinite(upd).all()):
                model_fault = True
                log_guard({'step': step, 'inst': inst.idx, 'guard': 'nonfinite_update_global',
                           'source': inst.source.name})
                for p in network.parameters():
                    p.grad = None
                continue
            upd_max = float(upd.detach().abs().max())
            step_raw_max = max(step_raw_max, upd_max)
            try:
                ls_val = float(history.log_scale.detach().max())
            except Exception:
                ls_val = None
            if ls_val is not None:
                if ls_val >= LOG_SCALE_CAP - 1e-6:
                    counters['clamp_activations'] += 1
                step_ls_max = ls_val if step_ls_max is None else max(step_ls_max, ls_val)
                ls_min_val = float(history.log_scale.detach().min())
                step_ls_min = ls_min_val if step_ls_min is None else min(step_ls_min, ls_min_val)
            if upd_max > MODEL_OUT_BOUND:
                upd = upd * (MODEL_OUT_BOUND / (upd_max + 1e-12))
                counters['model_out_bound_activations'] += 1
                step_out_bound_fired = True
                log_guard({'step': step, 'inst': inst.idx, 'guard': 'model_out_bound',
                           'raw_max': upd_max, 'source': inst.source.name})
            bnd_max = float(upd.detach().abs().max())
            if bnd_max > CORRECTION_CAP:
                upd = upd * (CORRECTION_CAP / (bnd_max + 1e-12))
                counters['clamp_activations'] += 1
                inst.frame_clamps += 1
                step_clamped = True
                log_guard({'step': step, 'inst': inst.idx, 'guard': 'correction_clamp',
                           'raw_max': upd_max, 'bounded_max': bnd_max, 'source': inst.source.name})
            proposal = state.candidate.detach() + upd
            with torch.no_grad():
                value, terms = inst.solver.energy.evaluate(
                    proposal.detach(), state.inertial, state.positions,
                    state.body_contact, cloth_pairs=state.collision_snapshot.contacts)
                ext = float(proposal.detach().abs().max())
                vel_rms = float(state.velocity.pow(2).mean().sqrt()) if state.velocity is not None else 0.0
            fv = float(value)
            if math.isfinite(fv) and vel_rms > VEL_RMS_SOFT:
                counters['velocity_soft_warnings'] += 1
            guard_hit = None
            if not math.isfinite(fv):
                guard_hit = 'nonfinite_energy'
            elif ext > inst.extent_bound:
                guard_hit = 'extent_bound'
            elif vel_rms > VEL_RMS_HARD:
                guard_hit = 'velocity_hard'
            elif fv > ENERGY_ABS_BOUND:
                guard_hit = 'energy_abs_bound'
            elif len(inst.baseline_energies) >= 8 and fv > BASELINE_GROWTH_FACTOR * (sorted(inst.baseline_energies)[len(inst.baseline_energies)//2]):
                guard_hit = 'energy_growth_vs_clean_baseline'
            elif inst.prev_energy is not None and fv > STEP_JUMP_FACTOR * max(inst.prev_energy, 1.0):
                guard_hit = 'energy_step_jump'
            if guard_hit is not None:
                for p in network.parameters():
                    p.grad = None
                strike(inst, guard_hit, {'energy': fv, 'extent': ext, 'vel_rms': vel_rms,
                                          'prev_energy': inst.prev_energy,
                                          'baseline_median': sorted(inst.baseline_energies)[len(inst.baseline_energies)//2] if inst.baseline_energies else None})
                continue
            grad_at_proposal = inst.solver.energy.gradient(
                proposal.detach(), state.inertial, state.positions,
                state.body_contact, cloth_pairs=state.collision_snapshot.contacts)
            surrogate = (upd * grad_at_proposal).sum() / upd.shape[0]
            surrogate.backward()
            sq = 0.0
            for p in network.parameters():
                if p.grad is not None:
                    sq += float(p.grad.double().pow(2).sum())
            grad_rms = math.sqrt(sq + 1e-30)
            max_grad_rms_seen = max(max_grad_rms_seen, grad_rms)
            if not math.isfinite(grad_rms):
                model_fault = True
                log_guard({'step': step, 'inst': inst.idx, 'guard': 'nonfinite_grad_global',
                           'source': inst.source.name})
                for p in network.parameters():
                    p.grad = None
                continue
            step_grad_rms_list.append(grad_rms)
            if grad_rms > RAW_GRAD_EMERGENCY:
                for p in network.parameters():
                    p.grad = None
                counters['gradient_skips'] += 1
                log_guard({'step': step, 'inst': inst.idx, 'guard': 'raw_grad_emergency',
                           'raw_grad_rms': grad_rms, 'source': inst.source.name})
                inst.reinit()
                counters['reinits'] += 1
                inst_resets[inst.idx].append((step, 'grad_emergency'))
                inst_episodes[inst.idx].append((step, inst.source.name, inst.budget, inst.horizon))
                continue
            if grad_rms > RAW_GRAD_SOFT:
                counters['gradient_soft_warnings'] += 1
                log_guard({'step': step, 'inst': inst.idx, 'guard': 'raw_grad_soft',
                           'raw_grad_rms': grad_rms, 'source': inst.source.name})
            scale = 1.0 / grad_rms
            for a2, p in zip(accum, network.parameters()):
                if p.grad is not None:
                    a2.add_(p.grad, alpha=scale)
                p.grad = None
            losses.append(fv)
            inst_series[inst.idx].append((step, fv))
            if len(inst.baseline_energies) < BASELINE_WINDOW:
                inst.baseline_energies.append(fv)
            inst.prev_energy = fv
            used += 1
            with torch.no_grad():
                state.candidate = proposal.detach()
                state.history = History(history.last_gradient, history.last_update,
                                        history.log_scale.clamp(max=LOG_SCALE_CAP)).detach()
                ls_stored = float(state.history.log_scale.max())
                step_ls_stored_max = ls_stored if step_ls_stored_max is None else max(step_ls_stored_max, ls_stored)
                state.iteration += 1
                if state.iteration >= inst.budget:
                    inst.solver.finish(state)
                    inst.frame += 1
                    inst.frame_clamps = 0
                    inst_resets[inst.idx].append((step, 'frame'))
                    if inst.strikes > 0:
                        inst.strikes -= 1
                    if inst.frame >= inst.horizon:
                        inst.reinit()
                        counters['reinits'] += 1
                        inst_resets[inst.idx].append((step, 'reinit'))
                        inst_episodes[inst.idx].append((step, inst.source.name, inst.budget, inst.horizon))

        grad_norm_unclipped = None
        if used and not model_fault:
            grad_norm_unclipped = math.sqrt(sum(float(a2.double().pow(2).sum()) for a2 in accum))
            if not math.isfinite(grad_norm_unclipped):
                model_fault = True
                grad_norm_unclipped = None
        if not model_fault and step_raw_max > MODEL_FAULT_RAW_MAX:
            model_fault = True
        if abort is None and not model_fault and step_raw_max > HARD_RAW_MAX:
            abort = 'TRAIN_V2_FAIL_REV62_HARD_RAW_MAX'
        # rev62-gate-spec-v2 (Kimi nonce SZL-KIMI-LAP135-REV62-GRADGATE-RECAL): the single-step
        # grad_rms>5 veto is WITHDRAWN (step-0 firing = within-distribution false positive,
        # adjudicated GATE_SPEC_MISCALIBRATION / FALSE_POSITIVE_FAIL_CLOSED). Decision logic
        # lives in module-level rev62_grad_gate_step() so the synthetic tests run the EXACT
        # production code path. --shadow = shadow mode (logs would-fire via counters,
        # never stops) per the pre-live re-arm requirement of the ruling. CLI flag, not an
        # env var: the venv interpreter strips sys.environ entirely (estate secret hygiene,
        # measured live: hasattr(sys, 'environ') is False before any import).
        if abort is None:
            g_abort, grad_rms_run, first_breach_step = rev62_grad_gate_step(
                step, grad_rms, used, model_fault, grad_rms_run, first_breach_step,
                counters, getattr(args, 'shadow', False))
            abort = g_abort
        if not model_fault and not (params_finite() and opt_state_finite()):
            model_fault = True
        if model_fault:
            counters['model_faults'] += 1
            for p in network.parameters():
                p.grad = None
            for a2 in accum:
                a2.zero_()
            if snapshot is not None:
                restore_snapshot(snapshot)
                counters['rollbacks'] += 1
            fault_steps.append(step)
            log_guard({'step': step, 'guard': 'model_fault', 'raw_max': step_raw_max,
                       'grad_norm_unclipped': grad_norm_unclipped,
                       'rollbacks': counters['rollbacks']})
            recent = [s for s in fault_steps if step - s < ROLLBACK_WINDOW]
            repeat_after_third = (len(recent) >= ROLLBACK_BUDGET and len(recent) >= 2
                                  and step - recent[-2] <= ROLLBACK_REPEAT_STEPS)
            if len(recent) > ROLLBACK_BUDGET or repeat_after_third:
                abort = 'TRAIN_V2_FAIL_MODEL_FAULT_ROLLBACK_EXHAUSTED'
        else:
            if used:
                if grad_norm_unclipped is not None and grad_norm_unclipped > GRAD_GLOBAL_CLIP:
                    scl = GRAD_GLOBAL_CLIP / (grad_norm_unclipped + 1e-30)
                    for a2 in accum:
                        a2.mul_(scl)
                    counters['grad_clips'] += 1
                for p, a2 in zip(network.parameters(), accum):
                    p.grad = a2 / used
                ctrl_sq = 0.0
                for p in network.scale_head.parameters():
                    if p.grad is not None:
                        ctrl_sq += float(p.grad.double().pow(2).sum())
                step_ctrl_gn = math.sqrt(ctrl_sq + 1e-30)
                if step_ctrl_gn > 0.0:
                    counters['controller_live_steps'] += 1
                muon.step()
                adamw.step()
                muon_scale.step()
                adamw_scale.step()
                counters['successful_steps'] += 1
            if step % CKPT_EVERY == 0:
                snapshot = take_snapshot()
        param_sq = 0.0
        for p in network.parameters():
            param_sq += float(p.detach().double().pow(2).sum())
        param_rms = math.sqrt(param_sq / max(param_count, 1))
        raw_max_hist.append(step_raw_max)
        clamp_step_hist.append(step_clamped)
        ls_stored_hist.append(step_ls_stored_max if step_ls_stored_max is not None else -99.0)
        ls_min_hist.append(step_ls_min if step_ls_min is not None else 0.0)
        if abort is None and step >= GROWTH_AFTER_STEP and len(raw_max_hist) >= GROWTH_WINDOW:
            w = raw_max_hist[-GROWTH_WINDOW:]
            if (sum(1 for r in w if r > MODEL_OUT_BOUND) / len(w)) > GROWTH_FRAC:
                abort = 'TRAIN_V2_FAIL_PERSISTENT_OUTPUT_GROWTH'
        if abort is None and step >= GROWTH_AFTER_STEP and len(clamp_step_hist) >= CLAMP_WINDOW:
            cw = clamp_step_hist[-CLAMP_WINDOW:]
            rate = sum(cw) / len(cw)
            if rate >= CLAMP_ABORT_RATE:
                clamp_high_windows += 1
            else:
                clamp_high_windows = 0
            if clamp_high_windows >= 2 and max(raw_max_hist[-CLAMP_WINDOW:]) > MODEL_OUT_BOUND:
                abort = 'TRAIN_V2_FAIL_CLAMP_SATURATION'
        if abort is None and BOUNDED_SCALE:
            if step_ls_max is not None and step_ls_max > LOG_STEP_MAX + 1e-4:
                abort = 'TRAIN_V2_FAIL_BOUNDED_MAPPING_INVARIANT'
            if abort is None and step_ls_min is not None and step_ls_min < LOG_STEP_MIN - 1e-4:
                abort = 'TRAIN_V2_FAIL_BOUNDED_MAPPING_INVARIANT'
            if abort is None and step_out_bound_fired and not model_fault:
                abort = 'TRAIN_V2_FAIL_BOUNDED_MAPPING_INVARIANT'
        if abort is None and BOUNDED_SCALE and step >= GROWTH_AFTER_STEP:
            sat = ((step_ls_max is not None and step_ls_max > SIG_SAT_HI)
                   or (step_ls_min is not None and step_ls_min < SIG_SAT_LO))
            if sat:
                counters['sigmoid_saturation_steps'] += 1
            sat_hist.append(sat)
            if len(sat_hist) >= CLAMP_WINDOW:
                sw = sat_hist[-CLAMP_WINDOW:]
                if (sum(sw) / len(sw)) >= 0.5:
                    sat_high_windows += 1
                else:
                    sat_high_windows = 0
                if sat_high_windows >= 2:
                    abort = 'TRAIN_V2_FAIL_CONTROLLER_SATURATION_DEAD_GRADIENT'
        if abort is not None:
            receipt = {'status': abort, 'step': step, 'counters': counters,
                       'raw_max_last': step_raw_max, 'schedule_steps': schedule_steps,
                       'gate_spec_version': GATE_SPEC_VERSION, 'grad_rms_last': grad_rms,
                       'grad_rms_run': grad_rms_run, 'first_breach_step': first_breach_step}
            Path(args.receipt).write_text(json.dumps(receipt, indent=2))
            save_ckpt('abort')
            raise SystemExit(json.dumps(receipt))
        horizons = horizon_window(step + 1)
        for inst in instances:
            inst.horizons = horizons
        step_clamp_active = counters['clamp_activations'] > step_clamp_prev
        step_clamp_prev = counters['clamp_activations']
        clamp_streak = clamp_streak + 1 if step_clamp_active else 0
        clamp_window.append(1 if step_clamp_active else 0)
        if len(clamp_window) > 1000:
            clamp_window.pop(0)
        if clamp_streak > 100 or (len(clamp_window) >= 1000 and sum(clamp_window) > 10):
            receipt = {'status': 'TRAIN_V2_FAIL_REV63_CLAMP_STORM', 'step': step, 'counters': counters,
                       'clamp_streak': clamp_streak, 'clamp_window_sum': sum(clamp_window),
                       'schedule_steps': schedule_steps, 'gate_spec_version': GATE_SPEC_VERSION}
            Path(args.receipt).write_text(json.dumps(receipt, indent=2))
            save_ckpt('abort')
            raise SystemExit(json.dumps(receipt))
        records.append({'step': step, 'lr': lr, 'used': used,
                        'loss_mean': (sum(losses) / len(losses)) if losses else None,
                        'grad_rms': grad_rms,
                        'grad_rms_batch_med': sorted(step_grad_rms_list)[len(step_grad_rms_list) // 2] if step_grad_rms_list else None,
                        'grad_rms_batch_max': max(step_grad_rms_list) if step_grad_rms_list else None,
                        'grad_rms_run': grad_rms_run, 'grad_gate_active': step > GRAD_GATE_AFTER_STEP,
                        'raw_max': step_raw_max, 'ls_max': step_ls_max, 'ls_min': step_ls_min,
                        'ls_cap_max': step_ls_stored_max, 'ctrl_gn': step_ctrl_gn,
                        'grad_norm_unclipped': grad_norm_unclipped,
                        'param_rms': param_rms,
                        'clamped': step_clamped, 'fault': model_fault, 'clamp_active': step_clamp_active,
                        'guard_skips': counters['state_guard_skips'],
                        'grad_skips': counters['gradient_skips'],
                        'quarantined': sum(1 for i in instances if i.quarantined)})
        if step % args.log_every == 0 or step == args.steps - 1:
            print(json.dumps(records[-1]), flush=True)
        if step % 5000 == 4999:
            save_ckpt('p' + str((step // 5000) % 3))
    seconds = time.monotonic() - started
    final_state = {k: v.detach().cpu().clone() for k, v in network.state_dict().items()}
    torch.save({'network': final_state,
                'bounded_scale': bool(network.bounded_scale),
                'config': {'network': {'width': 96, 'depth': 1, 'initial_scale': 1e-4,
                                       'bounded_scale': bool(network.bounded_scale),
                                       'step_min': STEP_MIN, 'step_max': STEP_MAX}},
                'records': records, 'counters': counters, 'args': vars(args)}, args.out)
    finite = all(r['loss_mean'] is not None and math.isfinite(r['loss_mean']) for r in records if r['used'])
    def med(xs):
        s = sorted(x for x in xs if x is not None)
        n = len(s)
        if n == 0:
            return None
        return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    last500 = raw_max_hist[-500:]
    early_raw = raw_max_hist[501:1001]
    early_loss = [r['loss_mean'] for r in records[501:1001]]
    last_loss = [r['loss_mean'] for r in records[-500:]]
    early_gn = [r['grad_norm_unclipped'] for r in records[501:1001]]
    last_gn = [r['grad_norm_unclipped'] for r in records[-500:]]
    sorted_last500 = sorted(last500)
    p99_last500 = sorted_last500[int(0.99 * len(sorted_last500))] if sorted_last500 else None
    stats = {
        'raw_max_max': max(raw_max_hist) if raw_max_hist else None,
        'raw_max_median_501_1000': med(early_raw),
        'raw_max_median_last500': med(last500),
        'raw_max_p99_last500': p99_last500,
        'raw_max_frac_gt_0p5_last500': (sum(1 for r in last500 if r > MODEL_OUT_BOUND) / len(last500)) if last500 else None,
        'clamp_step_rate_last1000': (sum(clamp_step_hist[-1000:]) / min(1000, len(clamp_step_hist))) if clamp_step_hist else None,
        'loss_median_501_1000': med(early_loss),
        'loss_median_last500': med(last_loss),
        'grad_norm_median_501_1000': med(early_gn),
        'grad_norm_median_last500': med(last_gn),
        'ctrl_gn_median_last500': med([r['ctrl_gn'] for r in records[-500:]]),
    }
    loss_spikes_3x = 0
    prev_losses = []
    for r in records:
        if (not r['used']) or r['loss_mean'] is None:
            prev_losses.append(None)
            continue
        if len(prev_losses) >= 20:
            window = [x for x in prev_losses[-100:] if x is not None]
            if window:
                wmed = sorted(window)[len(window) // 2]
                if r['loss_mean'] > 3.0 * max(wmed, 1e-12):
                    loss_spikes_3x += 1
        prev_losses.append(r['loss_mean'])
    rev62_gate, rev62_excursions = compute_rev62_gate(
        inst_series, inst_resets, raw_max_hist,
        [r['loss_mean'] for r in records if r['used'] and r['loss_mean'] is not None],
        loss_spikes_3x, max_grad_rms_seen)
    gn_all = [r['grad_norm_unclipped'] for r in records if r['grad_norm_unclipped'] is not None]
    gn_sorted = sorted(gn_all)
    gn_p99 = gn_sorted[int(0.99 * len(gn_sorted))] if gn_sorted else None
    kimi_pass = {
        'completed_all_steps': counters['successful_steps'] == args.steps,
        'loss_finite_everywhere': finite,
        'zero_quarantines': counters['quarantines'] == 0,
        'zero_model_faults': counters['model_faults'] == 0,
        'zero_rollbacks': counters['rollbacks'] == 0,
        'zero_state_guard_skips': counters['state_guard_skips'] == 0,
        'raw_max_never_above_10m': (max(raw_max_hist) <= MODEL_FAULT_RAW_MAX) if raw_max_hist else False,
        'raw_max_within_step_max_every_step': (max(raw_max_hist) <= MODEL_OUT_BOUND + 1e-6) if raw_max_hist else False,
        'model_out_bound_activations_zero': counters['model_out_bound_activations'] == 0,
        'ls_bounds_hold_every_step': (bool(ls_min_hist) and max(ls_stored_hist) <= LOG_STEP_MAX + 1e-4
                                      and min(ls_min_hist) >= LOG_STEP_MIN - 1e-4),
        'controller_grad_live_gt_95pct_steps': (counters['controller_live_steps'] / max(args.steps, 1)) > 0.95,
        'grad_clip_rate_below_1pct': (counters['grad_clips'] / max(args.steps, 1)) < 0.01,
        'grad_norm_p99_below_10': (gn_p99 is not None and gn_p99 < GRAD_GLOBAL_CLIP),
        'no_exponential_raw_max_growth': (stats['raw_max_median_last500'] is not None
                                          and stats['raw_max_median_501_1000'] is not None
                                          and stats['raw_max_median_last500'] <= 2.0 * max(stats['raw_max_median_501_1000'], 1e-12)),
        'loss_improves_1000_to_5000': (stats['loss_median_last500'] is not None
                                       and stats['loss_median_501_1000'] is not None
                                       and stats['loss_median_last500'] < stats['loss_median_501_1000']),
        'rev62_excursion_recovery_bound_met': rev62_gate['recovery_bound_met'],
        'rev622_z_result_pass': rev62_gate['z_result'] == 'PASS',
        'rev62_hard_raw_max_within_0p1': rev62_gate['hard_raw_max_within_0p1'],
        'rev62_grad_rms_persistence_ok': grad_rms_run < GRAD_RMS_K,
        'rev62_no_rising_1000_rolling_median': rev62_gate['no_rising_1000_rolling_median'],
    }
    receipt = {
        'lap': 'lap135-v2-state-guards-rev62', 'trainer': 'train_nedo_v2.py rev6.2.2 (Kimi nonces SZL-KIMI-LAP135-REV61-ADJUDICATION + KIMI-REV62-RULING-20261210-2f8e94b6 + SZL-KIMI-LAP135-REV62-GRADGATE-RECAL + SZL-KIMI-LAP135-REV63-RECONCILIATION)',
        'bounded_scale': bool(network.bounded_scale), 'step_min': STEP_MIN, 'step_max': STEP_MAX,
        'sigmoid_saturation_steps': counters['sigmoid_saturation_steps'],
        'sigmoid_sat_frac_last1000': (sum(sat_hist[-1000:]) / min(1000, len(sat_hist))) if sat_hist else None,
        'controller_live_steps': counters['controller_live_steps'],
        'loss_spikes_gt_3x_median': loss_spikes_3x,
        'rev62_gate': rev62_gate,
        'rev6_notes': ('bounded mapping: log_scale = log(STEP_MIN) + sigmoid(RAW scale_head output) * '
            'log(STEP_MAX/STEP_MIN), memoryless per iteration; sigmoid input is the raw scale_head output so '
            'the full [log(1e-4), log(0.5)] range is reachable (the squashed controller would compress it); '
            'initial scale ceiling sigmoid(log(3.0))-mapped ~0.0596 m, updates start at exactly 0 via '
            'zero-init direction head; clamp_activations (0.1 m sim cap) telemetry-only, the exactly-zero '
            'clamp criterion maps to model_out_bound_activations (0.5 m bound clamp).'),
        'param_count': param_count,
        'normalization_invariant_inspection': ('network output = exp(log_scale)*tanh(direction); log_scale is an '
            'accumulated controller (history.log_scale + controller per iteration, clamp_min -20, clamp_max log(CORRECTION_CAP) per R23 persistent accumulator bound, Kimi nonce SZL-KIMI-LAP139-R23-ACCUMULATOR-FIX-20261221); '
            'free_rms unit-RMS normalization applies to INPUT features only, not the final output; raw_max measures '
            'the true final per-iteration correction. Rev3 raw_max 209.7 m is consistent with the code; the explosion '
            'mechanism is the unbounded log_scale accumulator.'),
        'guards': {'extent_mult': EXTENT_MULT, 'correction_cap': CORRECTION_CAP,
                   'model_out_bound': MODEL_OUT_BOUND, 'model_fault_raw_max': MODEL_FAULT_RAW_MAX,
                   'vel_rms_hard': VEL_RMS_HARD, 'vel_rms_soft': VEL_RMS_SOFT,
                   'energy_abs_bound': ENERGY_ABS_BOUND, 'baseline_window': BASELINE_WINDOW,
                   'baseline_growth_factor': BASELINE_GROWTH_FACTOR, 'step_jump_factor': STEP_JUMP_FACTOR,
                   'raw_grad_soft': RAW_GRAD_SOFT, 'raw_grad_emergency': RAW_GRAD_EMERGENCY,
                   'grad_global_clip': GRAD_GLOBAL_CLIP, 'log_scale_cap': LOG_SCALE_CAP,
                   'scale_head_wd': SCALE_HEAD_WD, 'rollback_budget': ROLLBACK_BUDGET,
                   'rollback_window': ROLLBACK_WINDOW, 'ckpt_every': CKPT_EVERY,
                   'growth_frac': GROWTH_FRAC, 'clamp_abort_rate': CLAMP_ABORT_RATE,
                   'clamp_rate_instance_strike': 'REMOVED per Kimi rank3 (telemetry only)',
                   'strike_limit': STRIKE_LIMIT},
        'counters': counters,
        'stats': stats,
        'kimi_pass_criteria': kimi_pass,
        'kimi_pass_all': all(kimi_pass.values()),
        'numeric_failures': sum(i.numeric_failures for i in instances),
        'seconds': round(seconds, 3), 'loss_finite': finite,
        'first_loss': next((r['loss_mean'] for r in records if r['used']), None),
        'last_loss': next((r['loss_mean'] for r in reversed(records) if r['used']), None),
        'steps': args.steps, 'schedule_steps': schedule_steps,
        'status': 'TRAIN_V2_OK' if finite else 'TRAIN_V2_FAIL',
    }
    _series_out = getattr(args, 'series_out', None)
    if _series_out:
        Path(_series_out).write_text(json.dumps(
            {'series': {str(k): v for k, v in inst_series.items()},
             'resets': {str(k): v for k, v in inst_resets.items()},
             'episodes': {str(k): v for k, v in inst_episodes.items()}}))
    Path(args.receipt).write_text(json.dumps(receipt, indent=2))
    print('TRAIN_V2_REV62_DONE ' + json.dumps(receipt), flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pool', required=True)
    parser.add_argument('--base-config', default=str(REPO / 'config.yaml'))
    parser.add_argument('--steps', type=int, default=500000)
    parser.add_argument('--schedule-steps', type=int, default=None,
                        help='LR schedule length (production prefix gate: 500000 while training 5000)')
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--pool-size', type=int, default=12)
    parser.add_argument('--seed', type=int, default=20261208)
    parser.add_argument('--log-every', type=int, default=1000)
    parser.add_argument('--guard-log', default=None)
    parser.add_argument('--out', required=True)
    parser.add_argument('--receipt', required=True)
    parser.add_argument('--shadow', action='store_true',
                        help='rev62 gate shadow mode: log would-fire marks, never stop (Kimi SZL-KIMI-LAP135-REV62-GRADGATE-RECAL pre-live re-arm requirement)')
    parser.add_argument('--series-out', default=None,
                        help='rev6.2 fire-chain condition (i): per-instance loss series + reset timestamps for exclusion validation')
    train(parser.parse_args())
