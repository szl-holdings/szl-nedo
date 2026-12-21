#!/usr/bin/env python3
"""rev7 gate v2.1 -- LAP135 nedo v2, FULLY OPERATIONAL ADVISORY GATE (2026-12-12).
v2.1 fixes vs v2 (found by self-audit before publish): (1) reset exclusion and spike
positions are STEP-indexed everywhere (v2 compared sample positions against step
numbers on real runs with ~33 pct missing steps -> under-exclusion + a synchrony-null
artifact); (2) envelopes report PER-KIND separability (pooled envelopes misread drift
statistics: log_slope separates drift from healthy per-kind); (3) detrended CUSUM
demoted to telemetry-only (healthy synthetic max 9931: defective on this harness).
Two objects, non-compensating, conjunctive per seed (owner-adopted D-A):
  OBJECT I: worst-stream MAX reset-free excursion z (MAD-normalized, floored) + exceedance count.
  OBJECT B: level (MAD-normalized batch excess) + DRIFT (log_slope + late/early ratio).
HARNESS GAP DISCLOSED: the canary suite has NO batch-level pathology class (all batch
level values are 0.0 in all 96 runs); batch-level power is UNTESTED on canaries.
NO CAP IS SET ANYWHERE IN THIS FILE. Envelopes are EXPLORATORY measured ranges, not
thresholds. Caps are OWNER_TO_SET per SZL-KIMI-LAP135-REV7-SPEC-REVISION.
Honesty limit: the synthetic healthy null is provisional; the drift statistic's null
must be finalized on healthy REAL runs (measured real-run log slopes -2.4e-5..-1.1e-4
sit OUTSIDE the synthetic healthy range -2.3e-4..-3.4e-4)."""
import json, math, random, statistics, sys, bisect, argparse
from pathlib import Path

A = Path('/home/stephen/szl_sims/lane_nedo/analysis')
sys.path.insert(0, str(A))
from rev7_gate_v1 import gen_canary
import rev7_cap_coherence_check as coh

WIN = 200; WARM = 50; SPIKE_X = 3.0; Z_GATE = 6.0; RESET_EXCLUDE = 6
MAD_FLOOR = 1e-9
CORRECTED_LABELS = {'mild_spikes': 1}
KINDS = ['healthy', 'healthy_heavy_tail', 'healthy_reset_dense', 'mild_spikes',
         'spike_storm', 'drift', 'catastrophic', 'subtle']
AMPLITUDE_KINDS = ['mild_spikes', 'subtle', 'catastrophic', 'spike_storm']
DRIFT_KINDS = ['drift']

def med(xs):
    s = sorted(xs); n = len(s)
    return s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])

def b_spike_steps(steps, vals):
    out = []
    for i in range(len(vals)):
        if i < WARM: continue
        w = vals[max(0, i - WIN):i]
        if vals[i] > SPIKE_X * med(w): out.append(steps[i])
    return out

def excursions(steps, vals, excl_steps):
    out = []; kept = []
    for i in range(len(vals)):
        if steps[i] in excl_steps: continue
        if len(kept) >= 25:
            w = kept[-WIN:]
            m = med(w)
            mad = max(1.4826 * med([abs(x - m) for x in w]), MAD_FLOOR)
            z = (vals[i] - m) / mad
            if z > Z_GATE: out.append((steps[i], z))
        kept.append(vals[i])
    return out

def rolling_med(vals, win):
    out = []; buf = []
    for i, x in enumerate(vals):
        if buf: out.append(med(buf))
        else: out.append(None)
        bisect.insort(buf, x)
        if len(buf) > win: buf.pop(bisect.bisect_left(buf, vals[i - win]))
    return out

def log_slope(vals, warmup=50):
    xs = [math.log(max(v, 1e-12)) for v in vals[warmup:]]
    n = len(xs)
    if n < 100: return None
    mx = (n - 1) / 2.0; my = sum(xs) / n
    sxx = sum((i - mx) ** 2 for i in range(n))
    sxy = sum((i - mx) * (xs[i] - my) for i in range(n))
    return sxy / sxx

def late_early_ratio(vals):
    if len(vals) < 2000: return None
    return med(vals[-1000:]) / max(med(vals[1000:2000]), 1e-12)

def detrended_cusum(vals, win=500, k=0.5):
    if len(vals) < win + 200: return None
    bl = rolling_med(vals, win)
    res = [vals[i] - bl[i] for i in range(win, len(vals)) if bl[i] is not None]
    if len(res) < 100: return None
    base = res[:max(100, len(res) // 5)]
    m = med(base)
    sd = max(1.4826 * med([abs(x - m) for x in base]), MAD_FLOOR)
    s = peak = 0.0
    for x in res:
        s = max(0.0, s + (x - m) / sd - k)
        peak = max(peak, s)
    return peak

def batch_excess_norm(vals):
    steps = list(range(len(vals)))
    sp = b_spike_steps(steps, vals)
    if not sp: return 0.0, 0
    bl = rolling_med(vals, WIN)
    base_all = [v for v in vals[WARM:] if v > 0]
    m = med(base_all) if base_all else 1.0
    mad = max(1.4826 * med([abs(x - m) for x in base_all]), MAD_FLOOR) if base_all else MAD_FLOOR
    worst = 0.0
    for i in sp:
        b = bl[i] if bl[i] is not None else m
        worst = max(worst, (vals[i] - b) / mad)
    return worst, len(sp)

def synchrony_ge3(per_inst_steps, n_steps, trials=500):
    cnt = {}
    for ss in per_inst_steps:
        for s in ss: cnt[s] = cnt.get(s, 0) + 1
    ge3 = sum(1 for v in cnt.values() if v >= 3)
    rng = random.Random(20261212)
    pool = list(range(n_steps))
    vals = []
    for _ in range(trials):
        c = {}
        for ss in per_inst_steps:
            for s in rng.sample(pool, len(ss)): c[s] = c.get(s, 0) + 1
        vals.append(sum(1 for v in c.values() if v >= 3))
    mu = sum(vals) / len(vals)
    sd = (statistics.pstdev(vals) or 1e-9)
    return {'ge3': ge3, 'null_mean': round(mu, 2), 'z': round((ge3 - mu) / sd, 2)}

def attribution_density(spike_steps, reset_steps, n_steps, trials=300):
    rs = sorted(set(reset_steps))
    if not spike_steps or not rs: return None
    def near(t, d=2):
        j = bisect.bisect_left(rs, t - d)
        return j < len(rs) and rs[j] <= t + d
    n = len(spike_steps)
    obs = sum(1 for t in spike_steps if near(t))
    rng = random.Random(7)
    ge = 0; null_sum = 0.0
    for _ in range(trials):
        sim = sum(1 for _ in range(n) if near(rng.randrange(n_steps)))
        null_sum += sim / n
        if sim >= obs: ge += 1
    A0 = null_sum / trials
    return {'A': round(obs / n, 4), 'A0': round(A0, 4),
            'normalized_excess': round((obs / n - A0) / max(1 - A0, 1e-9), 4),
            'p': round((1 + ge) / (trials + 1), 4)}

def score_streams(inst_vals, inst_steps, inst_resets, batch_vals, n_steps):
    S = {}
    per_maxz = []; per_cnt = []; per_bspk = []; per_inst_steps = []
    same_attr = []
    for vals, sts, rst in zip(inst_vals, inst_steps, inst_resets):
        excl = set()
        for r in rst:
            for kk in range(RESET_EXCLUDE): excl.add(r + kk)
        ex = excursions(sts, vals, excl)
        per_maxz.append(max((z for _, z in ex), default=0.0))
        per_cnt.append(len(ex))
        bs = b_spike_steps(sts, vals)
        per_bspk.append(len(bs))
        per_inst_steps.append(bs)
        a = attribution_density(bs, rst, n_steps)
        if a: same_attr.append(a)
    S['instance'] = {
        'worst_stream_max_z': round(max(per_maxz), 2),
        'per_stream_max_z': [round(z, 2) for z in per_maxz],
        'total_exceedances_z_gt_6': sum(per_cnt),
        'per_stream_exceedances': per_cnt,
        'b_spike_counts': per_bspk,
        'attribution_same_inst': same_attr,
    }
    worst_attr = None
    if same_attr:
        worst_attr = min(a['normalized_excess'] for a in same_attr)
    S['instance']['worst_attribution_normalized_excess'] = worst_attr
    lvl, nspk = batch_excess_norm(batch_vals)
    ls = log_slope(batch_vals)
    S['batch'] = {
        'level_max_excess_mad': round(lvl, 2),
        'b_spike_count': nspk,
        'b_spike_fraction': round(nspk / max(len(batch_vals), 1), 5),
        'log_slope': None if ls is None else round(ls, 8),
        'late_early_ratio': None if late_early_ratio(batch_vals) is None else round(late_early_ratio(batch_vals), 4),
        'detrended_cusum_peak_telemetry_only': None if detrended_cusum(batch_vals) is None else round(detrended_cusum(batch_vals), 2),
    }
    S['synchrony_telemetry'] = synchrony_ge3(per_inst_steps, n_steps)
    return S

def score_canary(run):
    n = len(run['batch'])
    inst_vals = run['instances']
    inst_steps = [list(range(n)) for _ in inst_vals]
    inst_resets = [run['resets'] for _ in inst_vals]
    S = score_streams(inst_vals, inst_steps, inst_resets, run['batch'], n)
    S['kind'] = run['kind']
    S['label_corrected'] = CORRECTED_LABELS.get(run['kind'], run['label'])
    return S

def score_series_file(path):
    d = json.load(open(path))
    series = {int(k): v for k, v in d['series'].items()}
    resets = {int(k): [s for s, t in v] for k, v in d['resets'].items()} if 'resets' in d else {}
    insts = sorted(series.keys())
    steps_all = sorted(set(p[0] for i in insts for p in series[i]))
    idx = {i: {p[0]: j for j, p in enumerate(series[i])} for i in insts}
    bmean = []
    for s in steps_all:
        vals = [series[i][idx[i][s]][1] for i in insts if s in idx[i]]
        bmean.append(sum(vals) / len(vals))
    inst_vals = [[p[1] for p in series[i]] for i in insts]
    inst_steps = [[p[0] for p in series[i]] for i in insts]
    inst_resets = [sorted(resets.get(i, [])) for i in insts]
    S = score_streams(inst_vals, inst_steps, inst_resets, bmean, len(steps_all))
    S['source'] = str(path)
    S['episodes_present'] = 'episodes' in d
    return S

ENVELOPE_STATS = [('instance', 'worst_stream_max_z', AMPLITUDE_KINDS),
                  ('instance', 'total_exceedances_z_gt_6', AMPLITUDE_KINDS),
                  ('batch', 'level_max_excess_mad', []),
                  ('batch', 'log_slope', DRIFT_KINDS),
                  ('batch', 'late_early_ratio', DRIFT_KINDS)]

def validate(reps=12):
    cal = []; val = []
    for kind in KINDS:
        for r in range(reps):
            S = score_canary(gen_canary(kind, 900000 + r))
            S['rep'] = r
            (cal if r < reps // 2 else val).append(S)
    out = {'mode': 'validate_v2_1', 'split': 'calibration reps 0-%d, validation reps %d-%d' % (reps // 2 - 1, reps // 2, reps - 1),
           'corrected_labels': CORRECTED_LABELS,
           'harness_gap': 'no batch-level pathology canary exists; batch level power UNTESTED (all 96 batch level values are 0.0)',
           'envelopes_exploratory_not_caps': {}}
    for obj, st, targets in ENVELOPE_STATS:
        hn = sorted(s[obj][st] for s in cal if s['label_corrected'] == 0 and s[obj][st] is not None)
        if not hn: continue
        env = {'healthy_cal_min': round(hn[0], 6), 'healthy_cal_max': round(hn[-1], 6), 'per_target_kind': {}}
        thr = hn[-1]
        vn = [s for s in val if s['label_corrected'] == 0]
        env['heldout_FPR_at_healthy_max'] = round(sum(1 for s in vn if s[obj][st] is not None and s[obj][st] > thr) / max(len(vn), 1), 4)
        for kind in targets:
            hp = sorted(s[obj][st] for s in cal if s['kind'] == kind and s[obj][st] is not None)
            if not hp: continue
            vk = [s for s in val if s['kind'] == kind]
            tpr = sum(1 for s in vk if s[obj][st] is not None and s[obj][st] > thr) / max(len(vk), 1)
            env['per_target_kind'][kind] = {'cal_min': round(hp[0], 6), 'cal_med': round(hp[len(hp) // 2], 6), 'cal_max': round(hp[-1], 6),
                                            'separable_from_healthy': hn[-1] < hp[0], 'heldout_TPR_at_healthy_max': round(tpr, 4)}
        out['envelopes_exploratory_not_caps'][obj + '.' + st] = env
    out['calibration_rows'] = cal
    out['validation_rows'] = val
    return out

def cap_mode(caps, S):
    chk = coh.run(caps)
    I = S['instance']; B = S['batch']
    inst_pass = True; batch_pass = True; detail = {}
    if 'A_abs_cap' in caps:
        detail['worst_stream_max_z'] = {'value': I['worst_stream_max_z'], 'cap': caps['A_abs_cap'],
                                        'pass': I['worst_stream_max_z'] <= caps['A_abs_cap']}
        inst_pass = inst_pass and detail['worst_stream_max_z']['pass']
    if 'inst_exceedance_cap' in caps:
        detail['total_exceedances'] = {'value': I['total_exceedances_z_gt_6'], 'cap': caps['inst_exceedance_cap'],
                                       'pass': I['total_exceedances_z_gt_6'] <= caps['inst_exceedance_cap']}
        inst_pass = inst_pass and detail['total_exceedances']['pass']
    if 'batch_level_cap' in caps:
        detail['batch_level'] = {'value': B['level_max_excess_mad'], 'cap': caps['batch_level_cap'],
                                 'pass': B['level_max_excess_mad'] <= caps['batch_level_cap']}
        batch_pass = batch_pass and detail['batch_level']['pass']
    for st, capname in [('log_slope', 'drift_log_slope_cap'), ('late_early_ratio', 'drift_late_early_cap')]:
        if capname in caps and B[st] is not None:
            detail[st] = {'value': B[st], 'cap': caps[capname], 'pass': B[st] <= caps[capname]}
            batch_pass = batch_pass and detail[st]['pass']
    return {'coherence': chk, 'instance_pass': inst_pass, 'batch_pass': batch_pass,
            'run_pass': inst_pass and batch_pass and chk['overall'] == 'COHERENT', 'detail': detail}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--validate', action='store_true')
    ap.add_argument('--reps', type=int, default=12)
    ap.add_argument('--run', default=None)
    ap.add_argument('--caps', default=None)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    if a.validate:
        res = validate(a.reps)
        print('VALIDATE_DONE cal', len(res['calibration_rows']), 'val', len(res['validation_rows']))
        for k, v in res['envelopes_exploratory_not_caps'].items():
            print('ENV', k, json.dumps(v))
        if a.out:
            json.dump(res, open(a.out, 'w'), indent=1)
            print('WROTE', a.out)
    elif a.run:
        S = score_series_file(a.run)
        print('RUN_SCORED', a.run)
        print('instance_worst_max_z', S['instance']['worst_stream_max_z'],
              'exceedances', S['instance']['total_exceedances_z_gt_6'])
        print('batch_level', S['batch']['level_max_excess_mad'], 'log_slope', S['batch']['log_slope'],
              'late_early', S['batch']['late_early_ratio'])
        print('synchrony', json.dumps(S['synchrony_telemetry']))
        if a.caps:
            caps = json.load(open(a.caps))
            verdict = cap_mode(caps, S)
            print('CAP_MODE', json.dumps({'instance_pass': verdict['instance_pass'],
                                           'batch_pass': verdict['batch_pass'],
                                           'run_pass': verdict['run_pass'],
                                           'coherence': verdict['coherence']['overall']}))
            S['cap_verdict'] = verdict
        if a.out:
            json.dump(S, open(a.out, 'w'), indent=1)
            print('WROTE', a.out)
    else:
        print('nothing to do: use --validate or --run <series.json>')

if __name__ == '__main__':
    main()
