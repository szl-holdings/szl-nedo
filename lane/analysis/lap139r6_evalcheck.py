#!/usr/bin/env python3
import json, sys
d = json.load(open(sys.argv[1]))
runs = d['runs']
by_scene = {}
for r in runs:
    by_scene.setdefault(r['scene'], {})[r['variant']] = r
wins = 0; fails = 0; details = []
for scene, v in sorted(by_scene.items()):
    t = v.get('trained'); u = v.get('untrained')
    if not t or not u: continue
    win = (t['fail_step'] is None) and (t['final_energy'] is not None) and (u['final_energy'] is not None) and (t['final_energy'] < u['final_energy'])
    if t['fail_step'] is not None: fails += 1
    if win: wins += 1
    details.append({'scene': scene, 'trained_beats_untrained': win, 'trained_fail_step': t['fail_step'], 'trained_final_energy': t['final_energy'], 'untrained_final_energy': u['final_energy']})
n = len(details)
verdict = 'YES' if (wins >= 10 and fails == 0) else 'NO'
out = {'wins': wins, 'n_scenes': n, 'trained_fail_steps': fails, 'gate': 'trained beats untrained on >= 10 of 15 scenes AND zero trained fail steps (pre-fire sanity; full adjudication on the 500K output)', 'verdict': verdict, 'details': details}
json.dump(out, open(sys.argv[2], 'w'), indent=1)
print('WINS', wins, 'OF', n, 'FAILS', fails, 'VERDICT', verdict)
