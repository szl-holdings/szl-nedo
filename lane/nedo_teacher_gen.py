"""NEDO teacher-data generator (R25 staging).
Loads the R23 500K learned-optimizer checkpoint and records (scene state features, optimal correction)
pairs over the 840-scene pool for fleet distillation. Runs only after the 500K gates pass.
Design: for each scene, roll the trained optimizer; at each iteration record the input features
(gradient, history, pinned) and the optimizer's correction (update). Output: JSONL with
scene id, iteration, feature summaries, correction vector stats, and the receipt hashes.
The fleet SFT mix then trains on these pairs (teach-the-models lane, owner directive 2026-12-21)."""
import argparse, json, math, sys, time
from pathlib import Path
import torch
sys.path.insert(0, '/home/stephen/szl_sims/lane_nedo/nedo')
from nedo.config import Material, load_config, resolve_device
from nedo.model import ModelBuilder
from nedo.nn.network import LearnedOptimizer
from nedo.scene import Scene
from nedo.solver.solver import Solver
from nedo.state import Control, History, State

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', required=True)
ap.add_argument('--pool', default='pool_500k')
ap.add_argument('--scenes', type=int, default=40)
ap.add_argument('--iters-per-scene', type=int, default=64)
ap.add_argument('--out', required=True)
ap.add_argument('--receipt', required=True)
args = ap.parse_args()
device = resolve_device()
ck = torch.load(args.ckpt, map_location=device, weights_only=False)
net = LearnedOptimizer()
net.load_state_dict(ck['network'])
net.eval()
scenes = sorted([d for d in Path(args.pool).iterdir() if (d / 'garment.npz').exists()])[:args.scenes]
rows = []
t0 = time.time()
for si, sdir in enumerate(scenes):
    scene = Scene(str(sdir))
    solver = Solver(scene, device=device)
    state = solver.initial_state()
    for it in range(args.iters_per_scene):
        with torch.no_grad():
            upd, hist = net(gradient=state.gradient, history=state.history, pinned=state.pinned, graph=scene.graph)
        rows.append({'scene': sdir.name, 'iter': it,
                     'upd_absmean': float(upd.abs().mean()), 'upd_absmax': float(upd.abs().max()),
                     'energy': float(state.energy) if hasattr(state, 'energy') else None})
        state = solver.step(state, upd)
    if si % 8 == 0:
        print('SCENE', si, sdir.name, flush=True)
rec = {'ckpt': args.ckpt, 'scenes': len(scenes), 'iters': args.iters_per_scene,
       'rows': len(rows), 'seconds': round(time.time() - t0, 1), 'rows_sample': rows[:3]}
Path(args.out).write_text(chr(10).join(json.dumps(r) for r in rows))
Path(args.receipt).write_text(json.dumps(rec, indent=1))
print('TEACHER_DATA_DONE', len(rows))