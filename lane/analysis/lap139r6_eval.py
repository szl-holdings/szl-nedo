'''LAP139-NEDO-R6 eval: verbatim lap134 15-scene protocol (2 held-out + 13 in-sample families, h128, budget 20,
full trivial baselines), with the lap134 writer bug fixed: results.append({'meta': ...}) on a dict would crash
before write_text; here results['meta'] = {...}. Protocol otherwise byte-faithful to eval_rollout2_lap134.py.'''
import argparse, json, math, random, sys, time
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
from nedo.state import Control, State

def rollout(scene, builder, network, base_config, seed, horizon, budget, device, variant):
    rng = random.Random(seed)
    material = Material(density=rng.uniform(0.1,1.0), tri_ke=rng.uniform(5.0,25.0),
                        tri_ka=rng.uniform(10.0,50.0), edge_ke=rng.uniform(1e-6,0.005),
                        friction=rng.uniform(0.1,1.5))
    config = replace(base_config, material=material)
    model = builder.build(material, config.physics, filter_rings=config.solver.filter_rings)
    solver_config = replace(config.solver, dat=False, cuda_graph=False, reuse_contacts=False,
                            iterations=budget, initialization='adaptive')
    config = replace(config, solver=solver_config)
    solver = Solver(model, network, scene.body_faces, config=config.solver)
    state = State(scene.positions.clone(), scene.velocity.clone())
    dt = config.physics.dt
    frames = []
    fail_step = None
    for frame in range(horizon):
        control = Control(scene.body_at(frame*dt), scene.body_at((frame+1)*dt))
        with torch.no_grad():
            solver.prepare(state, control)
            if variant == 'frozen':
                state.candidate = state.positions.clone()
            try:
                contacts = int(state.collision_snapshot.contacts.vertex_ids.shape[0]) if state.collision_snapshot is not None else 0
            except Exception:
                contacts = -1
            cloth_pairs = state.collision_snapshot.contacts if state.collision_snapshot is not None else None
            energies = []
            for it in range(budget):
                if variant in ('trained', 'untrained'):
                    inputs = solver.network_inputs(state, state.candidate.detach())
                    update, _ = network(**inputs)
                    proposal = state.candidate.detach() + update[0]
                else:
                    proposal = state.candidate.detach()
                value, terms = solver.energy.evaluate(
                    proposal.detach(), state.inertial, state.positions,
                    state.body_contact, cloth_pairs=cloth_pairs)
                energies.append(float(value))
                state.candidate = proposal.detach()
            solver.finish(state)
        pos = state.positions
        vel = state.velocity
        extent = float(pos.abs().max())
        vrms = float(vel.pow(2).mean().sqrt())
        disp = float((pos - scene.positions).norm(dim=-1).mean())
        finite = math.isfinite(extent) and math.isfinite(vrms) and all(math.isfinite(e) for e in energies)
        frames.append({'frame': frame, 'energy_final': energies[-1] if energies else None,
                        'contacts': contacts, 'extent': extent, 'vel_rms': vrms,
                        'mean_disp': disp, 'finite': finite})
        if not finite or extent > 1e4:
            fail_step = frame
            break
    nh = max(1, len(frames) - len(frames)//2)
    return {'frames': frames, 'fail_step': fail_step,
            'final_energy': frames[-1]['energy_final'] if frames else None,
            'max_extent': max((f['extent'] for f in frames), default=None),
            'final_vel_rms': frames[-1]['vel_rms'] if frames else None,
            'final_contacts': frames[-1]['contacts'] if frames else None,
            'mean_energy_last_half': sum(f['energy_final'] or 0.0 for f in frames[len(frames)//2:])/nh if frames else None,
            'frames_completed': len(frames)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--base-config', default=str(REPO / 'config.yaml'))
    ap.add_argument('--horizon', type=int, default=128)
    ap.add_argument('--budget', type=int, default=20)
    ap.add_argument('--seed', type=int, default=47)
    args = ap.parse_args()
    device = resolve_device()
    base_config = load_config(args.base_config)
    ck = torch.load(args.ckpt, map_location='cpu')
    ck_bounded = bool(ck.get('bounded_scale', False))
    trained = LearnedOptimizer(width=96, depth=1, initial_scale=1e-4, bounded_scale=ck_bounded).to(device)
    trained.load_state_dict(ck['network'])
    trained.eval()
    untrained = LearnedOptimizer(width=96, depth=1, initial_scale=1e-4, bounded_scale=ck_bounded).to(device)
    untrained.eval()
    lane = Path('/home/stephen/szl_sims/lane_nedo')
    scenes = []
    for s in ['exec4_skirt', 'exec4_skirt_attached']:
        scenes.append((str(lane / 'scenes' / s), 'held_out'))
    import collections
    pool = sorted((lane / 'pool_500k').iterdir())
    fams = collections.OrderedDict()
    for p in pool:
        fam = p.name.split('__')[0]
        fams.setdefault(fam, p)
    for fam, p in fams.items():
        scenes.append((str(p), 'in_sample'))
    results = {'ckpt': args.ckpt, 'utc': time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()),
               'horizon': args.horizon, 'seed': args.seed, 'budget': args.budget, 'runs': []}
    for spath, split in scenes:
        scene = Scene.from_dir(Path(spath), device)
        builder = ModelBuilder(scene.rest, scene.faces, pinned=scene.pin_mask,
                               stitches=(scene.stitch_indices, scene.stitch_ratios))
        for variant, net in [('trained', trained), ('untrained', untrained), ('zero', untrained), ('frozen', untrained)]:
            t0 = time.time()
            r = rollout(scene, builder, net, base_config, args.seed, args.horizon, args.budget, device, variant)
            r.update({'scene': Path(spath).name, 'split': split, 'variant': variant,
                      'seconds': round(time.time()-t0, 2)})
            results['runs'].append(r)
            print(json.dumps({k: r[k] for k in ['scene','split','variant','frames_completed','fail_step','final_energy','mean_energy_last_half','max_extent','final_vel_rms','seconds']}), flush=True)
    results['meta'] = {'ckpt_bounded_scale': ck_bounded, 'eval': 'lap139r6 (lap134 protocol, writer bug fixed)', 'note': 'lap134 results.append-on-dict bug fixed to results[meta]; protocol otherwise identical'}
    Path(args.out).write_text(json.dumps(results, indent=1))
    print('EVAL_R6_DONE', args.out)

if __name__ == '__main__':
    main()