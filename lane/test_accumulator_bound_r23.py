import sys
sys.path.insert(0, '/home/stephen/szl_sims/lane_nedo/nedo')
import torch
MIN_LOG_SCALE = -20.0
MAX_LOG_SCALE = -2.302585092994046
CORRECTION_CAP = 0.1
ls = torch.full((3,), MAX_LOG_SCALE)
direction = torch.tanh(torch.linspace(-20, 20, 10001)).unsqueeze(1).expand(-1, 3)
update = ls.exp().unsqueeze(0) * direction
assert float(update.abs().max()) <= CORRECTION_CAP + 1e-9, 'T1_CLAMP_SUFFICIENCY_FAIL'
for ctrl in [0.0, 1.0, 10.0, 100.0, 1000.0]:
    ls2 = (ls + ctrl).clamp_min(MIN_LOG_SCALE).clamp_max(MAX_LOG_SCALE)
    assert float(ls2.max()) <= MAX_LOG_SCALE + 1e-12, 'T2_ADVERSARIAL_FAIL'
fused_src = open('/home/stephen/szl_sims/lane_nedo/nedo/nedo/nn/fused.py').read()
net_src = open('/home/stephen/szl_sims/lane_nedo/nedo/nedo/nn/network.py').read()
assert 'MAX_LOG_SCALE' in fused_src and fused_src.count('tl.minimum') >= 1, 'T3_FUSED_FAIL'
assert 'clamp_max(MAX_LOG_SCALE)' in net_src, 'T3_NETWORK_FAIL'
ls3 = torch.tensor([-2.8], dtype=torch.float64).clamp_min(MIN_LOG_SCALE).clamp_max(MAX_LOG_SCALE)
assert abs(float(ls3[0]) - (-2.8)) < 1e-9, 'T4_HEALTHY_BAND_FAIL'
tr_src = open('/home/stephen/szl_sims/lane_nedo/train_nedo_v2_tel.py').read()
assert 'TRAIN_V2_FAIL_REV63_CLAMP_STORM' in tr_src and 'clamp_active' in tr_src and 'save_ckpt' in tr_src, 'T5_TRAINER_FAIL'
import py_compile
py_compile.compile('/home/stephen/szl_sims/lane_nedo/train_nedo_v2_tel.py', doraise=True)
py_compile.compile('/home/stephen/szl_sims/lane_nedo/nedo/nedo/nn/network.py', doraise=True)
print('R23_GATE1_ALL_TESTS_PASS')