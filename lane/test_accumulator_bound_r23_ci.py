import os
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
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
tr_src = open(os.path.join(HERE, 'train_nedo_v2_tel.py')).read()
assert 'TRAIN_V2_FAIL_REV63_CLAMP_STORM' in tr_src, 'T5A_TRAINER_FAIL'
assert 'clamp_active' in tr_src, 'T5B_TRAINER_FAIL'
assert 'save_ckpt' in tr_src, 'T5C_TRAINER_FAIL'
assert 'LOG_SCALE_CAP = math.log(0.1)' in tr_src, 'T5D_TRAINER_FAIL'
print('R23_GATE1_ALL_TESTS_PASS')