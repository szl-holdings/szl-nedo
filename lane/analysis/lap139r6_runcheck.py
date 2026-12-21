#!/usr/bin/env python3
import json, sys
d = json.load(open(sys.argv[1]))
c = d.get('counters', {})
ok = (d.get('status') == 'TRAIN_V2_OK'
      and d.get('loss_finite') is True
      and d.get('numeric_failures', 1) == 0
      and c.get('quarantines', 1) == 0
      and c.get('model_faults', 1) == 0
      and c.get('rollbacks', 1) == 0)
print('YES' if ok else 'NO')
