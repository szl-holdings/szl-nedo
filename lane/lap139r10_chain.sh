#!/bin/bash
# LAP139-NEDO-R10 chain v4: owner-adjudicated release (caps v3, amplitude advisory)
# -> re-score recorded cohort -> A-lane -> canary -> eval -> staged 500K v2 fire (40960 gate).
cd /home/stephen/szl_sims/lane_nedo
PY=/home/stephen/szl_sims/lane_nedo/venv/bin/python
L=analysis/lap139r10_chain.log
echo "R10_CHAIN_START $(date -u)" >> $L

wait_window() {
  local NEED=$1 N=$2 IV=$3 MAXU=${4:-101}
  while true; do
    if pgrep -f 'train_nedo_v2_tel' > /dev/null; then echo "WINDOW_HOLD_NEDO_PROC $(date -u)" >> $L; sleep $IV; continue; fi
    local PASS=1 F=0 U=100
    for i in $(seq 1 $N); do
      F=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
      U=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
      if [ "$F" -lt "$NEED" ] || [ "$U" -gt "$MAXU" ]; then PASS=0; fi
      if [ $i -lt $N ]; then sleep $IV; fi
    done
    if [ "$PASS" -eq 1 ]; then echo "WINDOW_CLEAR NEED=$NEED F=$F U=$U $(date -u)" >> $L; return 0; fi
    echo "WINDOW_BUSY NEED=$NEED F=$F U=$U $(date -u)" >> $L
    sleep $IV
  done
}
cappass() { $PY -c "import json,sys; d=json.load(open(sys.argv[1])); v=d.get('cap_verdict',{}); print('YES' if v.get('run_pass') else 'NO')" "$1"; }

# STAGE B: caps v3 freeze
$PY analysis/lap139r10_caps.py > analysis/lap139r10_caps_stdout.log 2>&1
if [ $? -ne 0 ]; then echo "CHAIN_STOPS_CAPS_FAIL_CLOSED $(date -u)" >> $L; exit 1; fi
echo "STAGE_B_CAPS_V3_FROZEN $(date -u)" >> $L

# STAGE C: re-score the RECORDED cohort (88031/88032/88033) under caps v3 — no re-runs
COHORT_PASS=1
for SEED in 88031 88032 88033; do
  $PY analysis/rev7_gate_v2.py --run analysis/lap139r7_cohort_seed${SEED}_series.json --caps analysis/lap139r10_caps_OWNER_ADJUDICATED_v3.json --out analysis/lap139r10_cohort_seed${SEED}_gate_v3.json > analysis/lap139r10_cohort_seed${SEED}_gate_v3.log 2>&1
  HC=$($PY analysis/lap139r6_runcheck.py analysis/lap139r7_cohort_seed${SEED}_receipt.json)
  RP=$(cappass analysis/lap139r10_cohort_seed${SEED}_gate_v3.json)
  echo "COHORT_V3_SEED_${SEED}_HEALTH=$HC CAP_RUN_PASS=$RP $(date -u)" >> $L
  if [ "$HC" != "YES" ] || [ "$RP" != "YES" ]; then COHORT_PASS=0; fi
done
echo "STAGE_C_COHORT_V3_PASS=$COHORT_PASS $(date -u)" >> $L
$PY -c "import json,time; json.dump({'status':'COHORT_PASS_V3' if $COHORT_PASS==1 else 'COHORT_FAIL_V3','utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'seeds':[88031,88032,88033],'basis':'recorded runs re-scored under owner-adjudicated caps v3 (amplitude advisory); receipts unchanged','criteria':'per seed: trainer health AND 4-cap run_pass; release=AND'}, open('analysis/lap139r10_cohort_verdict.json','w'), indent=1)"
if [ "$COHORT_PASS" -ne 1 ]; then echo "CHAIN_STOPS_COHORT_FAIL_CLOSED $(date -u)" >> $L; exit 1; fi

# STAGE E1: live dry-run
if [ -f analysis/lap139r6_dryrun_receipt.json ] && [ "$($PY analysis/lap139r6_runcheck.py analysis/lap139r6_dryrun_receipt.json 2>/dev/null)" = "YES" ]; then
  echo "STAGE_E1_DRYRUN_ALREADY_PASS_SKIP $(date -u)" >> $L
else
  wait_window 16384 3 30
  echo "STAGE_E1_DRYRUN_START $(date -u)" >> $L
  $PY train_nedo_v2_tel.py --pool pool_dryrun --steps 5000 --schedule-steps 500000 --seed 88011 --out nedo_v2_dryrun_lap139r6.pt --receipt analysis/lap139r6_dryrun_receipt.json --series-out analysis/lap139r6_dryrun_series.json --guard-log analysis/lap139r6_dryrun_guard.log > analysis/lap139r6_dryrun_run.log 2>&1
  echo "STAGE_E1_DRYRUN_EXIT=$? $(date -u)" >> $L
  HC=$($PY analysis/lap139r6_runcheck.py analysis/lap139r6_dryrun_receipt.json)
  if [ "$HC" != "YES" ]; then echo "CHAIN_STOPS_DRYRUN_FAIL_CLOSED $(date -u)" >> $L; exit 1; fi
fi

# STAGE E2: compressed stress
if [ -f analysis/lap139r6_stress_receipt.json ] && [ "$($PY analysis/lap139r6_runcheck.py analysis/lap139r6_stress_receipt.json 2>/dev/null)" = "YES" ]; then
  echo "STAGE_E2_STRESS_ALREADY_PASS_SKIP $(date -u)" >> $L
else
  wait_window 16384 3 30
  $PY train_nedo_v2_tel.py --pool pool_dryrun --steps 5000 --schedule-steps 5000 --seed 88012 --out nedo_v2_stress_lap139r6.pt --receipt analysis/lap139r6_stress_receipt.json --series-out analysis/lap139r6_stress_series.json --guard-log analysis/lap139r6_stress_guard.log > analysis/lap139r6_stress_run.log 2>&1
  echo "STAGE_E2_STRESS_EXIT=$? $(date -u)" >> $L
  HC=$($PY analysis/lap139r6_runcheck.py analysis/lap139r6_stress_receipt.json)
  if [ "$HC" != "YES" ]; then echo "CHAIN_STOPS_STRESS_FAIL_CLOSED $(date -u)" >> $L; exit 1; fi
fi

# STAGE E3: fault-injection battery
if [ -f analysis/lap139r6_fault_ok.txt ]; then
  echo "STAGE_E3_FAULT_ALREADY_PASS_SKIP $(date -u)" >> $L
else
  wait_window 16384 3 30
  $PY test_fault_injection_rev4.py > analysis/lap139r6_fault_injection.log 2>&1
  FI=$?
  echo "STAGE_E3_FAULT_INJECTION_EXIT=$FI $(date -u)" >> $L
  if [ "$FI" -ne 0 ]; then echo "CHAIN_STOPS_FAULT_INJECTION_FAIL_CLOSED $(date -u)" >> $L; exit 1; fi
  echo OK > analysis/lap139r6_fault_ok.txt
fi

# STAGE E4: 20k canary (caps v3)
wait_window 16384 3 30
echo "STAGE_E4_CANARY_START $(date -u)" >> $L
$PY train_nedo_v2_tel.py --pool pool_dryrun --steps 20000 --schedule-steps 500000 --seed 88013 --out nedo_v2_canary_lap139r6.pt --receipt analysis/lap139r6_canary_receipt.json --series-out analysis/lap139r6_canary_series.json --guard-log analysis/lap139r6_canary_guard.log > analysis/lap139r6_canary_run.log 2>&1
echo "STAGE_E4_CANARY_EXIT=$? $(date -u)" >> $L
HC=$($PY analysis/lap139r6_runcheck.py analysis/lap139r6_canary_receipt.json)
$PY analysis/rev7_gate_v2.py --run analysis/lap139r6_canary_series.json --caps analysis/lap139r10_caps_OWNER_ADJUDICATED_v3.json --out analysis/lap139r10_canary_gate_v3.json > analysis/lap139r10_canary_gate_v3.log 2>&1
RP=$(cappass analysis/lap139r10_canary_gate_v3.json)
echo "STAGE_E4_CANARY_HEALTH=$HC CAP_RUN_PASS=$RP $(date -u)" >> $L
if [ "$HC" != "YES" ] || [ "$RP" != "YES" ]; then echo "CHAIN_STOPS_CANARY_FAIL_CLOSED $(date -u)" >> $L; exit 1; fi

# STAGE E5: held-out eval
wait_window 16384 3 30
echo "STAGE_E5_EVAL_START $(date -u)" >> $L
$PY analysis/lap139r6_eval.py --ckpt nedo_v2_canary_lap139r6.pt --out analysis/lap139r6_canary_eval.json > analysis/lap139r6_canary_eval_run.log 2>&1
echo "STAGE_E5_EVAL_EXIT=$? $(date -u)" >> $L
EV=$($PY analysis/lap139r6_evalcheck.py analysis/lap139r6_canary_eval.json analysis/lap139r6_canary_eval_verdict.json)
echo "STAGE_E5_EVAL_CHECK: $EV $(date -u)" >> $L
case "$EV" in *VERDICT\ YES*) ;; *) echo "CHAIN_STOPS_EVAL_FAIL_CLOSED $(date -u)" >> $L; exit 1;; esac

# STAGE F: STAGED 500K V2 FIRE (owner-priority 40960 gate)
echo "STAGE_F_FIRE_WINDOW_WAIT $(date -u)" >> $L
wait_window 40960 3 60 5
echo "STAGE_F_FIRE_GATES_CLEAR $(date -u)" >> $L
nohup $PY train_nedo_v2_tel.py --pool pool_500k --steps 500000 --schedule-steps 500000 --seed 88021 --batch 8 --pool-size 12 --out nedo_v2_500k_run1.pt --receipt train_500k_v2_receipt.json --series-out analysis/lap139r6_500k_series.json --guard-log analysis/lap139r6_500k_guard.log > train_500k_v2.log 2>&1 &
TRAIN_PID=$!
echo "STAGE_F_FIRE_500K_V2_LAUNCHED PID=$TRAIN_PID $(date -u)" >> $L
$PY analysis/lap139r6_fire_receipt.py $TRAIN_PID >> $L 2>&1
nohup bash lap139r6_postfire.sh $TRAIN_PID > /dev/null 2>&1 &
echo "R10_CHAIN_FIRE_HANDED_OFF $(date -u)" >> $L
