#!/bin/bash
cd /home/ubuntu/szl_nedo
PY=/home/ubuntu/szl_nedo/venv/bin/python
L=analysis/lap139r10_chain.log
echo "R10B_CONT_START $(date -u)" >> $L
while pgrep -f 'train_nedo_v2_te[l]' > /dev/null; do sleep 20; done
echo "R10B_CANARY_WAIT_DONE $(date -u)" >> $L
HC=$($PY analysis/lap139r6_runcheck.py analysis/lap139r10_canary_diverse_receipt.json)
echo "R10B_CANARY_HEALTH=$HC $(date -u)" >> $L
if [ "$HC" != "YES" ]; then echo "R10B_STOPS_CANARY_HEALTH_FAIL_CLOSED $(date -u)" >> $L; exit 1; fi
$PY r69_windows.py >> $L 2>&1
WP=$?
echo "R10B_WINDOWED_SCORING_EXIT=$WP $(date -u)" >> $L
if [ "$WP" -ne 0 ]; then echo "R10B_STOPS_WINDOWED_CAPS_FAIL_CLOSED $(date -u)" >> $L; exit 1; fi
echo "R10B_E5_EVAL_START $(date -u)" >> $L
$PY analysis/lap139r6_eval.py --ckpt nedo_v2_canary_diverse_lap139r10.pt --out analysis/lap139r10_canary_diverse_eval.json > analysis/lap139r10_canary_diverse_eval_run.log 2>&1
echo "R10B_E5_EVAL_EXIT=$? $(date -u)" >> $L
EV=$($PY analysis/lap139r6_evalcheck.py analysis/lap139r10_canary_diverse_eval.json analysis/lap139r10_canary_diverse_eval_verdict.json)
echo "R10B_E5_EVAL_CHECK: $EV $(date -u)" >> $L
case "$EV" in *VERDICT* YES*) ;; *) echo "R10B_STOPS_EVAL_FAIL_CLOSED $(date -u)" >> $L; exit 1;; esac
echo "R10B_STAGE_F_FIRE_WINDOW_WAIT $(date -u)" >> $L
sleep 60
F=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
U=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
echo "R10B_STAGE_F_GPU F=$F U=$U $(date -u)" >> $L
if [ "$F" -lt 40960 ] || [ "$U" -gt 5 ]; then echo "R10B_STOPS_FIRE_GATE_FAIL_CLOSED $(date -u)" >> $L; exit 1; fi
nohup $PY train_nedo_v2_tel.py --pool pool_500k --steps 500000 --schedule-steps 500000 --seed 88021 --batch 8 --pool-size 12 --out nedo_v2_500k_run1.pt --receipt train_500k_v2_receipt.json --series-out analysis/lap139r6_500k_series.json --guard-log analysis/lap139r6_500k_guard.log > train_500k_v2.log 2>&1 &
TRAIN_PID=$!
echo "R10B_STAGE_F_FIRE_500K_V2_LAUNCHED PID=$TRAIN_PID $(date -u)" >> $L
$PY analysis/lap139r6_fire_receipt.py $TRAIN_PID >> $L 2>&1
nohup bash lap139r6_postfire.sh $TRAIN_PID > /dev/null 2>&1 &
echo "R10B_FIRE_HANDED_OFF $(date -u)" >> $L