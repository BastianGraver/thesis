#!/usr/bin/env bash
# Question generation with open models, part 3 (decisions-log 2026-11-17): pplx (v1.1, 14c9d901) on the 60 bake-off
# answers with each open model's DFM charter questions (review.py --model), same class map as 13 Oct. First all 60 with
# ODIN-2's questions ("dfm") on this GPU, checked against data/scores/jev-pplx-v1.1-20261013.jsonl with the amended
# rule of the per-question run (other GPU type: |mean diff| <= 0.002, mean |diff| <= 0.005, max <= 0.02), so the three
# question sets are compared on one GPU type; otherwise the run stops. One B200; needs the question files in the clone.
#   nohup env PYTHONUNBUFFERED=1 bash b200-m-bakeoff.sh > /work/m-bakeoff.log 2>&1 &
set -euo pipefail
DEC=/work/thesis_work/venv-decider/bin/python
C=/work/code
V=$C/experiments/v3-judge
M=/work/thesis_work/models/pplx-decider-v1.1-27b
REV=14c9d90137962d300f3de95633f7b6535e80c5ce
S=$C/data/scores
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0

echo "[$(date -u +%T)] preflight"
ls $M/config.json $C/experiments/meta-prompt/questions/dfm-charter-dsv41flash.json $C/experiments/meta-prompt/questions/dfm-charter-glm-5.3.json $S/jev-pplx-v1.1-20261013.jsonl > /dev/null
echo "code $(git -C $C rev-parse --short HEAD) | UCloud job ${UCLOUD_JOB_ID:-unknown} | $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
cd $C

echo "[$(date -u +%T)] ODIN-2's questions on this GPU: 60 bake-off answers, checked against 13 Oct"
$DEC $V/jev_judge.py --backend pplx --model $M --model-revision $REV --doc dfm --setting jev-pplx-v1.1 --out $S/jev-pplx-v1.1-dfm-b200.jsonl > /work/m-dfm.log 2>&1
$DEC -c "
import json, statistics as st, sys
key = lambda r: (r['rec_arm'], r['prompt_id'], r['turn_index'], r['trajectory'])
old = {key(r): r['reward_expected'] for r in map(json.loads, open(sys.argv[1]))}
new = [json.loads(x) for x in open(sys.argv[2])]
if len(new) != 60 or {key(r) for r in new} != set(old) or any((r['reward_expected'] is None) != (old[key(r)] is None) for r in new):
    sys.exit('  not the same 60 answers scored')
d = [r['reward_expected'] - old[key(r)] for r in new if r['reward_expected'] is not None]
m, ma, mx = st.mean(d), st.mean(map(abs, d)), max(map(abs, d))
print(f'  {len(d)} compared: mean {m:+.6f}, mean abs {ma:.6f}, max {mx:.6f}')
sys.exit(0 if abs(m) <= 0.002 and ma <= 0.005 and mx <= 0.02 else 1)
" $S/jev-pplx-v1.1-20261013.jsonl $S/jev-pplx-v1.1-dfm-b200.jsonl

for doc in dfm-dsv41flash dfm-glm-5.3; do
  echo "[$(date -u +%T)] $doc: 60 bake-off answers"
  $DEC $V/jev_judge.py --backend pplx --model $M --model-revision $REV --doc $doc --setting jev-pplx-v1.1-$doc --out $S/jev-pplx-v1.1-$doc.jsonl > /work/m-$doc.log 2>&1
  $DEC -c "import json, sys; rs = [json.loads(x) for x in open(sys.argv[1])]; print(f'  {len(rs)} answers, states', {s: sum(r[\"state\"] == s for r in rs) for s in {r[\"state\"] for r in rs}})" $S/jev-pplx-v1.1-$doc.jsonl
done
echo "[$(date -u +%T)] all done: download data/scores/jev-pplx-v1.1-dfm-b200.jsonl, jev-pplx-v1.1-dfm-dsv41flash.jsonl, jev-pplx-v1.1-dfm-glm-5.3.jsonl and /work/m-*.log"
