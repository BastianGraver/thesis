#!/usr/bin/env bash
# Question generation with open models, part 3 (decisions-log 2026-11-17): pplx (v1.1, 14c9d901) on the 60 bake-off
# answers with each open model's DFM charter questions (review.py --model), same class map as 13 Oct. First a
# regression: 5 answers with the 13 Oct questions ("dfm") must reproduce data/scores/jev-pplx-v1.1-20261013.jsonl
# within 0.001, otherwise the run stops. One B200; needs the question files in the clone (commit before the job).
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

echo "[$(date -u +%T)] regression: 5 bake-off answers, 13 Oct questions"
cd $C
$DEC $V/jev_judge.py --backend pplx --model $M --model-revision $REV --doc dfm --limit 5 --setting jev-pplx-v1.1 --out $S/jev-pplx-v1.1-m-regress.jsonl > /work/m-regress.log 2>&1
$DEC -c "
import json, sys
key = lambda r: (r['rec_arm'], r['prompt_id'], r['turn_index'], r['trajectory'])
old = {key(r): r['reward_expected'] for r in map(json.loads, open(sys.argv[1]))}
new = [json.loads(x) for x in open(sys.argv[2])]
d = [abs(r['reward_expected'] - old[key(r)]) for r in new]
print(f'  {len(d)} answers, max diff {max(d):.6f}')
sys.exit(0 if len(d) == 5 and max(d) <= 0.001 else 1)
" $S/jev-pplx-v1.1-20261013.jsonl $S/jev-pplx-v1.1-m-regress.jsonl

for doc in dfm-dsv41flash dfm-glm-5.3; do
  echo "[$(date -u +%T)] $doc: 60 bake-off answers"
  $DEC $V/jev_judge.py --backend pplx --model $M --model-revision $REV --doc $doc --setting jev-pplx-v1.1-$doc --out $S/jev-pplx-v1.1-$doc.jsonl > /work/m-$doc.log 2>&1
  $DEC -c "import json, sys; rs = [json.loads(x) for x in open(sys.argv[1])]; print(f'  {len(rs)} answers, states', {s: sum(r[\"state\"] == s for r in rs) for s in {r[\"state\"] for r in rs}})" $S/jev-pplx-v1.1-$doc.jsonl
done
echo "[$(date -u +%T)] all done: download data/scores/jev-pplx-v1.1-m-regress.jsonl, jev-pplx-v1.1-dfm-dsv41flash.jsonl, jev-pplx-v1.1-dfm-glm-5.3.jsonl and /work/m-*.log"
