# Per-question breakdown

Which DFM charter questions does a model's held-out gain fall on? The stored held-out answers of the 19 panel models
(both sets) are scored again by pplx, unchanged, keeping each question's probabilities; the gain against base is then
read per question group, article and question. Question, groups, predictions and reading rules: decisions-log
2026-11-17 ("Per-question breakdown: pre-registered before any per-question score").

- `question-groups.json`: the 77 "dfm-scen" questions (plus the general checks C2, C3) grouped by what a "yes"
  requires (helpfulness, adds content, restraint, refusal, stance; 16 borderline questions reported separately).
  Fixed before any per-question score.
- `b200-pplx-verdicts-20261117.sh`: the UCloud run (one B200): `smoke` scores base on our 40, `all` the 38 files.
  Each file's totals must match the stored rewards within 0.001, or the run stops. Output `data/per-question/pplx/`.
- `per_question.py`: the readout, `data/per-question/readout-pplx.json`. Counts and means only.

```bash
PYTHONPATH=. python experiments/per-question/per_question.py --selftest
PYTHONPATH=. python experiments/per-question/per_question.py
```

On UCloud (from `/work/code/experiments/per-question/`, after `bash /work/thesis_work/ucloud-init.sh`):

```bash
nohup env PYTHONUNBUFFERED=1 bash b200-pplx-verdicts-20261117.sh smoke > /work/pq-smoke.log 2>&1 &
nohup env PYTHONUNBUFFERED=1 bash b200-pplx-verdicts-20261117.sh all > /work/pq-all.log 2>&1 &
```
