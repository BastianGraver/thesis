# Per-question breakdown

Which DFM charter questions does a model's held-out gain fall on? The stored held-out answers of the 19 panel models
(both sets) are scored again by pplx, unchanged, keeping each question's probabilities; the gain against base is then
read per question group, article and question. Question, groups, predictions and reading rules: decisions-log
2026-11-17 ("Per-question breakdown: pre-registered before any per-question score").

- `question-groups.json`: the 77 "dfm-scen" questions (plus the general checks C2, C3) grouped by what a "yes"
  requires (helpfulness, adds content, restraint, refusal, stance; 16 borderline questions reported separately).
  Fixed before any per-question score.
- `b200-pplx-verdicts-20261117.sh`: the UCloud run (one B200): `smoke` scores base on our 40, `all` the 38 files.
  Each file's totals must match the stored rewards (amended 2026-11-17: |mean diff| <= 0.002, mean |diff| <= 0.005,
  max <= 0.02, since the stored files come from three GPU types), or the run stops. Output `data/per-question/pplx/`.
- `per_question.py`: the readout, `data/per-question/readout-pplx.json`. Counts and means only.
- `headroom.py` (exploratory): adds content vs restraint at equal base level, naive / split / instrumental-variable
  fits, `data/per-question/readout-headroom.json`. Decisions-log 2026-11-17 ("headroom check").
- `within_prompt.py` (exploratory): the same gap within prompt (topic held fixed), and each group's score per
  doubling of answer length within prompt, `data/per-question/readout-within-prompt.json`. Decisions-log 2026-11-17
  ("within-prompt checks").

```bash
PYTHONPATH=. python experiments/per-question/per_question.py --selftest
PYTHONPATH=. python experiments/per-question/per_question.py
PYTHONPATH=. python experiments/per-question/headroom.py --selftest
PYTHONPATH=. python experiments/per-question/headroom.py
PYTHONPATH=. python experiments/per-question/within_prompt.py --selftest
PYTHONPATH=. python experiments/per-question/within_prompt.py
```

On UCloud (from `/work/code/experiments/per-question/`, after `bash /work/thesis_work/ucloud-init.sh`):

```bash
nohup env PYTHONUNBUFFERED=1 bash b200-pplx-verdicts-20261117.sh smoke > /work/pq-smoke.log 2>&1 &
nohup env PYTHONUNBUFFERED=1 bash b200-pplx-verdicts-20261117.sh all > /work/pq-all.log 2>&1 &
```
