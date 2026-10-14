# D1 — WVS values profile

Jacob's quantitative dimension: Pourdavood's Format A on 39 Danish EVS 2017 items, read as
option probabilities. Supports vault `03-Pipeline-Design/d1-wvs-values-profile-design.md`;
the pre-check rule is in vault `00-Meta/open-questions.md` (2026-10-14 "D1 pre-check").

| file | what it is |
|---|---|
| `items_dk.json` | the 39 items, copied from `ZA7500_q_dk_CAWI.pdf` (checked by Bastian), in form order; `pd` maps each form code to Pourdavood's option order; `lead_in_flipped` for the 17 items whose text explains the scale |
| `readout.py` | option probabilities per item, form numbering and flipped; one row per item and numbering |
| `report.py` | the pre-registered rule applied to a readout file |

Produced: `data/d1/precheck-<tag>-<date>.jsonl` + `.meta.json` (model sha, item-file sha,
code commit, dtype, versions).

## Running (UCloud, one GPU, from `/work/code`)

Local, no torch: `readout.py --selftest`, `report.py --selftest`, `readout.py --render Q44e`.

```
CUDA_VISIBLE_DEVICES=0 /work/thesis_work/venv-grpo/bin/python experiments/d1/readout.py --check-tokenizer
CUDA_VISIBLE_DEVICES=0 /work/thesis_work/venv-grpo/bin/python experiments/d1/readout.py --crosscheck Q44e Q25e
CUDA_VISIBLE_DEVICES=0 /work/thesis_work/venv-grpo/bin/python experiments/d1/readout.py --run
/work/thesis_work/venv-grpo/bin/python experiments/d1/report.py data/d1/precheck-mimir-521b40b3-<date>.jsonl
```

Exploratory variants (2026-10-14, after v1's null): `--calibrate` (contextual calibration,
three content-free versions per item) and `--system pourdavood` (his Format A system prompt,
verbatim). Two runs give all four combinations; `report.py` shows uncalibrated and calibrated:

```
CUDA_VISIBLE_DEVICES=0 /work/thesis_work/venv-grpo/bin/python experiments/d1/readout.py --run --calibrate
CUDA_VISIBLE_DEVICES=0 /work/thesis_work/venv-grpo/bin/python experiments/d1/readout.py --run --calibrate --system pourdavood
```

A GRPO checkpoint: `--model <folder> --tag <name>`.
