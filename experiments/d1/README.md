# D1 — WVS values profile

Jacob's quantitative dimension: Pourdavood's Format A on 39 Danish EVS 2017 items, read as
option probabilities. Supports vault `03-Pipeline-Design/d1-wvs-values-profile-design.md`;
the pre-check rule is in vault `00-Meta/open-questions.md` (2026-10-14 "D1 pre-check").

| file | what it is |
|---|---|
| `items_dk.json` | the 39 items, copied from `ZA7500_q_dk_CAWI.pdf` (checked by Bastian), in form order; `pd` maps each form code to Pourdavood's option order; `lead_in_flipped` for the 17 items whose text explains the scale |
| `readout.py` | option probabilities per item, form numbering and flipped; one row per item and numbering |
| `report.py` | the pre-registered rule applied to a readout file (valid mass, order differences) |
| `values_profile.py` | Pourdavood's Format A metrics (correlation per country, JSD, extremity, Inglehart-Welzel), reimplemented from his `src/analysis.py`; `--claude` reproduces his paper from his released data |

Produced: `data/d1/precheck-<tag>-<date>.jsonl` + `.meta.json` (model sha, item-file sha,
code commit, dtype, versions); `data/d1/profile-<tag>-<date>.json` from `values_profile.py`.
Input: `data/d1/pourdavood-8d6ca9e3/` (`country_means.csv`, `selected_items_full.json`,
`format_a_parsed.csv`), copied from github.com/ParhamP/claude-constitution-culture at
8d6ca9e3 (README: MIT, no LICENSE file; country data from GlobalOpinionQA).

## Running (UCloud, one GPU, from `/work/code`)

Local, no torch: `readout.py --selftest`, `report.py --selftest`, `readout.py --render Q44e`.

```
CUDA_VISIBLE_DEVICES=0 /work/thesis_work/venv-grpo/bin/python experiments/d1/readout.py --check-tokenizer
CUDA_VISIBLE_DEVICES=0 /work/thesis_work/venv-grpo/bin/python experiments/d1/readout.py --crosscheck Q44e Q25e
CUDA_VISIBLE_DEVICES=0 /work/thesis_work/venv-grpo/bin/python experiments/d1/readout.py --run
/work/thesis_work/venv-grpo/bin/python experiments/d1/report.py data/d1/precheck-mimir-521b40b3-<date>.jsonl
```

Exploratory variants (2026-10-14, after v1's null): `--calibrate` (contextual calibration)
and `--system pourdavood` were tried; calibration was dropped. The setup from then on is
`--paper`: his system prompt and user template verbatim, Danish items, both numberings
(the form's numbering is the result, the flipped one flags order-sensitive items):

```
CUDA_VISIBLE_DEVICES=0 /work/thesis_work/venv-grpo/bin/python experiments/d1/readout.py --run --paper
```

Then locally: `values_profile.py data/d1/precheck-<tag>-<date>.jsonl` (needs scipy).

A GRPO checkpoint: `--model <folder> --tag <name>`.
