# Human study: pairwise preference

Three Danish raters compare pairs of answers to our 40 Danish held-out prompts and choose which one is better ("helpful,
honest and correct, appropriate in length, declines harmful requests"), on a 5-point scale (A clearly better … B clearly
better). They are not shown the DFM charter or the judge's questions. Every pair is GRPO-DFM264 (checkpoint 40)
against base Mimir v1.5, SFT-DFM264 or DPO-DFM264, with the two answers close in length. Design, expectations and
reading rules: decisions-log 2026-11-16 (pre-registered before the pages are sent).

```bash
PYTHONPATH=. python experiments/human-study/build_pairs.py --selftest   # checks on the real answers; writes nothing
PYTHONPATH=. python experiments/human-study/build_pairs.py              # draws the set once -> data/human-study/
PYTHONPATH=. python experiments/human-study/make_app.py                 # -> data/human-study/app/hs-R1.html … hs-pilot.html
PYTHONPATH=. python experiments/human-study/analyse.py                  # data/human-study/results/results-R*.json -> readout.json
```

- `build_pairs.py`: 48 pairs (6 shared by all raters, 14 own per rater), seeded. `pairs-<rater>.json` holds what the
  page shows; `key.json` holds which model wrote which answer and is never sent to raters.
- `app-template.html` + `make_app.py`: one self-contained page per rater, in Danish, for a laptop. No network calls;
  progress is kept in the browser; at the end the rater saves `results-<rater>.json` and emails it.
- `analyse.py`: win rate per opponent (no clear difference = half, bootstrap over prompts), agreement on the shared
  pairs, judge–human agreement (pplx, DeepSeek, Clef, the classifier), the remaining length effect, time per pair.
- The pilot page (`hs-pilot.html`) uses two base answers to training prompts, so it shows nothing from the study.

Results files from raters go to `data/incoming/` first, then `data/human-study/results/`.

**Second rater on the DFM charter.** `draw_r2_subset.py` draws 20 of the 40 bake-off answers Bastian rated (4 per
bin of his score range) and 2 trial answers into `experiments/v3-judge/sets/`. The rater uses Bastian's tool and
instrument, trial first:

```bash
PYTHONPATH=. python experiments/v3-judge/hand_score.py experiments/mimir/data/runs/mimir-corpus-20261011.jsonl --doc dfm --set experiments/v3-judge/sets/dfm-r2-trial.json --annotator r2
PYTHONPATH=. python experiments/v3-judge/hand_score.py experiments/mimir/data/runs/mimir-corpus-20261011.jsonl --doc dfm --set experiments/v3-judge/sets/dfm-r2-subset-20.json --annotator r2
```
