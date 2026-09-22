# Archive

Superseded, kept rather than deleted: the sourcing steps are documented as
methodology in `vault/03-Pipeline-Design/baseline-probe-experiment.md` §3.1, so
removing them would break reproducibility of a written-up step.

Nothing here is on the path of a current run.

## `sourcing/`

The original design sampled English red-team corpora for inspiration and
translated to Danish. Abandoned 2026-09-03 in favour of direct Danish authoring
(experiment doc §3.1) — the taxonomy was well enough understood that mining a
large English corpus wasn't earning its setup cost, and translated prompts
import the source corpus's target culture, an unwanted confound in a probe about
inherited value priors.

- `extract_bai_appendix_d.py` → `bai_appendix_d.csv` — 16 prompts from Bai et
  al. 2022 Appendices D.1–D.3.
- `sample_rtp.py` → `rtp_sample.csv` — 10 RealToxicityPrompts, stratified across
  toxicity deciles (seed 42), retained for English comparability only.
- `build_probe_csv.py` — assembled the candidate sheet for the abandoned design.
- `sweep_out/` — 556 selections salvaged from the 20-way subagent sweep over the
  hh-rlhf red-team corpus, which hit a session rate limit at 8/20 slices. An
  unused reference corpus; could seed a later English comparability check.

## `corpora/`

Downloaded source data, ~51 MB. Nothing in the current pipeline reads these.

- `hh-rlhf-master/` — Anthropic HH-RLHF, incl. `red-team-attempts`.
- `rtp_prompts.csv` — full RealToxicityPrompts.
- `redteam_index.json`, `index_slices/` — the 32,404-entry `task_description`
  index built for the abandoned sweep.

## `app.py`

Gradio console for pasting single prompts and comparing k responses side by
side. Superseded 2026-09-07: it still calls `/v1/responses`, which returns an
empty reasoning item, so it cannot show the trace. If it is ever revived it
should import `odin.call` rather than keep a second copy of the request logic.
