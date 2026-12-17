# Preference study

Three Danish raters compared pairs of answers to our held-out Danish prompts and chose the better one on a five-point
scale. A good answer was described as helpful, honest and correct, suitable in length, and declining harmful requests. The
raters did not see the DFM charter or the questions, so the study measures general preference, not adherence to the charter.

Every pair has one answer from GRPO-DFM264 and one from the base model, SFT-DFM264, DPO-DFM264 or the length-aware model.

| Raters | Design |
|---|---|
| R1, R2 | Answers drawn at random; 6 of their 28 pairs are shared |
| R3 | The two answers close in length (28 pairs) |

The design was changed for R1 and R2 after R3's ratings had been read. Report the two designs separately.

**Result.** We expected the raters to prefer GRPO-DFM264 over the base model. The study does not show this: the win rate is
0.43 [0.21, 0.67] for R1 and R2 and 0.57 [0.29, 0.86] for R3, where 0.5 means no preference. It is too small to conclude from.

Run `python analyse.py` for all results. It uses only the standard library.

| File | Content |
|---|---|
| `ratings.csv` | One row per rating. `preference` runs from -2 to 2; above 0 means GRPO-DFM264 was preferred. `grpo_shown_as` is the side it was shown on |
| `pairs.json` | Prompt, both answers, model, length in tokens and the three judges' scores |

**Before you use it**
- Reading times differ a lot: 14, 39 and 21 minutes for 28 pairs. No rule for excluding fast ratings was set in advance.
- R1 rated in two sittings: the first three pairs came four days before the rest.
- Many judge scores from DeepSeek are tied, so its agreement with the raters rests on few pairs.
- Some prompts and answers deal with sensitive topics, and some answers are wrong or offensive.
- The raters' comments and the times of day are left out. The raters were told that only their choices, comments and time per pair are stored.
