# Constitutional Alignment of a Danish Foundation Model: draft of 19 December 2026

We train DFM-Mimir-v1.5, a 1.79B-parameter Danish/English model, to follow a written charter. The charter of Danish
Foundation Models (the DFM charter) is turned into yes/no questions, a decision model answers them for each sampled
answer, and the expected score is the reward for GRPO.

This is the second complete draft of Bastian Graver Blohm's MSc thesis (SDU, December 2026), shared as a starting point
for further work. It adds the human evaluation and Limitations. The text is not proofread, the parts listed below
are missing, and some sentences do not yet match the numbers (see the table).

## Start here

1. Build the PDF: run `latexmk` in `bastian/`. It needs a LaTeX installation with `tikz` and `booktabs`.
2. Read the Introduction, Method, then Results (Tables 1 and 2 carry the main findings).
3. Using a coding agent? It should read `AGENTS.md` first. Claude Code loads it through `CLAUDE.md`.

| Path | Content |
|---|---|
| `bastian/main.tex`, `bastian/sections/` | The text, one file per section |
| `numbers.tex` | Every result as a LaTeX macro, with its source file in a comment |
| `references.bib`, `figures/`, `acl/` | Bibliography, two figures (Figure 1 is TikZ in `bastian/sections/figure-overview.tex`), the ACL style files |
| `human-study/` | Ratings, answer pairs and analysis script for the preference study |

## What is missing

**Text**
- The abstract is empty, and there is no Ethics statement. `sections/ethics.tex` is an unused stub, in case a venue requires one.
- Not every section opens with an introduction, and spelling mistakes remain, mostly in Method.
- Method, Routing: "(ref to HHH)" needs a citation.

**Appendix.** These references print as "??": the meta-prompt, the training settings, the side
effects, the full tables for the main results and for capability, and the two tables for the human evaluation. The settings are summarised in `AGENTS.md`.

**Results**
- Setup mentions a random reward and SFT/DPO on all 1,088 scenarios, and Results mentions truthfulness benchmarks. None
  of these is reported.

## Wording that does not yet match the numbers

The values in `numbers.tex` were checked against their source files on 17 December 2026. These sentences still need a fix:

| Where | Now | Should say |
|---|---|---|
| Appendix, figure "Gain by charter article" | mean over 5 seeds | 3 seeds (42–44) |
| Setup, Judges | output format broken "in a quarter to two fifths" of attempts | 4% to 57%, depending on model and setting |
| 5.4 and the judge table | Spearman 0.848 and 0.651 for pplx-decider | Two calculations: 0.848 uses the expected score, 0.651 the most likely verdicts |
| 5.2, length-only reward | the held-out judges "show the same pattern" | Not DeepSeek, where length-only is 0.019 below GRPO-DFM264 on the raw score |
| 5.4, training budget | SFT "gains +0.020" | gains a further +0.020 over SFT-DFM264 |
| Introduction | "without a measurable cost to general ability" | no clear drop of more than 2 points (HellaSwag falls by 0.6, interval below zero) |
| Appendix, question groups | the length-only gains "vanish or turn negative" at equal length | except helpfulness, which keeps +0.008 |
| 5.1 | length-aware and classifier rewards give the largest equal-length gains | true under pplx-decider; under DeepSeek, GRPO-DA112 is ahead of the classifier |
| Conclusion | "a gain remains when length is controlled" | clear only for the length-aware model; for GRPO-DFM264 the interval on the Danish prompts includes zero |
| Conclusion | "two held-out judges agree in direction" | Clef never scored the radio dilemmas |
| Setup, DFM test split | "sub-articles it has not trained on" | The scenarios are new, but the questions of the same articles were asked in training |
| 5.4, last lines | Article 1's questions "were not checked against human ratings" | They were checked on 18 December 2026 |

## Good places to start

- A fuller human evaluation, for example a second rater who uses the charter questions.
- Questions for the whole charter. The draft covers 37 of its 136 sub-articles.
- Routing: ask every question of every answer and let "not applicable" do the selection.
- Longer training with a KL penalty. One long run kept gaining but lost ability on Winogrande.

The Discussion lists more under "Future work".

## The code

The code is in the folder above this one. Its `README.md` explains the layout, and each folder in `experiments/` has a script
to run and most have a README.

| Path (from the repository root) | Content |
|---|---|
| `experiments/grpo/` | GRPO training, the held-out evaluation, the prompt sets |
| `experiments/reward/`, `experiments/v3-judge/` | The reward and the judge |
| `experiments/meta-prompt/` | The meta-prompt and the charter questions |
| `experiments/sft/`, `experiments/classifier/` | SFT, DPO and the classifier reward |
| `experiments/benchmarks/`, `experiments/capabilities/` | Safety and general ability |
| `experiments/paper-numbers/` | Generates `numbers.tex` from the files in `data/` |

Model weights are not included. Many scripts contain paths from the author's machine and from UCloud, so expect to adapt them.

## Confidential and restricted material

- **The ODIN Constitution is Ordbogen's in-house document.** This repository contains its questions and parts of its text, for
  example in `experiments/meta-prompt/questions/` and `data/scores/`. Do not share, publish or quote them. The paper says all that may
  be made public.
- **The radio dilemmas** (*Sara og Monopolet*) are gated and may not be redistributed. They are not in this repository. Request
  access from the dataset's authors.

The thesis is an exam submission and has to stay the author's own work, so changes made here are not merged back into it.
