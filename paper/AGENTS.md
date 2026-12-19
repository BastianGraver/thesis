# Guide for coding agents

Read this before you edit or answer questions about the project. `README.md` lists what is missing and what is wrong.

## The project in short

**Question.** Can a small Danish model be aligned with a written constitution by turning it into yes/no questions that an
off-the-shelf judge scores, and does this hold on prompts not seen in training?

**Pipeline.**
1. A meta-prompt turns each charter article into yes/no questions, each tied to its source sentence. 77 questions cover 13
   of the 20 articles.
2. A fixed map routes each prompt to the questions of the articles that bear on it.
3. The judge, pplx-decider v1.1, returns probabilities for yes / no / not applicable, one question per call.
4. The reward is the expected share of applicable questions answered yes. GRPO trains only the policy.

## Names

| Name | Meaning |
|---|---|
| DFM charter | The charter of Danish Foundation Models; the main document |
| ODIN Constitution | Ordbogen's in-house document, used as a second test of the method |
| Base | DFM-Mimir-v1.5 before our training |
| GRPO-DFM264 | The main model: our reward, 264 English DFM scenarios |
| SFT-DFM264, DPO-DFM264 | Baselines trained on DFM's written answers and preference pairs for the same scenarios |
| length-only | GRPO rewarded for answer length alone (control) |
| length-aware | GRPO with the effect of length removed from the reward (exploratory) |
| classifier reward | GRPO rewarded by a classifier trained on DFM's 1,088 preference pairs |
| GRPO-DA112 | GRPO on 112 of the author's Danish prompts (exploratory) |
| GRPO-GLM | GRPO on 1,050 scenarios we generated with DFM's pipeline (exploratory) |
| DA | 40 held-out Danish prompts by the author; the main test set |
| DFM test split | 40 English scenarios from 5 sub-articles without training scenarios. The questions of their articles were asked in training |
| Dilemmas | 250 listener dilemmas from the radio programme *Sara og Monopolet* |
| Training judge | pplx-decider v1.1; also scores the evaluation |
| Held-out judges | DeepSeek-V4.1-Flash and Clef; never used in training |

**Raw gain**: mean score minus the base model's, paired by prompt. **Equal length**: the same gain with answer length
controlled by a regression. Always report both.

## Settings (the appendix section is missing)

| Setting | Value |
|---|---|
| Base model | DFM-Mimir-v1.5, revision `521b40b3`, thinking off |
| Judge | pplx-decider v1.1 (27B), revision `14c9d901` |
| GRPO | TRL 1.15.0; constant learning rate 1e-5; 60 steps, checkpoint 40 reported; no KL penalty |
| Batch | 8 prompts with 5 answers each; rewards scaled by the batch's standard deviation |
| Sampling | temperature 0.7, top-p 0.95, at most 1,280 tokens; cut-off answers are not scored |
| Evaluation | 4 answers per held-out prompt |
| Seeds | 42–46 for GRPO-, SFT- and DPO-DFM264 under the training judge; 42–44 for most other comparisons; 42–43 for the log-odds reward; 42 only for the dilemmas, steering, GRPO-GLM, capability, and SFT/DPO refusal |

## What the results support

| Supported | Not supported |
|---|---|
| GRPO-DFM264 raises the raw score on DA and the dilemmas | A clear equal-length gain for GRPO-DFM264 on DA |
| The length-aware model gains at equal length on DA (three judges) and on the dilemmas (two judges) | That it beats GRPO-DFM264 under the held-out judges |
| Our reward is comparable to SFT, DPO and the classifier at equal length | That it is better: SFT trained for as many steps is ahead of it at equal length |
| No benchmark shows a clear drop of more than 2 points for GRPO-DFM264 | That there is no cost at all: PIQA-da is unresolved |
| | Any clear gain for GRPO-DFM264 on the DFM test split |
| | That people prefer the trained model |

Intervals for the main comparisons are over training seeds, not over prompts. Further limits: the questions and the training judge are our own yardstick; the dilemmas and steering runs use one seed; the
DeepSeek scores on the dilemmas were added after the first results, so they are exploratory.

## Rules

- **Never type a result by hand.** Use the macro in `numbers.tex`; the comment above it names the source file.
- **Do not edit the generated part of `numbers.tex` by hand.** `experiments/paper-numbers/make_numbers.py` writes it. With
  `--check` it only prints the values. Without it, it writes to `../paper/numbers.tex` outside this repository, so change
  `NUMBERS` in the script first. In the comments, `code/` is the repository root; `vault/` and the decisions log are not included.
- **Treat the ODIN Constitution as confidential.** Its questions and parts of its text are in this repository. Do not copy them into the
  paper, into other documents, or into requests to outside services.
- **Do not fill gaps with invented values or citations.** Mark the gap instead.
- Keep exploratory results marked as exploratory. Write down the expected result before running a new experiment.
- Do not pool the two designs of the preference study.
- Write British English and say "the DFM charter" or "the ODIN Constitution", never just "the constitution", when one is meant.

## Macro names

`\<Set><Model><Judge><Measure>`, for example `\DaGrpoPplxRaw`. Add `Lo` or `Hi` for the 95% interval and `Sig` for the star.

| Part | Codes |
|---|---|
| Set | `Da`, `Dfm`; `Sm` for the dilemmas (models `Grpo` and `LenAware` only) |
| Model | `Grpo`, `Sft`, `Dpo`, `LenOnly`, `LenAware`, `ClfReward`, `GrpoCorpus` (GRPO-DA112) |
| Judge | `Pplx`, `DS` (DeepSeek), `Clef` |
| Measure | `Raw`, `Eq` (equal length) |

Capability macros start with `Cap`, refusal with `Ref`, steering with `Lad`.

## Check your work

Run `latexmk` in `bastian/`. There should be no errors. These references are undefined in this draft: `fig:overview`,
`app:meta-prompt`, `app:settings`, `app:side-effects`, `tab:main-full`, `tab:cap-full`, `tab:human` and `tab:preference`. Any other undefined reference is new.
