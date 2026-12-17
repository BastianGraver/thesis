# Paper numbers

`make_numbers.py` writes the result macros of the paper into `paper/numbers.tex`, between the GENERATED markers,
from the readout files in `data/` (read-only). Rule: vault `05-Writing/style-guide.md` § Numbers. Hand-written
macros above the markers (method, setup counts) are not touched.

```bash
/Users/bastiangraver/venvs/thesis/bin/python -I /Users/bastiangraver/dev/thesis/code/experiments/paper-numbers/make_numbers.py --check
```

## Macro scheme (Table 1)

`\<Set><Model><Judge><Measure>`, plus `Lo` / `Hi` for the 95 % interval over seeds. Values are changes against
base, signed, 3 decimals.

| part | codes |
|---|---|
| set | `Da` (our 40 Danish held-out prompts), `Dfm` (DFM test split, 40 scenarios) |
| model | `Sft`, `Dpo`, `Grpo` (GRPO-DFM264), `LenOnly`, `LenAware`, `ClfReward`, `GrpoCorpus` (GRPO-DA112) |
| judge | `Pplx`, `DS` (DeepSeek-V4.1-Flash), `Clef` |
| measure | `Raw`, `Eq` (equal length) |

Also `\DaBasePplx`, `\DfmBasePplx`, `\DaBaseTokens`, `\DfmBaseTokens`, `\Da<Model>Tokens`, `\NSeedsMain`,
`\NSeedsVariant`.

## Sources

| model | pplx | DeepSeek / Clef |
|---|---|---|
| Sft, Dpo, Grpo | `ablations/readout-20261117.json` `.seeds5` (seeds 42–46) | `judge-panel/readout-*.json` `.seeds` (42–44) |
| LenOnly | same file, `.length_only_seeds` | `judge-panel/readout-*.json` `.length_only` |
| LenAware | `grpo/heldout/runs12-readout-pplx.json` | `runs12-readout-{dsv41flash,clef}.json` |
| ClfReward | `grpo/heldout/run3clf-readout-pplx.json` | `run3clf-readout-dsv41flash.json` (Clef: not scored) |
| GrpoCorpus | `ablations/readout-20261117.json` `.exploratory["run 2a"]` ("dfm-scen" re-score, base 0.745) | `judge-panel/readout-*.json` `.exploratory["run 2a"]` |

GRPO-DA112 deliberately not from `grpo/heldout/seeds-20261105.json` (old "dfm" questions, base 0.740); only its
answer lengths come from there (same stored answers, decisions-log 2026-11-12).
