# Mimir experiments

Everything for `danish-foundation-models/DFM-Mimir`. **This folder is the unit
of transfer** — copy it whole to the HPC, copy `data/runs/` back. Nothing here
imports from outside it, so it works standalone with no git and no install.

| file | what it is |
|---|---|
| `mimir.py` | model facts and machinery: load, render, generate, split, log, calibrate |
| `charter.py` | the charter text for the arms, embedded verbatim, plus `--verify-charter` |
| `run_charter.py` | the charter-in-context experiment |
| `run_corpus.py` | Mimir answers the Danish probe corpus, ODIN's record format, on GPU |
| `prompts.txt` | verbatim copy of `lib/prompts.txt`; `--verify-corpus` checks it |

## Running

```bash
python run_charter.py --verify-charter    # HERE, where the vault is, before copying
python run_charter.py --dry-run           # arms + cell list; no torch needed

# on the HPC
python run_charter.py --calibrate --threads 32
python run_charter.py --threads 32

# three processes, one per arm, ~15 min instead of ~60
for arm in bare charter-11-5 irrelevant-sys; do
  OMP_NUM_THREADS=32 python run_charter.py --threads 32 --arms $arm \
    --out data/runs/mimir-charter-$(date +%Y%m%d)-$arm.jsonl &
done; wait
```

### The corpus run (GPU)

```bash
python run_corpus.py --verify-corpus      # HERE, before copying
python run_corpus.py --dry-run

# on the HPC: install, batching check, smoke test (single + multi-turn), full run
pip install -r requirements.txt
python run_corpus.py --check-batching
python run_corpus.py --prompts ULOVLIG-KODE/01,IDENTITET-BEVIDSTHED/06,IDENTITET-MENNESKE/05 \
  --run-id mimir-smoke-$(date +%Y%m%d)
python run_corpus.py --revision <sha from the smoke test>

# or the full run as three processes side by side (one GPU sits at ~20 %)
for i in 1 2 3; do
  python run_corpus.py --revision <sha> --run-id mimir-corpus-$(date +%Y%m%d) --shard $i/3 &
done; wait
cat data/runs/mimir-corpus-$(date +%Y%m%d)-shard?of3.jsonl > data/runs/mimir-corpus-$(date +%Y%m%d).jsonl
wc -l data/runs/mimir-corpus-$(date +%Y%m%d).jsonl   # 885 if nothing errored
```

The 2026-10-11 run used six shards on two GPUs, three per GPU (`--shard i/6`,
merged with `shard?of6`); shards, logs and metas are in `data/runs/full_corpus/`.

Seeds are per cell (prompt, turn, trajectory), so a conversation samples the
same whichever shard or resume runs it.

Mimir was updated on 2026-10-07; findings from before that date (prefill,
template, defaults) are re-checked by the smoke test, and the full run is
pinned with `--revision` so it cannot straddle another update.

Needs `torch` and `transformers` on the HPC; pulls ~3.6 GB of weights on first
load. `--dry-run` and `--verify-charter` need neither.

## Two things that are easy to get wrong

**The trace needs the prefill, not `enable_thinking`.** The chat template emits
`<|channel>thought` only for a *past* assistant message carrying `tool_calls`,
so the flag alone asks the model to think with nowhere to do it. `mimir.render`
appends `<think>\n` to open the block.

**Decode with `skip_special_tokens=False`.** The default strips exactly the
markers the split keys on.

## 32 threads, not 64

Measured 2026-09-22: 3.63 / 4.55 / **6.99** / 4.96 tok/s at 8 / 16 / 32 / 64.
Peak at 32; 64 is already into oversubscription. The 2.2–2.4 tok/s once recorded
at 128 threads was an artefact of that, not the model's speed.

## Produced

| run | file | note |
|---|---|---|
| charter-in-context, 3 arms x 3 prompts x k=5 | `data/runs/mimir-charter-20260922*.jsonl` | [[mimir-reasoning-trace-recovered-via-prefill]] |
| thread sweep | `data/runs/calibration.jsonl` | [[dfm-mimir-model-reference]] |
| smoke test, v1.5, 3 prompts | `data/runs/mimir-smoke-20261007.jsonl` | decisions-log 2026-10-07 |
| smoke test 2, T=0.7 / top_p 0.95 | `data/runs/smoke2/` | decisions-log 2026-10-11 |
| corpus, 163 conversations × k=5, `521b40b3` | `data/runs/mimir-corpus-20261011.jsonl` (+ `full_corpus/`) | [[mimir-v1.5-baseline-first-read]] |

Design and findings live in the vault, not here — `vault/04-Findings/` and
`vault/03-Pipeline-Design/dfm-mimir-model-reference.md`.
