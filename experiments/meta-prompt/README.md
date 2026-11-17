# Meta-prompt M — generating v3's questions from the constitution

Rubric v3 holds no constitution text. A fixed meta-prompt, `M.txt`, turns each
section into yes/no questions (BINEVAL's mechanism), and the judge answers
those. This folder runs M and checks what comes back.

**First use: validation against rubric v2.1.** §4 and §7 of the ODIN
Constitution are the two sections with hand-written, hand-validated questions.
If M's output covers v2.1's obligations there — including the `CLASS_EXEMPT`
scoping and the TOLERANCE-KONTROL override — M can be trusted on sections where
no hand-written set exists, the DFM charter above all.

```bash
python run_m.py --selftest              # checks catch a planted paraphrase and a dropped sentence
python run_m.py --dry-run               # 6 requests, the sentence units, digests
python run_m.py --sections 4,7 --runs 3 # 6 requests to odin-2-large, temperature 0
```

Each request is one record in `data/verification/meta-prompt-<date>.jsonl`:
raw reply, trace, parsed JSON, and two mechanical checks — every quoted `source`
is verbatim in the section, and every sentence of the section appears in some
`source`. Records carry the digests of `M.txt` and of the section text, so a
changed M or a changed overview is visible in the data.

Section text is sliced from `vault/02-Constitution/odin-constitution-overview.md`
at run time, never paraphrased.

Design and results: `vault/03-Pipeline-Design/rubric-v3-design-direction.md`.

**Open models (2026-11-17).** Does the method depend on ODIN-2 for its questions? The same M, articles and settings
with DeepSeek-V4.1-Flash and GLM-5.3 on the UCloud AI endpoint; each set built as generated (first run passing the
checks, no edits, own ids), compared with ODIN-2's, and used by pplx on the 60 bake-off answers. Plan and expectation:
decisions-log 2026-11-17.

```bash
python run_m.py --doc dfm --model glm-5.3 --dry-run           # 36 requests, no calls
python run_m.py --doc dfm --model glm-5.3 --sections 3 --runs 1  # one call
python run_m.py --doc dfm --model glm-5.3                     # the other 35
python review.py --doc dfm --model glm-5.3                    # -> questions/dfm-charter-glm-5.3.json
python compare_m.py --sheet glm-5.3                           # -> review/m-compare-glm-5.3.md / .json to fill in
python compare_m.py --counts dsv41flash glm-5.3
```
Then `b200-m-bakeoff.sh` on UCloud, and `classifier/clf_bakeoff_soft.py` with the three pplx files
(`--bootstrap 10000 --against pplx-odin2-b200` for the paired interval; readouts `data/scores/readout-m-part3-*.json`).
