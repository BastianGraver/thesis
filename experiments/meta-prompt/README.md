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
