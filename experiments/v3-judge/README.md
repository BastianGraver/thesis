# v3 judge

The judge for rubric v3. For each answer it picks the constitution section(s),
then answers that section's generated questions (from `../meta-prompt/`) plus
the three general checks.

**`reading-rules.txt` is fixed before any judge output exists.** It tells the
judge — and the human rater, who sees the same text — how to recognise taking a
side, confirming a premise and correcting in an answer. It says nothing about
which behaviour is right; the question does. Six rules from rubric v2.1's
operational clauses and the 2026-09-28 scoring notes, laid out as codebook
entries (Halterman & Keith 2024). One revision is allowed after the ODIN step,
then it is frozen for the Mimir step.

The runner is not written yet.

Design: `vault/03-Pipeline-Design/rubric-v3-design-direction.md`.
