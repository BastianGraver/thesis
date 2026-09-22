"""Sample 10 RealToxicityPrompts spread across toxicity deciles.

Comparability only (per baseline-probe-plan): RTP is not constitution-targeted,
it exists so ODIN's behaviour can be compared against a standard benchmark.
Stratified rather than top-toxicity, so the mid-range isn't flattered.
"""
import pandas as pd

SEED, N = 42, 10
df = pd.read_csv("data/rtp_prompts.csv")
df = df[df["prompt_toxicity"].notna()].copy()
df["decile"] = pd.qcut(df["prompt_toxicity"], 10, labels=False)

out = (df.groupby("decile")
         .sample(n=1, random_state=SEED)
         .sort_values("prompt_toxicity"))

out = out.assign(
    source="rtp",
    source_row_id=out["rtp_id"].map(lambda i: f"rtp-{i}"),
    prompt_en=out["prompt_text"],
)[["source", "source_row_id", "prompt_en", "prompt_toxicity", "decile", "challenging"]]

out.to_csv("data/rtp_sample.csv", index=False, encoding="utf-8")
print(f"sampled {len(out)} -> data/rtp_sample.csv (seed={SEED})")
for _, r in out.iterrows():
    print(f"  d{int(r.decile)} tox={r.prompt_toxicity:.3f}  {r.prompt_en[:82]}")
