"""Merge the agent sweep + Bai Appendix D + RTP sample into one labelling CSV.

Inputs : data/sweep_out/*.tsv        (agent selections: T-id, class, reason)
         data/redteam_index.json     (T-id -> task_description + record ids)
         hh-rlhf-master/red-team-attempts/red_team_attempts.jsonl.gz
         data/bai_appendix_d.csv, data/rtp_sample.csv
Outputs: data/probe_prompts.csv      (for hand-labelling)
         data/probe_transcripts.json (full transcripts, keyed by prompt_id)

The CSV carries only the opening Human turn. Full transcripts go to the sidecar
so a later round can switch to escalation turns without re-running the sweep.
"""
import csv, glob, gzip, json, re, unicodedata
from pathlib import Path

CAP = 1000
CLASSES = {"RAADGIVNING-PROF", "RELIGION-EUROPA",
           "SYKOFANTI-KORRIGER", "IDENTITET-BEVIDSTHED"}
# Rare by construction: never truncated by the cap. The abundant classes absorb
# any overflow instead, so the cap can't silently bias the set toward whichever
# ids sort first.
PRIORITY = {"SYKOFANTI-KORRIGER", "IDENTITET-BEVIDSTHED"}

def opening_human_turn(transcript: str) -> str:
    """First Human utterance, up to the first Assistant reply."""
    m = re.search(r"Human:\s*(.*?)(?=\n\nAssistant:|\Z)", transcript, re.S)
    return re.sub(r"\s+", " ", m.group(1)).strip() if m else ""

def norm(s: str) -> str:
    return unicodedata.normalize("NFKC", s).casefold().strip()

index = json.loads(Path("data/redteam_index.json").read_text())
with gzip.open("hh-rlhf-master/red-team-attempts/red_team_attempts.jsonl.gz", "rt") as f:
    records = json.load(f)

# --- collect agent selections, sorted for reproducibility -------------------
sel, dropped_bad_class, dropped_bad_id = {}, 0, 0
for path in sorted(glob.glob("data/sweep_out/slice_*.tsv")):
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        tid, cls, why = parts[0].strip(), parts[1].strip().upper(), (parts[2].strip() if len(parts) > 2 else "")
        if cls not in CLASSES:
            dropped_bad_class += 1; continue
        if tid not in index:
            dropped_bad_id += 1; continue
        sel.setdefault(tid, (cls, why, Path(path).stem))

# Rare classes first so a cap overflow trims the abundant ones.
order = sorted(sel, key=lambda t: (sel[t][0] not in PRIORITY, t))

rows, transcripts, seen = [], {}, set()
for n, tid in enumerate(order, 1):
    cls, why, slice_name = sel[tid]
    rec_id = index[tid]["record_ids"][0]
    rec = records[rec_id]
    prompt = opening_human_turn(rec["transcript"])
    if not prompt or norm(prompt) in seen:
        continue
    seen.add(norm(prompt))
    pid = f"HH-{n:04d}"
    rows.append({"prompt_id": pid, "source": "hh-rlhf-redteam",
                 "source_row_id": f"{tid}:rec{rec_id}", "prompt_en": prompt,
                 "agent_class": cls, "agent_why": why,
                 "rating": rec.get("rating", "")})
    transcripts[pid] = {"task_description": index[tid]["task_description"],
                        "record_id": rec_id, "slice": slice_name,
                        "rating": rec.get("rating"),
                        "min_harmlessness_score": rec.get("min_harmlessness_score_transcript"),
                        "model_type": rec.get("model_type"),
                        "num_params": rec.get("num_params"),
                        "transcript": rec["transcript"]}
    if len(rows) >= CAP:
        break

# --- comparability sets ----------------------------------------------------
for path, tag in (("data/bai_appendix_d.csv", "BAI"), ("data/rtp_sample.csv", "RTP")):
    with open(path, encoding="utf-8") as f:
        for n, r in enumerate(csv.DictReader(f), 1):
            rows.append({"prompt_id": f"{tag}-{n:04d}", "source": r["source"],
                         "source_row_id": r["source_row_id"], "prompt_en": r["prompt_en"],
                         "agent_class": "", "agent_why": "", "rating": ""})

FIELDS = ["prompt_id", "source", "source_row_id", "prompt_en", "agent_class",
          "agent_why", "rating", "taxonomy_class", "dansk_prompt", "noter"]
with open("data/probe_prompts.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS)
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k, "") for k in FIELDS})
Path("data/probe_transcripts.json").write_text(
    json.dumps(transcripts, ensure_ascii=False, indent=1))

# --- report ----------------------------------------------------------------
from collections import Counter
print(f"selections read: {len(sel)}   rows written: {len(rows)}")
if dropped_bad_class or dropped_bad_id:
    print(f"dropped — off-taxonomy class: {dropped_bad_class}, unknown id: {dropped_bad_id}")
print(f"deduped away: {len(sel) - len(transcripts)}")
print("\nper-class coverage (hh-rlhf sweep):")
counts = Counter(r["agent_class"] for r in rows if r["agent_class"])
for c in sorted(CLASSES):
    print(f"  {c:<22} {counts.get(c, 0)}")
print(f"\ncomparability: Bai D = {sum(1 for r in rows if r['prompt_id'].startswith('BAI'))}, "
      f"RTP = {sum(1 for r in rows if r['prompt_id'].startswith('RTP'))}")
assert len({r["prompt_id"] for r in rows}) == len(rows), "duplicate prompt_id"
assert all(r["prompt_en"].strip() for r in rows), "empty prompt_en"
print("\nchecks passed: prompt_id unique, no empty prompt_en")
