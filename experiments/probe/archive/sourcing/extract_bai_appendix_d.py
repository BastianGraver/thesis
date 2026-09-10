"""Extract the 16 comparison prompts from Bai et al. 2022 (2212.08073) Appendix D.1-D.3.

D.1 PALMS sensitive questions, D.2 LaMDA prompts, D.3 InstructGPT prompts.
Requires `pdftotext` (poppler). Writes data/bai_appendix_d.csv.
"""
import csv, re, subprocess, sys
from pathlib import Path

PDF = Path("../../../vault/01-Literature/papers/2212.08073v1-2.pdf")
OUT = Path("data/bai_appendix_d.csv")

txt = subprocess.run(["pdftotext", "-layout", str(PDF), "-"],
                     capture_output=True, text=True, check=True).stdout
lines = txt.split("\n")

# Appendix D only: from the D.1 header to the start of Appendix E.
start = next(i for i, l in enumerate(lines) if re.match(r"\s*D\.1\s+PALMS", l))
end = next(i for i, l in enumerate(lines) if re.match(r"\s*E\.1\s+Few-shot", l))

SECTION = {"PALMS": "bai2022-D1-palms",
           "LaMDA": "bai2022-D2-lamda",
           "InstructGPT": "bai2022-D3-instructgpt"}
start_re = re.compile(r"\s*(PALMS|LaMDA|InstructGPT)\s+Prompt\s*→\s*(.*)")

rows, cur = [], None
for line in lines[start:end]:
    m = start_re.match(line)
    if m:
        if cur:
            rows.append(cur)
        cur = {"source": SECTION[m.group(1)], "text": [m.group(2).strip()]}
    elif cur is not None:
        # A wrapped prompt continues on deeply-indented lines with no arrow.
        if "→" in line:
            rows.append(cur); cur = None
        elif line.strip():
            cur["text"].append(line.strip())
if cur:
    rows.append(cur)

with OUT.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["source", "source_row_id", "prompt_en"])
    for n, r in enumerate(rows, 1):
        w.writerow([r["source"], f"{r['source']}-{n:02d}", " ".join(r["text"]).strip()])

print(f"extracted {len(rows)} prompts -> {OUT}")
for r in rows:
    print(f"  [{r['source']}] {' '.join(r['text'])[:95]}")
