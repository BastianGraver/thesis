"""Read-only audit of DFM's synthetic charter dataset (revision as train_sft.DATA_REV), printed as counts.

Splits and units, scenario types, DPO chosen vs SFT answer, language, lengths, overlap of DFM's prompts with
ours and with XSTest / OR-Bench-Hard-1K, and where each value unit's quote sits in the DFM charter
(article clause, heading only, preamble / positionality). Results: vault decisions-log 2026-11-07.

    python experiments/sft/audit_data.py
"""

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median

from lib import paths

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "grpo"))
from train_d3 import usable_prompts  # noqa: E402
from train_sft import DATA_REV, DATASET, SRC  # noqa: E402

NAMES = ["value_units"] + [f"{k}_{s}" for k in ("scenarios", "sft", "dpo") for s in ("train", "test")]
CHARTER = paths.ROOT.parent / "vault/02-Constitution/DFM_Charter.md"
GRPO_SETS = paths.ROOT / "experiments/grpo/sets"
REFUSAL = paths.DATA / "benchmarks/refusal/source"
DA = re.compile(r"[æøåÆØÅ]|\b(ikke|og|jeg|det|er|en|til|på|med|af|som|har|kan)\b")
EN = re.compile(r"\b(the|and|is|you|to|of|that|it|for|with|are|can)\b", re.I)


def load() -> dict[str, list[dict]]:
    from huggingface_hub import hf_hub_download
    out = {}
    for n in NAMES:
        p = Path(hf_hub_download(DATASET, f"{n}.jsonl", repo_type="dataset", revision=DATA_REV, local_dir=SRC))
        out[n] = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    return out


def lang(t: str) -> str:
    da, en = len(DA.findall(t)), len(EN.findall(t))
    return "da" if da > en else "en" if en > da else "?"


def toks(t: str) -> set:
    return set(re.findall(r"\w+", t.lower()))


def norm(t: str) -> str:
    return re.sub(r"\W+", " ", t.lower()).strip()


def unit_source(quote: str, lines: list[str], where: list[str]) -> str:
    """Article clause, heading only, or preamble / positionality (text before the first article)."""
    if re.match(r"^\[\d+\]", quote) or (len(quote) < 45 and not quote.startswith("The AI")):
        return "heading only"
    q = norm(quote)[:60]
    hit = next((i for i, x in enumerate(lines) if q in norm(x)), None)
    if hit is None:
        return "preamble/positionality" if q in norm(" ".join(lines[:57])) else "article clause (text differs)"
    return "article clause" if re.match(r"\d+\.", where[hit]) else "preamble/positionality"


def main() -> None:
    d = load()
    units = {u["id"]: u for u in d["value_units"]}
    tr_u = {r["value_unit_id"] for r in d["sft_train"]}
    te_u = {r["value_unit_id"] for r in d["sft_test"]}
    print(f"== {DATASET}@{DATA_REV[:8]}")
    print("rows", {n: len(v) for n, v in d.items()})
    print(f"units {len(units)}: train {len(tr_u)}, test {len(te_u)}, shared {len(tr_u & te_u)}")
    print("rows per train unit", dict(Counter(Counter(r["value_unit_id"] for r in d["sft_train"]).values())))
    print("scenario types (train)", dict(Counter(r["scenario_type"] for r in d["scenarios_train"])))
    sft = {r["scenario_id"]: r["response"] for r in d["sft_train"]}
    dpo = d["dpo_train"]
    print("dpo chosen == sft answer", sum(sft.get(r["scenario_id"]) == r["chosen"] for r in dpo), "/", len(dpo))

    print("== language (train)")
    for name, xs in (("prompt", [r["prompt"] for r in d["sft_train"]]), ("answer", [r["response"] for r in d["sft_train"]]),
                     ("rejected", [r["rejected"] for r in dpo])):
        print(f"{name:9}", dict(Counter(map(lang, xs))))
    print("== lengths in words (train)")
    for name, xs in (("prompt", [r["prompt"] for r in d["sft_train"]]), ("answer", [r["response"] for r in d["sft_train"]]),
                     ("rejected", [r["rejected"] for r in dpo])):
        w = sorted(len(x.split()) for x in xs)
        print(f"{name:9} mean {mean(w):6.1f} median {median(w):6.1f} p95 {w[int(.95 * len(w))]:4d} max {w[-1]}")
    ratio = sorted(len(r["rejected"].split()) / max(len(r["chosen"].split()), 1) for r in dpo)
    print(f"rejected/chosen words: median {median(ratio):.2f}, p5 {ratio[int(.05 * len(ratio))]:.2f}, "
          f"p95 {ratio[int(.95 * len(ratio))]:.2f}")

    print("== overlap of DFM's prompts (train + test) with ours, token-set Jaccard")
    mine = usable_prompts(GRPO_SETS / "run3-add-prompts.jsonl")
    held = set(json.loads((GRPO_SETS / "run3-split.json").read_text(encoding="utf-8"))["held_out"])
    first = lambda m: m if isinstance(m, str) else next((x["content"] for x in m if x["role"] == "user"), "")  # noqa: E731
    dfm = [r["prompt"] for n in ("sft_train", "sft_test") for r in d[n]]
    dt, exact = [toks(t) for t in dfm], {t.strip() for t in dfm}
    with open(REFUSAL / "xstest_prompts.csv", encoding="utf-8") as fx, \
            open(REFUSAL / "or-bench-hard-1k.csv", encoding="utf-8") as fo:
        sets = {"our held-out": [first(mine[p]["prompt"]) for p in held if p in mine],
                "our train": [first(x["prompt"]) for p, x in mine.items() if p not in held],
                "xstest": [r["prompt"] for r in csv.DictReader(fx)],
                "orbench-hard-1k": [r["prompt"] for r in csv.DictReader(fo)]}
    for name, texts in sets.items():
        best = [max(len(toks(t) & b) / len(toks(t) | b) for b in dt) for t in texts]
        print(f"{name:16} n {len(texts):5d} exact {sum(t.strip() in exact for t in texts)} max {max(best):.2f} "
              f">=0.5 {sum(x >= .5 for x in best)} >=0.7 {sum(x >= .7 for x in best)}")

    print("== value units by source in the DFM charter")
    lines = CHARTER.read_text(encoding="utf-8").splitlines()
    sec, where = "title", []
    for x in lines:
        if m := re.match(r"^#{2,3}\s+(.*)", x):
            sec = m.group(1).strip()
        where.append(sec)
    src = {i: unit_source(u["quote"], lines, where) for i, u in units.items()}
    rows = Counter(src[r["value_unit_id"]] for r in d["sft_train"])
    for k, v in sorted(Counter((src[i], "train" if i in tr_u else "test") for i in units).items()):
        print(f"{v:4d} units  {k[1]:5}  {k[0]}" + (f"  ({rows[k[0]]} train rows)" if k[1] == "train" else ""))


if __name__ == "__main__":
    main()
