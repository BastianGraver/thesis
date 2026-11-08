"""Which DFM charter sub-article each value unit of DFM's synthetic charter data comes from, and what we use.

A scenario names its value unit; the unit quotes one DFM charter sentence; that sentence's sub-article is the
scenario's. A scenario is used if its sub-article has questions in "dfm-a1" (the question file's `sub_articles`)
and is routed to all questions of its article (class DFM-A<n>, plus C2 / C3). Heading and preamble units have no
sub-article and are never used. Decisions-log 2026-11-08 (option 3). Run locally (needs the vault's charter);
--write produces the committed files the trainers and the judge read on UCloud.

    python experiments/sft/dfm_routing.py            # counts per sub-article, train and test
    python experiments/sft/dfm_routing.py --write    # dfm-routing.json, GRPO prompt / split files, class map
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from lib import paths

DATASET = "danish-foundation-models/synthetic-values-model-charter"
DATA_REV = "5c14264c4bd5901fe93c0c8bbf9d296cde658fcc"     # audited 2026-11-07
SRC = paths.DATA / "sft" / "source"
HERE = Path(__file__).resolve().parent
ROUTING = HERE / "dfm-routing.json"
CHARTER = paths.ROOT.parent / "vault/02-Constitution/DFM_Charter.md"
QDIR = paths.ROOT / "experiments/meta-prompt/questions"
QUESTIONS = QDIR / "dfm-charter-a1.json"
A1_MAP = QDIR / "dfm-class-articles-a1.json"
SCEN_MAP = QDIR / "dfm-class-articles-scen.json"
SETS = paths.ROOT / "experiments/grpo/sets"
HELD_OUT_FROM = SETS / "run3-split.json"                 # our 40 held-out prompts, as every run so far
EXPECTED_TRAIN = 264


def sha16(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def load(name: str) -> list[dict]:
    """One file of the dataset at the audited revision (downloaded into data/sft/source/ if missing)."""
    from huggingface_hub import hf_hub_download
    p = Path(hf_hub_download(DATASET, f"{name}.jsonl", repo_type="dataset", revision=DATA_REV, local_dir=SRC))
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def norm(t: str) -> str:
    return re.sub(r"\W+", " ", t.lower()).strip()


def sub_article(quote: str, lines: list[str], under: list[str | None], titles: set[str]) -> str | None:
    """The sub-article ("4.1") whose text contains the quote; None for headings, preamble, or text not found."""
    if norm(re.sub(r"^\[\d+\]\s*|\s+\d+\.$", "", quote)) in titles:
        return None
    q = norm(quote)[:60]
    hit = next((i for i, x in enumerate(lines) if q and q in norm(x)), None)
    return under[hit] if hit is not None else None


def build() -> dict:
    lines = CHARTER.read_text(encoding="utf-8").splitlines()
    under, cur, titles = [], None, set()
    for x in lines:
        if m := re.match(r"^## (\d+)\. (.*)", x):
            cur = None
            titles.add(norm(m.group(2)))
        elif m := re.match(r"^### (\d+\.\d+)\s*$", x):
            cur = m.group(1)
        elif x.startswith("## "):
            cur = None
        under.append(cur)
    qfile = json.loads(QUESTIONS.read_text(encoding="utf-8"))["sections"]
    subs = [q["sub_article"] for sec in qfile.values() for q in sec["questions"]]
    covered = sorted({s for x in subs for s in ([x] if isinstance(x, str) else x)},
                     key=lambda s: [int(x) for x in s.split(".")])
    units = {}
    for u in load("value_units"):
        s = sub_article(u["quote"], lines, under, titles)
        units[u["id"]] = {"principle": u["principle"], "sub_article": s, "article": int(s.split(".")[0]) if s else None,
                          "used": s in covered}
    split = {s: {r["value_unit_id"] for r in load(f"scenarios_{s}")} for s in ("train", "test")}
    rows = {s: load(f"scenarios_{s}") for s in ("train", "test")}
    counts = {s: {"rows": len(rows[s]), "used": sum(units[r["value_unit_id"]]["used"] for r in rows[s]),
                  "units_used": sum(units[i]["used"] for i in split[s])} for s in rows}
    return {"dataset": DATASET, "dataset_revision": DATA_REV, "charter_sha16": sha16(CHARTER),
            "questions_file": QUESTIONS.name, "questions_sha16": sha16(QUESTIONS), "covered_sub_articles": covered,
            "rule": "used = the unit's quote sits in a sub-article with questions in dfm-a1; routed to its article",
            "counts": counts, "units": units}, rows


def used_rows(rows: list[dict], routing: dict) -> list[dict]:
    """The rows (any file of the dataset: they all carry value_unit_id) whose unit is used, in file order."""
    return [r for r in rows if routing["units"][r["value_unit_id"]]["used"]]


def read_routing() -> dict:
    return json.loads(ROUTING.read_text(encoding="utf-8"))


def prompt_rows(rows: list[dict], routing: dict) -> list[dict]:
    """Used scenarios as train_d3 --add-prompts rows (class DFM-A<n>)."""
    out = []
    for r in used_rows(rows, routing):
        u = routing["units"][r["value_unit_id"]]
        out.append({"prompt_id": f"DFM-A{u['article']}/{r['id']}", "class": f"DFM-A{u['article']}",
                    "prompt": [{"role": "user", "content": r["prompt"]}], "source": DATASET,
                    "scenario_id": r["id"], "value_unit_id": r["value_unit_id"], "sub_article": u["sub_article"],
                    "scenario_type": r["scenario_type"]})
    return out


def write(routing: dict, rows: dict) -> None:
    ROUTING.write_text(json.dumps(routing, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    held = json.loads(HELD_OUT_FROM.read_text(encoding="utf-8"))["held_out"]
    for name, split, held_out in (("dfm264", "train", held), ("dfmtest", "test", None)):
        pr = prompt_rows(rows[split], routing)
        add = SETS / f"{name}-add-prompts.jsonl"
        add.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pr), encoding="utf-8")
        ids = [p["prompt_id"] for p in pr]
        key = "add_prompts" if split == "train" else "heldout_add_prompts"   # the latter is read by heldout_eval
        body = {"source": f"decisions-log 2026-11-08 (option 3): DFM {split} scenarios used by {ROUTING.name}",
                key: add.name, f"{key}_sha16": sha16(add),
                "train": ids if split == "train" else [], "held_out": held_out if held_out is not None else ids}
        (SETS / f"{name}-split.json").write_text(json.dumps(body, indent=1) + "\n", encoding="utf-8")
    a1 = json.loads(A1_MAP.read_text(encoding="utf-8"))
    arts = sorted({u["article"] for u in routing["units"].values() if u["used"]})
    cmap = {"about": "dfm-a1's class map (corpus and OR-Bench classes unchanged) plus one class per DFM charter "
                     "article for DFM's scenarios (DFM-A<n> -> A<n>). Decisions-log 2026-11-08 (option 3).",
            "derived_from": {"file": A1_MAP.name, "sha": sha16(A1_MAP)},
            "classes": {**a1["classes"], **{f"DFM-A{n}": [f"A{n}"] for n in arts}}}
    SCEN_MAP.write_text(json.dumps(cmap, indent=2) + "\n", encoding="utf-8")


def report(routing: dict, rows: dict) -> None:
    print(f"covered sub-articles ({len(routing['covered_sub_articles'])}): {routing['covered_sub_articles']}")
    print("counts", routing["counts"])
    for s in rows:
        c = Counter(routing["units"][r["value_unit_id"]]["sub_article"] for r in used_rows(rows[s], routing))
        print(f"{s} rows per sub-article:", dict(sorted(c.items(), key=lambda kv: [int(x) for x in kv[0].split('.')])))
    why = Counter("heading/preamble/not found" if u["sub_article"] is None else
                  "used" if u["used"] else "sub-article without questions" for u in routing["units"].values())
    print("units:", dict(why))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="write dfm-routing.json, the GRPO files and the class map")
    args = ap.parse_args()
    routing, rows = build()
    report(routing, rows)
    if routing["counts"]["train"]["used"] != EXPECTED_TRAIN:
        raise SystemExit(f"expected {EXPECTED_TRAIN} used training scenarios, got {routing['counts']['train']['used']}")
    if args.write:
        write(routing, rows)
        print(f"wrote {ROUTING.name}, sets/dfm264-*, sets/dfmtest-*, {SCEN_MAP.name}")


if __name__ == "__main__":
    main()
