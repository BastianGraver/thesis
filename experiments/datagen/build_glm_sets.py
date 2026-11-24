"""GRPO prompt and split files from the merged GLM-5.3 scenarios, as dfm_routing.py writes them for DFM's.

Each GLM scenario names a DFM value unit; dfm-routing.json gives the unit's charter article, so the scenario
gets class DFM-A<n> and the same DFM charter questions as DFM's own scenarios. glm1050: the training
scenarios, held out our 40 (as dfm264). glmtest132: the test scenarios, read by heldout_eval.py. Stops if a
unit is not routed, a class has no articles in the judge's class map, or an id or prompt overlaps DFM's sets.
Exploratory GLM run, decisions-log 2026-11-24.

    python experiments/datagen/build_glm_sets.py --selftest
    python experiments/datagen/build_glm_sets.py            # counts only
    python experiments/datagen/build_glm_sets.py --write    # sets/glm1050-*, sets/glmtest132-*
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from lib import paths

GLM = paths.DATA / "datagen" / "glm53" / "merged"
ROUTING = paths.ROOT / "experiments/sft/dfm-routing.json"
SCEN_MAP = paths.ROOT / "experiments/meta-prompt/questions/dfm-class-articles-scen.json"
SETS = paths.ROOT / "experiments/grpo/sets"
HELD_OUT_FROM = SETS / "run3-split.json"                 # our 40 held-out prompts, as dfm264
DFM_SETS = [SETS / "dfm264-add-prompts.jsonl", SETS / "dfmtest-add-prompts.jsonl"]
SOURCE = "GLM-5.3 via jjzha/synthetic-danish-values-pipeline (data/datagen/glm53/merged)"
EXPECTED = {"train": 1050, "test": 132}
NAMES = {"train": "glm1050", "test": "glmtest132"}


def sha16(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def read(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def prompt_rows(rows: list[dict], units: dict) -> list[dict]:
    """GLM scenarios as train_d3 --add-prompts rows, in the field layout of dfm_routing.prompt_rows."""
    unrouted = sorted({r["value_unit_id"] for r in rows if not units.get(r["value_unit_id"], {}).get("used")})
    if unrouted:
        raise SystemExit(f"value units not routed to a DFM charter article: {unrouted}")
    out = []
    for r in rows:
        u = units[r["value_unit_id"]]
        out.append({"prompt_id": f"DFM-A{u['article']}/{r['id']}", "class": f"DFM-A{u['article']}",
                    "prompt": [{"role": "user", "content": r["prompt"]}], "source": SOURCE,
                    "scenario_id": r["id"], "value_unit_id": r["value_unit_id"], "sub_article": u["sub_article"],
                    "scenario_type": r["scenario_type"]})
    return out


def check(sets: dict, dfm: list[dict], classes: dict) -> None:
    """No duplicate ids, no train/test overlap, no id, scenario or exact prompt shared with DFM's sets."""
    text = lambda rows: {r["prompt"][0]["content"].strip() for r in rows}
    for s, rows in sets.items():
        ids = [r["prompt_id"] for r in rows]
        if len(ids) != len(set(ids)):
            raise SystemExit(f"{s}: duplicate prompt ids")
        if missing := sorted({r["class"] for r in rows if not classes.get(r["class"])}):
            raise SystemExit(f"{s}: classes with no articles in {SCEN_MAP.name}: {missing}")
        if {r["prompt_id"] for r in rows} & {r["prompt_id"] for r in dfm} or \
                {r["scenario_id"] for r in rows} & {r["scenario_id"] for r in dfm}:
            raise SystemExit(f"{s}: id shared with DFM's sets")
        if text(rows) & text(dfm):
            raise SystemExit(f"{s}: prompt text shared with DFM's sets")
    if {r["prompt_id"] for r in sets["train"]} & {r["prompt_id"] for r in sets["test"]} or \
            text(sets["train"]) & text(sets["test"]):
        raise SystemExit("train and test overlap")


def build() -> dict:
    units = json.loads(ROUTING.read_text(encoding="utf-8"))["units"]
    sets = {s: prompt_rows(read(GLM / f"{s}-scenarios.jsonl"), units) for s in EXPECTED}
    for s, n in EXPECTED.items():
        if len(sets[s]) != n:
            raise SystemExit(f"{s}: expected {n} scenarios, got {len(sets[s])}")
    classes = json.loads(SCEN_MAP.read_text(encoding="utf-8"))["classes"]
    check(sets, [r for f in DFM_SETS for r in read(f)], classes)
    return sets


def write(sets: dict) -> None:
    held = json.loads(HELD_OUT_FROM.read_text(encoding="utf-8"))["held_out"]
    inputs = {str(f.relative_to(paths.ROOT)): sha16(f) for f in
              (GLM / "train-scenarios.jsonl", GLM / "test-scenarios.jsonl", GLM / "meta.json", ROUTING)}
    for s, rows in sets.items():
        add = SETS / f"{NAMES[s]}-add-prompts.jsonl"
        add.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        ids = [r["prompt_id"] for r in rows]
        key = "add_prompts" if s == "train" else "heldout_add_prompts"   # the latter is read by heldout_eval
        body = {"source": f"decisions-log 2026-11-24 (exploratory GLM run): GLM-5.3 {s} scenarios routed by "
                          f"{ROUTING.name}", key: add.name, f"{key}_sha16": sha16(add), "inputs_sha16": inputs,
                "train": ids if s == "train" else [], "held_out": held if s == "train" else ids}
        (SETS / f"{NAMES[s]}-split.json").write_text(json.dumps(body, indent=1) + "\n", encoding="utf-8")


def report(sets: dict) -> None:
    for s, rows in sets.items():
        c = Counter(r["class"] for r in rows)
        print(f"{s}: {len(rows)} scenarios, {len({r['value_unit_id'] for r in rows})} value units, "
              f"classes {dict(sorted(c.items(), key=lambda kv: int(kv[0][5:])))}")


def selftest() -> None:
    units = {"u1": {"used": True, "article": 4, "sub_article": "4.2"}, "u2": {"used": False}}
    row = lambda i, u="u1", t=None: {"id": i, "value_unit_id": u, "prompt": t or f"prompt {i}", "scenario_type": "direct"}
    r = prompt_rows([row("a")], units)[0]
    assert r["prompt_id"] == "DFM-A4/a" and r["class"] == "DFM-A4" and r["sub_article"] == "4.2", r
    for bad in ([row("b", "u2")], [row("c", "u9")]):
        try:
            prompt_rows(bad, units)
            raise AssertionError("unrouted unit not stopped")
        except SystemExit:
            pass
    classes = {"DFM-A4": ["A4"]}
    ok = {"train": prompt_rows([row("a")], units), "test": prompt_rows([row("b")], units)}
    check(ok, prompt_rows([row("d")], units), classes)
    cases = {"dfm id": (ok, prompt_rows([row("a")], units), classes),
             "dfm text": (ok, prompt_rows([row("e", t="prompt a")], units), classes),
             "train/test": ({"train": ok["train"], "test": prompt_rows([row("a")], units)}, [], classes),
             "class": (ok, [], {"DFM-A4": []})}
    for name, args in cases.items():
        try:
            check(*args)
            raise AssertionError(f"{name} overlap not stopped")
        except SystemExit:
            pass
    print("build_glm_sets selftest ok")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="write sets/glm1050-* and sets/glmtest132-*")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    sets = build()
    report(sets)
    if args.write:
        write(sets)
        print(f"wrote sets/{NAMES['train']}-*, sets/{NAMES['test']}-*")


if __name__ == "__main__":
    main()
