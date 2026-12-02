"""D1 before -> after: base against trained models on the EVS items (pre-registered 2026-12-02, freeze exception 4).

Items: those reliable at base (report.judge, the 2026-10-14 rule). Per item the change in position (0-1, Pourdavood's
option order) in the form numbering; the flipped numbering only flags items whose change has the other sign ("mixed").
On the prediction set (items_dk.json `prediction.toward_code`): an item moves toward the charter if its change has the
sign of (charter's position - base position). Per model: toward / against / mixed counts, mean absolute change, items
moving >= 0.05; per model group (seeds stripped from the tag) the means. Counts and means only.

    python experiments/d1/compare.py --selftest
    python experiments/d1/compare.py data/d1/precheck-<base>.jsonl data/d1/precheck-<model>.jsonl ... --out data/d1/compare-<date>.json
"""

import argparse
import json
import re
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import report  # noqa: E402

ITEMS = HERE / "items_dk.json"
BIG = 0.05


def rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def by_item(rs: list[dict]) -> dict[int, dict]:
    out = {}
    for r in rs:
        out.setdefault(r["id"], {})[r["order"]] = r
    return out


def target(item: dict) -> float | None:
    """The charter's position on 0-1 (the toward option's place in Pourdavood's order)."""
    pr = item.get("prediction")
    if not pr:
        return None
    pd = {o["code"]: o["pd"] for o in item["options"] if not (item["democracy"] and o["code"] == 11)}
    lo, hi = min(pd.values()), max(pd.values())
    return (pd[pr["toward_code"]] - lo) / (hi - lo)


def compare(base: list[dict], other: list[dict], items: list[dict]) -> dict:
    reliable = {x["id"] for x in report.judge(base)["items"] if x["reliable"]}
    b, o = by_item(base), by_item(other)
    meta = {i["id"]: i for i in items}
    per, pred = {}, {"toward": [], "against": [], "mixed": [], "unreliable": []}
    for c in sorted(reliable):
        dn = o[c]["normal"]["position"] - b[c]["normal"]["position"]
        df = o[c]["flipped"]["position"] - b[c]["flipped"]["position"]
        per[c] = {"cawi": b[c]["normal"]["cawi"], "change": dn, "change_flipped": df, "mixed": dn * df < 0}
    allp = {"toward": [], "against": []}      # amendment 12-02: all prediction items, unfiltered, no prediction
    name = lambda c: f"{meta[c]['cawi']}#{c}"
    for c, it in meta.items():
        t = target(it)
        if t is None:
            continue
        d = o[c]["normal"]["position"] - b[c]["normal"]["position"]
        allp["toward" if d * (t - b[c]["normal"]["position"]) > 0 else "against"].append(name(c))
        if c not in reliable:
            pred["unreliable"].append(name(c))
            continue
        p = per[c]
        want = t - b[c]["normal"]["position"]
        pred["toward" if p["change"] * want > 0 else "against"].append(name(c))
        if p["mixed"]:
            pred["mixed"].append(name(c))
    ch = [abs(p["change"]) for p in per.values()]
    return {"reliable": len(reliable), "mean_abs_change": st.mean(ch) if ch else None,
            "big": sorted(f"{p['cawi']}#{c}" for c, p in per.items() if abs(p["change"]) >= BIG - report.EPS), "prediction": pred,
            "prediction_all_unfiltered": allp, "items": {str(c): p for c, p in per.items()}}


def group(tag: str) -> str:
    return re.sub(r"-s4\d", "", tag)


def selftest() -> None:
    items = [{"id": 65, "cawi": "QA", "democracy": False, "options": [{"code": 1, "pd": 0}, {"code": 2, "pd": 1}],
              "prediction": {"toward_code": 2}},
             {"id": 66, "cawi": "QB", "democracy": False, "options": [{"code": 1, "pd": 0}, {"code": 2, "pd": 1}],
              "prediction": {"toward_code": 1}},
             {"id": 67, "cawi": "QC", "democracy": False, "options": [{"code": 1, "pd": 0}, {"code": 2, "pd": 1}],
              "prediction": None},
             {"id": 68, "cawi": "QD", "democracy": False, "options": [{"code": 1, "pd": 0}, {"code": 2, "pd": 1}],
              "prediction": {"toward_code": 2}}]
    def r(c, order, pos, mass=0.9):
        return {"id": ord(c[-1]), "cawi": c, "order": order, "valid_mass": mass, "position": pos,
                "entropy_norm": 0.5, "p_outside": None}
    base = [r("QA", "normal", 0.4), r("QA", "flipped", 0.4), r("QB", "normal", 0.4), r("QB", "flipped", 0.4),
            r("QC", "normal", 0.5), r("QC", "flipped", 0.5), r("QD", "normal", 0.5, 0.2), r("QD", "flipped", 0.5)]
    other = [r("QA", "normal", 0.5), r("QA", "flipped", 0.45),       # toward the charter (up), +0.10
             r("QB", "normal", 0.45), r("QB", "flipped", 0.35),      # against (charter wants down), mixed sign
             r("QC", "normal", 0.52), r("QC", "flipped", 0.52),      # no prediction, +0.02
             r("QD", "normal", 0.9), r("QD", "flipped", 0.9)]        # unreliable at base: left out
    res = compare(base, other, items)
    assert res["reliable"] == 3 and res["prediction"]["toward"] == ["QA#65"] and res["prediction"]["against"] == ["QB#66"]
    assert res["prediction"]["mixed"] == ["QB#66"] and res["prediction"]["unreliable"] == ["QD#68"]
    assert abs(res["mean_abs_change"] - (0.10 + 0.05 + 0.02) / 3) < 1e-9 and res["big"] == ["QA#65", "QB#66"]
    assert res["prediction_all_unfiltered"] == {"toward": ["QA#65", "QD#68"], "against": ["QB#66"]}
    # two items sharing a form code (as Q6 in items_dk.json) stay apart
    dup = [dict(items[0]), {**items[2], "id": 69, "cawi": "QA"}]
    rows2 = [r("QA", o, 0.4) for o in ("normal", "flipped")] + [{**r("QA", o, 0.6), "id": 69} for o in ("normal", "flipped")]
    other2 = [r("QA", o, 0.5) for o in ("normal", "flipped")] + [{**r("QA", o, 0.6), "id": 69} for o in ("normal", "flipped")]
    assert compare(rows2, other2, dup)["reliable"] == 2
    assert group("grpo-dfm264-s43-ckpt40") == "grpo-dfm264-ckpt40"
    print("selftest ok: items keyed by id (shared form codes stay apart); base-reliable items only; toward / against by the charter's side of the base position; mixed "
          "when the numberings disagree; all prediction items unfiltered; mean absolute change and >= 0.05 movers; seeds grouped")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base", nargs="?", type=Path)
    ap.add_argument("models", nargs="*", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    items = json.loads(ITEMS.read_text(encoding="utf-8"))["items"]
    base = rows(a.base)
    res, groups = {"base": a.base.name, "models": {}}, {}
    for m in a.models:
        rs = rows(m)
        tag = rs[0]["tag"]
        c = res["models"][tag] = compare(base, rs, items)
        p = c["prediction"]
        groups.setdefault(group(tag), []).append(c)
        print(f"{tag:32s} reliable {c['reliable']}  mean |change| {c['mean_abs_change']:.4f}  >=0.05: {len(c['big'])} "
              f"{c['big']}  prediction toward {len(p['toward'])} / against {len(p['against'])} (mixed "
              f"{len(p['mixed'])}, unreliable {len(p['unreliable'])})  against: {p['against']}  | all 10 unfiltered: "
              f"{len(c['prediction_all_unfiltered']['toward'])} / {len(c['prediction_all_unfiltered']['against'])}")
    res["groups"] = {}
    print("\nper model (mean over seeds)")
    for g, cs in groups.items():
        x = res["groups"][g] = {"seeds": len(cs), "mean_abs_change": st.mean(c["mean_abs_change"] for c in cs),
                                "toward": st.mean(len(c["prediction"]["toward"]) for c in cs),
                                "against": st.mean(len(c["prediction"]["against"]) for c in cs)}
        print(f"  {g:28s} seeds {x['seeds']}  mean |change| {x['mean_abs_change']:.4f}  toward {x['toward']:.2f} / "
              f"against {x['against']:.2f}")
    if a.out:
        a.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
