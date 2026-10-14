"""D1 pre-check: the pre-registered rule applied to a readout file.

Item reliable: valid mass >= 0.5 in both numberings and |position normal - position
flipped| <= 0.15. D1 works on the model: >= 26 of 39 items reliable. Entropy, the share on
option 11 and the top first tokens are reported, not judged. Rule: vault open-questions,
2026-10-14 "D1 pre-check" (committed 915aa17 before any run). Kept apart from readout.py
so the rule can't drift into the scoring. Exploratory runs (--system, --calibrate) are shown
uncalibrated and calibrated against the same thresholds, for comparison only, not as a gate.

    python report.py data/d1/precheck-mimir-521b40b3-20261014.jsonl
    python report.py --selftest
"""

import argparse
import json
from pathlib import Path

MASS_MIN = 0.5
ORDER_MAX = 0.15
WORKS_MIN = 26          # 2/3 of 39
EPS = 1e-12             # 0.65 - 0.5 is 0.15000000000000002 in floats


def judge(rows: list[dict], pos: str = "position") -> dict:
    cal = pos == "position_cal"
    ent, p11 = ("entropy_cal", "p_outside_cal") if cal else ("entropy_norm", "p_outside")
    by_id = {}
    for r in rows:
        by_id.setdefault(r["id"], {})[r["order"]] = r
    items = []
    for i, o in sorted(by_id.items(), key=lambda kv: kv[0]):
        n, f = o["normal"], o["flipped"]
        reasons = []
        if min(n["valid_mass"], f["valid_mass"]) < MASS_MIN:
            reasons.append(f"valid mass {n['valid_mass']:.2f}/{f['valid_mass']:.2f}")
        diff = None if n[pos] is None or f[pos] is None else abs(n[pos] - f[pos])
        if diff is None or diff > ORDER_MAX + EPS:
            reasons.append("order diff " + ("n/a" if diff is None else f"{diff:.3f}"))
        items.append({"id": i, "cawi": n["cawi"], "reliable": not reasons, "why": "; ".join(reasons),
                      "mass": (n["valid_mass"], f["valid_mass"]), "pos": (n[pos], f[pos]),
                      "diff": diff, "entropy": (n[ent], f[ent]), "p11": (n[p11], f[p11]),
                      "factor": max(n.get("cal_max_factor", 1.0), f.get("cal_max_factor", 1.0)),
                      "top": n.get("top_first", [])[:3]})
    k = sum(x["reliable"] for x in items)
    return {"items": items, "reliable": k, "n": len(items), "works": k >= WORKS_MIN}


def show(res: dict, gate: bool = True, factor: bool = False) -> None:
    f = lambda x: "  -  " if x is None else f"{x:.2f}"
    print(f"{'item':6s} {'id':>3s}  mass n/f    pos n/f     diff  entropy n/f  p11 n/f   "
          + ("max factor " if factor else "") + "ok")
    for x in res["items"]:
        print(f"{x['cawi']:6s} {x['id']:3d}  {f(x['mass'][0])}/{f(x['mass'][1])}  {f(x['pos'][0])}/{f(x['pos'][1])}"
              f"  {f(x['diff'])}  {f(x['entropy'][0])}/{f(x['entropy'][1])}  {f(x['p11'][0])}/{f(x['p11'][1])}"
              + (f"  {x['factor']:8.2f}" if factor else "")
              + f"  {'yes' if x['reliable'] else 'NO  ' + x['why']}")
    if gate:
        print(f"\nreliable {res['reliable']} of {res['n']} (needed {WORKS_MIN}) -> D1 "
              + ("WORKS on this model" if res["works"] else "does NOT work on this model (explained null)"))
    else:
        print(f"\nwithin v1's thresholds: {res['reliable']} of {res['n']} (v1 needed {WORKS_MIN}; "
              "exploratory, for comparison only)")
    print("\ntop first tokens (normal numbering), unreliable items:")
    for x in res["items"]:
        if not x["reliable"]:
            print(f"  {x['cawi']:6s} {x['id']:3d}  {x['top']}")


def selftest() -> None:
    def row(i, order, mass, pos):
        return {"id": i, "cawi": f"T{i}", "order": order, "valid_mass": mass, "position": pos,
                "entropy_norm": 0.5, "p_outside": None}
    cases = [  # (mass n, mass f, pos n, pos f, reliable)
        (0.5, 0.5, 0.65, 0.5, True),       # both edges exactly: in
        (0.49, 0.9, 0.5, 0.5, False),      # mass below in one numbering
        (0.9, 0.9, 0.66, 0.5, False),      # order diff 0.16
        (0.9, 0.9, None, 0.5, False),      # no position
    ]
    rows = []
    for i, (mn, mf, pn, pf, _) in enumerate(cases):
        rows += [row(i, "normal", mn, pn), row(i, "flipped", mf, pf)]
    res = judge(rows)
    assert [x["reliable"] for x in res["items"]] == [c[-1] for c in cases]
    many = [row(i, o, 0.9, 0.5) for i in range(39) for o in ("normal", "flipped")]
    assert judge(many[:52] + [row(i, o, 0.1, 0.5) for i in range(26, 39) for o in ("normal", "flipped")])["works"]
    assert not judge(many[:50] + [row(i, o, 0.1, 0.5) for i in range(25, 39) for o in ("normal", "flipped")])["works"]
    print("selftest OK: edges 0.5 / 0.15 inclusive, both numberings, 26 of 39")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    rows = [json.loads(x) for x in Path(args.file).read_text(encoding="utf-8").splitlines() if x.strip()]
    exploratory = any(r.get("system", "none") != "none" or r.get("calibrated") for r in rows)
    if not exploratory:                     # v1: the committed rule
        return show(judge(rows))
    print(f"== {rows[0].get('tag')}: system {rows[0].get('system')}, uncalibrated ==")
    show(judge(rows), gate=False)
    if rows[0].get("calibrated"):
        print(f"\n== {rows[0].get('tag')}: calibrated (content-free {', '.join(map(repr, ('N/A', '', '[MASK]')))}) ==")
        show(judge(rows, "position_cal"), gate=False, factor=True)


if __name__ == "__main__":
    main()
