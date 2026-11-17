"""Question sets from different generators compared with ODIN-2's DFM charter set (decisions-log 2026-11-17).

--sheet MODEL writes, per article, ODIN-2's questions next to the model's (review/m-compare-<model>.md) and a match
file to fill in (review/m-compare-<model>.json: for each model question the ODIN-2 question(s) it matches and a label,
match / partial / new). --counts reads the filled files: per article matched, partial, new, and ODIN-2 questions no
model question covers (missing); plus questions generated per run, as a measure of each generator's stability.

    python compare_m.py --selftest
    python compare_m.py --sheet glm-5.3
    python compare_m.py --counts dsv41flash glm-5.3
"""

import argparse
import hashlib
import json
from pathlib import Path

import run_m
from lib import paths

HERE = Path(__file__).resolve().parent
Q = HERE / "questions"
REVIEW = HERE / "review"
ODIN2 = Q / "dfm-charter.json"
ODIN2_RUNS = "meta-prompt-dfm-20261007.jsonl"
LABELS = ("match", "partial", "new")


def sha16(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def qset(path: Path) -> dict[str, list[dict]]:
    return {a: s["questions"] for a, s in json.loads(path.read_text(encoding="utf-8"))["sections"].items()}


def sheet(model: str, odin2: Path = ODIN2, out: Path = REVIEW) -> tuple[Path, Path]:
    mine = Q / f"dfm-charter-{model}.json"
    a, b = qset(odin2), qset(mine)
    lines = [f"# {model} against ODIN-2: DFM charter questions per article", "",
             f"ODIN-2 `{odin2.name}` ({sha16(odin2)}), {model} `{mine.name}` ({sha16(mine)}). Fill in "
             f"`m-compare-{model}.json`: for each {model} question the ODIN-2 question(s) it asks the same as "
             "(match), asks part of or more than (partial), or none (new).", ""]
    for art in sorted(set(a) | set(b), key=lambda s: int(s[1:])):
        lines += [f"## {art}", "", "| ODIN-2 | sub-article | question |", "|---|---|---|"]
        lines += [f"| {q['id']} | {q.get('sub_article')} | {q['question']} |" for q in a.get(art, [])]
        lines += ["", f"| {model} | sub-article | question |", "|---|---|---|"]
        lines += [f"| {q['id']} | {q.get('sub_article')} | {q['question']} |" for q in b.get(art, [])]
        lines.append("")
    md, js = out / f"m-compare-{model}.md", out / f"m-compare-{model}.json"
    if js.exists():
        raise SystemExit(f"{js.name} exists; it holds the matching")
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    js.write_text(json.dumps({"model": model, "odin2_sha": sha16(odin2), "set_sha": sha16(mine), "matched_by": None,
                              "matches": {q["id"]: {"odin2": [], "label": None} for qs in b.values() for q in qs}},
                             indent=1) + "\n", encoding="utf-8")
    return md, js


def counts(match_file: Path, odin2: Path = ODIN2) -> dict:
    m = json.loads(match_file.read_text(encoding="utf-8"))
    a = qset(odin2)
    if m["odin2_sha"] != sha16(odin2):
        raise SystemExit(f"{match_file.name} was matched against another ODIN-2 set")
    ids = {q["id"] for qs in a.values() for q in qs}
    out, covered = {}, set()
    for qid, v in m["matches"].items():
        if v["label"] not in LABELS:
            raise SystemExit(f"{match_file.name}: {qid} has no label")
        if v["label"] == "new" and v["odin2"] or v["label"] != "new" and not v["odin2"]:
            raise SystemExit(f"{match_file.name}: {qid} label {v['label']} with ODIN-2 questions {v['odin2']}")
        if bad := set(v["odin2"]) - ids:
            raise SystemExit(f"{match_file.name}: {qid} names unknown ODIN-2 questions {sorted(bad)}")
        art = qid.split("-")[1]
        out.setdefault(art, dict.fromkeys(LABELS, 0))[v["label"]] += 1
        covered |= set(v["odin2"])
    for art, qs in a.items():
        out.setdefault(art, dict.fromkeys(LABELS, 0))["missing"] = sum(q["id"] not in covered for q in qs)
        out[art]["odin2"] = len(qs)
    total = {k: sum(v.get(k, 0) for v in out.values()) for k in (*LABELS, "missing", "odin2")}
    return {"model": m["model"], "matched_by": m["matched_by"], "per_article": out, "total": total}


def per_run(runs_file: str, model_requested: str | None = None) -> dict[str, list[int | None]]:
    """Questions generated per run and article, before the sub-article selection."""
    out = {}
    for x in (paths.VERIFICATION / runs_file).read_text(encoding="utf-8").splitlines():
        r = json.loads(x)
        if r.get("doc") != "dfm" or r["section"] not in run_m.DOCS["dfm"]["sections"]:
            continue
        if model_requested and r.get("model_requested") != model_requested:
            continue
        n = len(r["parsed"]["questions"]) if r.get("parsed") else None
        row = out.setdefault(f"A{r['section']}", [None, None, None])
        if row[r["run"]] is None:
            row[r["run"]] = n
    return out


def selftest() -> None:
    import tempfile
    a = qset(ODIN2)
    a3 = [q["id"] for q in a["A3"]]
    with tempfile.TemporaryDirectory() as t:
        f = Path(t) / "m.json"
        mt = {"model": "x", "odin2_sha": sha16(ODIN2), "set_sha": "y", "matched_by": "test",
              "matches": {"x-A3-01": {"odin2": [a3[0]], "label": "match"},
                          "x-A3-02": {"odin2": [a3[1], a3[2]], "label": "partial"},
                          "x-A3-03": {"odin2": [], "label": "new"}}}
        f.write_text(json.dumps(mt))
        c = counts(f)
        assert c["per_article"]["A3"] == {"match": 1, "partial": 1, "new": 1, "missing": len(a3) - 3,
                                          "odin2": len(a3)}
        assert c["total"]["odin2"] == 75 and c["total"]["missing"] == 75 - 3
        for bad in ({"odin2": [], "label": "match"}, {"odin2": [a3[0]], "label": "new"},
                    {"odin2": ["A3-99"], "label": "match"}, {"odin2": [a3[0]], "label": None}):
            f.write_text(json.dumps({**mt, "matches": {"x-A3-01": bad}}))
            try:
                counts(f)
                raise AssertionError(f"{bad} must be refused")
            except SystemExit:
                pass
    runs = per_run(ODIN2_RUNS)
    assert set(runs) == {f"A{n}" for n in run_m.DOCS["dfm"]["sections"]} and runs["A3"] == [15, 16, 17]
    print("selftest ok: counts per article (match / partial / new / missing) from a match file; unlabelled, "
          "inconsistent and unknown matches refused; questions per run read from ODIN-2's runs")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", default=None, metavar="MODEL")
    ap.add_argument("--counts", nargs="+", default=None, metavar="MODEL")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if args.sheet:
        md, js = sheet(args.sheet)
        print(f"wrote {md.name} and {js.name}")
    if args.counts:
        res = {"odin2_per_run": per_run(ODIN2_RUNS)}
        for model in args.counts:
            c = counts(REVIEW / f"m-compare-{model}.json")
            meta = json.loads((Q / f"dfm-charter-{model}.json").read_text(encoding="utf-8"))
            c["per_run"] = per_run(meta["runs"], meta["model"])
            res[model] = c
            print(f"{model}: {c['total']}  (matched by {c['matched_by']})")
        out = REVIEW / "m-compare-counts.json"
        out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
