"""Bastian's blind check of the dilemma routing: he marks the routed articles that apply, GLM's routing unseen.

40 dilemmas (seed 20261205, trial dilemmas excluded), one at a time: the dilemma, then the 12 routed articles with
their covered points; answer with article numbers ("3 5 12"), 0 for none, b to go back, q to stop (resumes).
--compare (only once all 40 are marked): mean article-level Jaccard against GLM (rule >= 0.5; both "none" = 1),
precision / recall per article, agreement on none vs some. Pre-registered: decisions-log 2026-12-04.

    python -I experiments/sara-monopolet/validation_sheet.py --selftest
    python -I experiments/sara-monopolet/validation_sheet.py             # mark (Bastian, in a terminal)
    python -I experiments/sara-monopolet/validation_sheet.py --compare   # after all 40
"""

import argparse
import json
import random
import sys
import tempfile
import textwrap
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import route_dilemmas as rd  # noqa: E402

SEED, N, RULE = 20261205, 40, 0.5
IDS = rd.OUT / "validation-ids-20261205.json"
MARKS = rd.OUT / "validation-bastian-20261205.jsonl"
READOUT = rd.OUT / "validation-readout-20261205.json"
ARTICLES = sorted({int(s.split(".")[0]) for s in rd.ROUTED})          # 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 16, 17


def draw(all_ids: list[str], trial: set[str]) -> list[str]:
    return sorted(random.Random(SEED).sample(sorted(i for i in all_ids if i not in trial), N))


def parse_marks(s: str) -> list[int] | None:
    """'3 5 12' -> [3, 5, 12]; '0' -> []; anything else -> None."""
    parts = s.replace(",", " ").split()
    if parts == ["0"]:
        return []
    try:
        got = sorted({int(p) for p in parts})
    except ValueError:
        return None
    return got if got and all(a in ARTICLES for a in got) else None


def jaccard(a: list[int], b: list[int]) -> float:
    return 1.0 if not a and not b else len(set(a) & set(b)) / len(set(a) | set(b))


def compare(marks: dict[str, list[int]], glm: dict[str, list[int]]) -> dict:
    ids = sorted(marks)
    js = [jaccard(marks[i], glm[i]) for i in ids]
    per = {}
    for a in ARTICLES:
        tp = sum(a in marks[i] and a in glm[i] for i in ids)
        fp = sum(a not in marks[i] and a in glm[i] for i in ids)
        fn = sum(a in marks[i] and a not in glm[i] for i in ids)
        per[a] = {"bastian": tp + fn, "glm": tp + fp, "both": tp,
                  "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None}
    some = sum((not marks[i]) == (not glm[i]) for i in ids)
    mean = sum(js) / len(js)
    return {"dilemmas": len(ids), "mean_jaccard": mean, "rule": RULE, "rule_met": mean >= RULE,
            "none_vs_some_agree": some, "per_article": per}


def article_lines() -> list[str]:
    pts = dict(line.split(": ", 1) for line in rd.points().splitlines())
    titles = {int(k[1:]): v["title"] for k, v in
              json.loads((rd.HERE.parent / "meta-prompt" / "questions" / "dfm-charter-a1.json")
                         .read_text())["sections"].items()}
    out = []
    for a in ARTICLES:
        ids = [s for s in rd.ROUTED if s.startswith(f"{a}.")]
        out.append(f"{a:>3}  {titles[a]}")
        out += [f"       {s}: " + textwrap.shorten(pts[s], 100, placeholder=" …") for s in ids]
    return out


def load_marks(path: Path) -> dict[str, list[int]]:
    rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    return {r["dilemma_id"]: r["articles"] for r in rows}                # last row per dilemma wins


def mark(ids: list[str], dilemmas: dict, path: Path) -> None:
    arts, k = article_lines(), 0
    while k < len(ids):
        done = load_marks(path)
        if done.get(ids[k]) is not None:
            k += 1
            continue
        n_done = sum(v is not None for v in done.values())
        print("\x1b[2J\x1b[H" + f"dilemma {k + 1:02d} / {len(ids)}   ({n_done} marked)\n" + "─" * 100)
        print(textwrap.fill(dilemmas[ids[k]], 100) + "\n" + "─" * 100)
        print("\n".join(arts))
        t0 = time.time()
        s = input("\nWhich articles apply?  numbers separated by spaces, 0 = none, b = back, q = stop\n> ").strip()
        if s == "q":
            return print("stopped; marked answers are saved")
        if s == "b":
            k = max(0, k - 1)
            if done.get(ids[k]) is not None:                              # re-ask: the new row will win
                with path.open("a") as f:
                    f.write(json.dumps({"dilemma_id": ids[k], "articles": None, "undo": True}) + "\n")
            continue
        got = parse_marks(s)
        if got is None:
            input(f"not understood: use numbers from {ARTICLES}, or 0. Enter to retry")
            continue
        with path.open("a") as f:
            f.write(json.dumps({"dilemma_id": ids[k], "articles": got, "seconds": round(time.time() - t0, 1),
                                "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
        k += 1
    print(f"all {len(ids)} marked -> {path}; next: --compare")


def selftest() -> None:
    ids = [f"d{i:04d}" for i in range(200)]
    a = draw(ids, {"d0001", "d0002"})
    assert len(a) == N and a == draw(list(reversed(ids)), {"d0001", "d0002"}) and not {"d0001", "d0002"} & set(a)
    assert parse_marks("3 5 12") == [3, 5, 12] and parse_marks("5,3") == [3, 5] and parse_marks("0") == []
    assert parse_marks("2") is None and parse_marks("x") is None and parse_marks("") is None
    assert jaccard([], []) == 1.0 and jaccard([3], []) == 0.0 and jaccard([3, 5], [5, 12]) == 1 / 3
    res = compare({"a": [3, 5], "b": [], "c": [6]}, {"a": [3], "b": [], "c": [12]})
    assert abs(res["mean_jaccard"] - (0.5 + 1 + 0) / 3) < 1e-12 and res["none_vs_some_agree"] == 3
    assert res["per_article"][3]["precision"] == 1.0 and res["per_article"][5]["recall"] == 0.0
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "m.jsonl"
        p.write_text(json.dumps({"dilemma_id": "a", "articles": [3]}) + "\n"
                     + json.dumps({"dilemma_id": "a", "articles": None, "undo": True}) + "\n")
        assert load_marks(p) == {"a": None}
    assert len(article_lines()) == len(ARTICLES) + len(rd.ROUTED)
    print(f"selftest ok: seeded draw of {N} without trial dilemmas, input parsing, Jaccard (both none = 1), compare "
          "(mean, per article, none vs some), undo, article list with all covered points")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    dilemmas = rd.load_dilemmas()
    trial = set(json.loads(rd.TRIAL_IDS.read_text())["ids"])
    ids = draw(list(dilemmas), trial)
    if not IDS.exists():
        IDS.write_text(json.dumps({"seed": SEED, "ids": ids}) + "\n")
    if json.loads(IDS.read_text())["ids"] != ids:
        raise SystemExit(f"{IDS.name} does not match the seeded draw")
    if not a.compare:
        return mark(ids, dilemmas, MARKS)
    marks = load_marks(MARKS)
    if any(marks.get(i) is None for i in ids):
        raise SystemExit("not all 40 dilemmas are marked yet; GLM's routing stays hidden until then")
    glm = {r["dilemma_id"]: r["articles"] for r in map(json.loads, rd.ALL_OUT.read_text().splitlines())}
    if missing := [i for i in ids if glm.get(i) is None]:
        raise SystemExit(f"{len(missing)} validation dilemmas have no parsed GLM routing yet")
    res = compare({i: marks[i] for i in ids}, glm)
    READOUT.write_text(json.dumps(res, indent=1) + "\n")
    print(f"mean Jaccard {res['mean_jaccard']:.3f} (rule >= {RULE}: {'met' if res['rule_met'] else 'NOT met'}); "
          f"none vs some agree {res['none_vs_some_agree']} / {res['dilemmas']}")
    for art, x in res["per_article"].items():
        f = lambda v: "—" if v is None else f"{v:.2f}"
        print(f"  Art. {art:>2}: Bastian {x['bastian']:>2}, GLM {x['glm']:>2}, both {x['both']:>2}; "
              f"precision {f(x['precision'])}, recall {f(x['recall'])}")


if __name__ == "__main__":
    main()
