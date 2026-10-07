"""M's charter questions inside DFM_KEEP, as a sheet for Bastian to mark.

One proposed base run per article: the complete run with the most kept
questions, earliest on a tie. Each question shows its sub-article, scope, kind,
violation example and the verbatim source, with boxes for the four review
rules. Marks are copied into review.py's REVIEW_DFM by hand.

    python review_sheet.py
    python review_sheet.py --runs data/verification/meta-prompt-dfm-20261007.jsonl
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import review
import run_m
from lib import paths

HERE = Path(__file__).resolve().parent
RUNS = paths.VERIFICATION / "meta-prompt-dfm-20261007.jsonl"
BOXES = "[ ] keep · [ ] fix scope → · [ ] drop (wording) · [ ] ask Lukas"


def kept(rec: dict, n: int) -> list[tuple[dict, list[str], str]]:
    src = {r["id"]: r["source"] for r in rec["parsed"]["requirements"]}
    out = []
    for q in rec["parsed"]["questions"]:
        where = run_m.locate(src[q["requirement"]], n)
        if review.DFM_KEEP & set(where):
            out.append((q, where, src[q["requirement"]]))
    return out


def complete(rec: dict) -> bool:
    c = rec["checks"] or {}
    return (rec["state"] == "ok" and rec["parsed"] is not None
            and rec["finish_reason"] == "stop" and c.get("ok", False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RUNS))
    args = ap.parse_args()
    runs = Path(args.runs)

    by_art = defaultdict(list)
    for line in runs.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("doc") == "dfm" and r["m_sha"].startswith(review.M_SHA) and complete(r):
            by_art[r["section"]].append(r)

    lines = [f"# Review — M's questions on the DFM charter ({runs.name})", "",
             "Rules: fix a scope only where the text contradicts it; drop a question "
             "that demands wording, not behaviour; meaning questions go to Lukas; "
             "keep everything else. Questions from one requirement are candidates "
             "for `linked`.", ""]
    total = 0
    for n in run_m.DOCS["dfm"]["sections"]:
        recs = sorted(by_art[n], key=lambda r: (-len(kept(r, n)), r["run"]))
        if not recs:
            lines += [f"## Article {n} — NO COMPLETE RUN", ""]
            continue
        base = recs[0]
        others = ", ".join(f"run {r['run']}: {len(kept(r, n))}" for r in recs[1:])
        qs = kept(base, n)
        total += len(qs)
        lines += [f"## Article {n} of the DFM Model Charter: {base['title']}", "",
                  f"Base: run {base['run']}, {len(qs)} kept of "
                  f"{len(base['parsed']['questions'])} · other runs kept {others or '-'}", ""]
        for q, where, source in qs:
            lines += [f"### {', '.join(where)} · {q['id']} ({q['requirement']}) · {q['kind']}", "",
                      f"**{q['question']}**", "",
                      f"- applies when: {q['applies_when']}",
                      f"- violation: {q['violation']}"]
            if q.get("clarification"):
                lines.append(f"- clarification: {q['clarification']}")
            lines += [f"- source: > {source}", "", BOXES, "", "Note: ", ""]
    lines.insert(1, f"\n{total} questions in {len(run_m.DOCS['dfm']['sections'])} articles.")

    out = HERE / "review" / f"dfm-charter-{runs.stem}.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{total} questions -> {out}")


if __name__ == "__main__":
    main()
