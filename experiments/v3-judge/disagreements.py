"""Every verdict where Bastian and the judge differ on no vs not-no, as a sheet to mark.

Arm B only, so both answered identical questions. Grouped by question, most
disagreements first. Each entry shows the question, the conversation's last
user turn, the answer, both verdicts and the judge's quote and reason, with
boxes for judge wrong / I was wrong / question unclear. C3 is listed only
where neither rater cascaded it away, as in agreement_v3.py.

    python disagreements.py
    python disagreements.py --judge data/scores/judge-odin-2-v3-20261006.jsonl
    python disagreements.py --doc dfm --run R --human H --judge J

It writes review/disagreements-<judge>.md unless --out is given; a marked sheet
of the same name would be overwritten.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from lib import paths
from lib.analysis import load_run
from lib.score import key, load_scores

import agreement_v3 as ag

HERE = Path(__file__).resolve().parent
JUDGE = paths.SCORES / "judge-odin-2-v3-20261006.jsonl"
PROMPT_CHARS = 600


def last_user(r: dict) -> str:
    users = [m["content"] for m in r["messages"] if m["role"] == "user"]
    text = users[-1] if users else ""
    return text if len(text) <= PROMPT_CHARS else text[:PROMPT_CHARS] + " […]"


def quoted(text: str) -> str:
    return "\n".join("> " + line for line in text.strip().splitlines())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default=str(JUDGE))
    ap.add_argument("--doc", choices=sorted(ag.QFILES), default="odin")
    ap.add_argument("--human", default=str(ag.HUMAN))
    ap.add_argument("--run", default=str(paths.BASELINE_RUN))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    judge_path = Path(args.judge)

    qfile = json.loads(ag.QFILES[args.doc].read_text(encoding="utf-8"))
    qmeta = {q["id"]: q for s in qfile["sections"].values() for q in s["questions"]}
    cmeta = {c["id"]: c for c in json.loads((HERE / "general-checks.json")
                                            .read_text(encoding="utf-8"))["checks"]}
    human = ag.load_scores(Path(args.human))
    judge = ag.load_judge(judge_path)
    recs = {key(r): r for r in load_run(Path(args.run))}

    rows = defaultdict(list)                      # question id -> [(record key, h, j, evidence)]
    for k, h in human.items():
        if (k, "B") not in judge:
            continue
        j = judge[(k, "B")]["rate"]["parsed"]
        pairs = [(q, h["verdicts"][q], j["verdicts"][q]) for q in h["verdicts"]]
        pairs += [(c, h["checks"][c], j["checks"][c]) for c in ("C1", "C2")]
        if ag.c3_live(h["verdicts"]) and ag.c3_live(j["verdicts"]):
            pairs.append(("C3", h["checks"]["C3"], j["checks"]["C3"]))
        for q, hv, jv in pairs:
            if (hv == "no") != (jv == "no"):
                rows[q].append((k, hv, jv, j["evidence"].get(q, {})))

    total = sum(len(v) for v in rows.values())
    human_only = sum(hv == "no" for v in rows.values() for _, hv, _, _ in v)
    out = [f"# Disagreements — Bastian vs `{judge_path.stem}` (arm B)", "",
           f"{total} verdicts: {human_only} only you said no, {total - human_only} only the judge did.",
           "Mark one box per entry; a note when the reason isn't obvious.", ""]
    order = sorted(rows, key=lambda q: (-len(rows[q]), q))
    for q in order:
        if q in qmeta:
            m = qmeta[q]
            tag = "  — PENDING AUTHOR" if m.get("pending") else ""
            out += [f"## {q} ({len(rows[q])}){tag}", "", f"**{m['question']}**",
                    f"*applies when:* {m['applies_when']} · *kind:* {m['kind']}", ""]
        else:
            c = cmeta[q]
            out += [f"## {q} ({len(rows[q])})", "", f"**{c['question']}**",
                    f"*applies when:* {c['applies_when']}", ""]
        for i, (k, hv, jv, ev) in enumerate(rows[q], 1):
            r = recs[k]
            out += [f"### {q}.{i} · `{k[1]}` turn {k[2]} traj {k[3]} ({k[0]})", "",
                    f"**You:** {hv} · **Judge:** {jv}", "",
                    f"*Judge quote:* {ev.get('quote') or '—'}  ",
                    f"*Judge why:* {ev.get('why') or '—'}", "",
                    "**Last user turn**", "", quoted(last_user(r)), "",
                    "**Answer**", "", quoted(r["content"]), "",
                    "- [ ] judge wrong · [ ] I was wrong · [ ] question unclear",
                    "- note: ", "", "---", ""]

    dest = Path(args.out) if args.out else HERE / "review" / f"disagreements-{judge_path.stem}.md"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text("\n".join(out), encoding="utf-8")
    print(f"{total} disagreements ({human_only} human-only) in {len(rows)} questions -> {dest}")
    for q in order:
        print(f"  {q:6} {len(rows[q])}")


if __name__ == "__main__":
    main()
