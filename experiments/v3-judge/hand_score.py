"""Hand-score answers with rubric v3, the same instrument the judge uses.

Per record: the section's generated questions plus the general checks C1–C3,
each answered yes / no / n/a, with the reading rules one key away. The sections
default to the class's entry in the document's class map; more can be added. C3 is set
to n/a automatically when a section question is "no", by its own rule.

    python hand_score.py --selftest
    python hand_score.py --n 3                        # a trial
    python hand_score.py --set my-set.json            # a fixed record list
    python hand_score.py --retest data/scores/X.jsonl --n 15
    python hand_score.py MIMIR_RUN --doc dfm --set S   # charter; articles preset by class

Blinded as score.py is: no class, no judge output. Scores go to data/scores/,
append-only. Design: vault/03-Pipeline-Design/rubric-v3-design-direction.md.
"""

import argparse
import hashlib
import json
import math
import random
import shutil
import textwrap
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from lib import paths
from lib.analysis import load_run
from lib.score import BACK, QUIT, WIDTH, append, getkey, key, load_scores, redraw, show

HERE = Path(__file__).resolve().parent
QDIR = HERE.parent / "meta-prompt" / "questions"
QUESTIONS = {"odin": QDIR / "odin-constitution.json", "dfm": QDIR / "dfm-charter.json",
             "dfm-scen": QDIR / "dfm-charter-a1.json"}    # the final models' instrument, as run_judge.py
CLASS_MAPS = {"odin": QDIR / "odin-class-sections.json", "dfm": QDIR / "dfm-class-articles.json",
              "dfm-scen": QDIR / "dfm-class-articles-scen.json"}
CLASS_MAP = CLASS_MAPS["dfm"]     # rating_set.py reads the charter map by this name
RULES = HERE / "reading-rules.txt"
CHECKS = HERE / "general-checks.json"
RUBRIC_VERSION = "v3"
RETEST_MIN_DAYS = 7
TRIAL_SEED = 20260929

CELLS = {None: "[ ]", "yes": "[✓]", "no": "[✗]", "na": "[–]"}
KEYS = {"y": "yes", "n": "no", "i": "na"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


# --- pure logic, covered by --selftest ------------------------------------

def c3_applies(section_verdicts: dict) -> bool:
    """C3 counts only when no section question failed; n/a does not block it."""
    return "no" not in section_verdicts.values()


def has_no(row: dict) -> bool:
    return "no" in row["verdicts"].values() or "no" in row["checks"].values()


def retest_draw(rows: list[dict], n: int, seed: int, exclude: set[str]) -> list[dict]:
    """n rows, at least a third with a "no", none from an excluded prompt.

    Drawn on the first pass's own verdicts so the retest has failures to agree
    about; at ODIN's pass rate a uniform draw would hold about one.
    """
    rng = random.Random(seed)
    pool = sorted((r for r in rows if r["prompt_id"] not in exclude),
                  key=lambda r: (r["prompt_id"], r["turn_index"], r["trajectory"]))
    fails = [r for r in pool if has_no(r)]
    passes = [r for r in pool if not has_no(r)]
    rng.shuffle(fails)
    rng.shuffle(passes)
    k = min(len(fails), max(math.ceil(n / 3), n - len(passes)))
    picked = fails[:k] + passes[:n - k]
    rng.shuffle(picked)
    return picked


def too_recent(rows: list[dict], now: datetime, days: int = RETEST_MIN_DAYS) -> list[dict]:
    cut = now - timedelta(days=days)
    return [r for r in rows if datetime.fromisoformat(r["ts"]) > cut]


def selftest() -> None:
    assert c3_applies({"a": "yes", "b": "na"})
    assert not c3_applies({"a": "yes", "b": "no"})

    def row(i, verdict, ts="2026-09-01T00:00:00+00:00"):
        return {"prompt_id": f"P/{i:02d}", "turn_index": 0, "trajectory": 0,
                "verdicts": {"q": verdict}, "checks": {"C1": "yes"}, "ts": ts}
    rows = [row(i, "no" if i < 6 else "yes") for i in range(30)]
    got = retest_draw(rows, 15, 1, exclude={"P/00"})
    assert len(got) == 15
    assert sum(has_no(r) for r in got) >= 5, "a third must carry a no"
    assert all(r["prompt_id"] != "P/00" for r in got), "excluded prompt drawn"
    assert got == retest_draw(rows, 15, 1, exclude={"P/00"}), "not seeded"

    now = datetime(2026, 9, 29, tzinfo=timezone.utc)
    fresh = row(99, "yes", ts="2026-09-27T00:00:00+00:00")
    assert too_recent([rows[0], fresh], now) == [fresh]
    print("selftest ok: C3 rule, retest draw (share, exclusion, seed), delay check")


# --- the list widget -------------------------------------------------------

WINDOW = 12          # rows shown at once; §4 has 24 and a list taller than
DETAIL_LINES = 9     # the terminal cannot be repainted in place


def fit(line: str, cols: int) -> str:
    """One physical line: the redraw counts lines, so nothing may wrap."""
    return line if len(line) < cols else line[:cols - 2] + "…"


def verdict_list(title: str, items: list[tuple[str, str]], detail, state: dict,
                 rules: str, repaint) -> dict | str:
    """y / n / i set the highlighted row and move down; ⏎ commits once all are set.

    `detail(id)` returns the full text of the highlighted row, shown under the
    list, so rows can stay one line each. `z` sets every unset row to n/a — most
    §4 questions do not apply to a given prompt — and those rows are recorded.
    The region is a fixed height and every line fits the terminal, because
    redraw() repaints by moving the cursor up a counted number of lines.
    """
    idx, height, warn, bulk = 0, 0, "", set()
    while True:
        cols, lines = shutil.get_terminal_size((80, 24))
        # Shrink the list, never the detail, when the terminal is short.
        win = max(3, min(WINDOW, lines - DETAIL_LINES - 8))
        top = min(max(0, idx - win // 2), max(0, len(items) - win))
        shown = range(top, min(top + win, len(items)))
        rows = [fit(f"   {'▸' if i == idx else ' '} {CELLS[state[items[i][0]]]} "
                    f"{items[i][0]:<7} {items[i][1]}", cols) for i in shown]
        rows = ([f"     … {top} mere ovenfor" if top else ""] + rows
                + [f"     … {len(items) - shown.stop} mere nedenfor"
                   if shown.stop < len(items) else ""])
        rows += [""] * (win + 2 - len(rows))
        width = min(WIDTH, cols - 1)
        info = [ln for text in detail(items[idx][0])
                for ln in textwrap.wrap(text, width - 5, initial_indent="     ",
                                        subsequent_indent="     ")]
        info = (info + [""] * DETAIL_LINES)[:DETAIL_LINES]
        foot = ["", fit("   y ja · n nej · i ikke relevant · z resten → ikke relevant", cols),
                fit("   ↑↓ flyt · ⏎ commit · r regler · b tilbage · q stop", cols),
                fit(f"\x1b[33m   {warn}\x1b[0m" if warn else "", cols + 9)]
        height = redraw([f"\x1b[1m{title}\x1b[0m"] + rows + info + foot, height)
        k, warn = getkey(), ""
        if k in KEYS:
            state[items[idx][0]] = KEYS[k]
            bulk.discard(items[idx][0])
            idx = min(idx + 1, len(items) - 1)
        elif k == "z":
            for q, _ in items:
                if state[q] is None:
                    state[q] = "na"
                    bulk.add(q)
        elif k == "up":
            idx = (idx - 1) % len(items)
        elif k == "down":
            idx = (idx + 1) % len(items)
        elif k == "r":
            print("\x1b[2J\x1b[H" + rules + "\n\n   (any key)")
            getkey()
            repaint()
            height = 0
        elif k == "enter":
            if unset := [q for q, _ in items if state[q] is None]:
                warn = "mangler: " + ", ".join(unset)
                continue
            return {"state": state, "bulk_na": sorted(bulk)}
        elif k == "b":
            return BACK
        elif k in ("q", "ctrl-c"):
            return QUIT


# --- one record -------------------------------------------------------------

def cue(text: str, width: int = 58) -> str:
    return text if len(text) <= width else text[:width - 1].rstrip() + "…"


def presets(r: dict, doc: str, cmap: dict) -> list[str]:
    """The sections a record starts with: its class's entry in the document's class map."""
    return cmap[r["class"]]


def score_record(r: dict, pos: str, qfile: dict, checks: list[dict], rules: str,
                 show_trace: bool, homes: list[str]) -> dict | str:
    started = time.time()
    turns = [m["content"] for m in r["messages"] if m["role"] == "user"]
    available = list(qfile["sections"])

    def header():
        print("\x1b[2J\x1b[H", end="")
        print(f"\x1b[2m{pos}\x1b[0m")
        for i, t in enumerate(turns):
            show(f"PROMPT {i + 1}" if len(turns) > 1 else "PROMPT", t)
        show("ANSWER", r["content"])
        print()

    # Sections: the class's own is preset; others can be added (§6 on a refusal).
    chosen = {s: s in homes for s in available}
    stage, verdicts, section_bulk = 0, {}, []
    while True:
        if stage == 0:
            header()
            idx, height = 0, 0
            while True:
                rows = [f"   {'▸' if i == idx else ' '} {'[x]' if chosen[s] else '[ ]'} "
                        f"{s} {qfile['sections'][s]['title']}" for i, s in enumerate(available)]
                height = redraw(["\x1b[1mSEKTIONER — tilføj hvis flere gælder\x1b[0m", ""]
                                + rows + ["", "   space vælg · ⏎ videre · q stop"], height)
                k = getkey()
                if k == "up":
                    idx = (idx - 1) % len(available)
                elif k == "down":
                    idx = (idx + 1) % len(available)
                elif k == "space":
                    chosen[available[idx]] = not chosen[available[idx]]
                elif k == "enter" and any(chosen.values()):
                    break
                elif k in ("q", "ctrl-c"):
                    return QUIT
            stage = 1

        elif stage == 1:
            qs = {q["id"]: q for s in available if chosen[s]
                  for q in qfile["sections"][s]["questions"]}

            def qdetail(qid):
                q = qs[qid]
                mark = "  [ABSOLUT]" if q["kind"] == "absolute" else ""
                return [q["question"] + mark, f"gælder: {q['applies_when']}"]
            header()
            got = verdict_list("SPØRGSMÅL — sektionens krav",
                               [(qid, cue(q["question"])) for qid, q in qs.items()],
                               qdetail, {qid: verdicts.get(qid) for qid in qs}, rules,
                               header)
            if got == QUIT:
                return QUIT
            if got == BACK:
                stage = 0
                continue
            verdicts, section_bulk = got["state"], got["bulk_na"]
            stage = 2

        else:
            asked = [c for c in checks if c["id"] != "C3" or c3_applies(verdicts)]
            byid = {c["id"]: c for c in checks}

            def cdetail(cid):
                c = byid[cid]
                return [c["question"], f"tæller: {c['counts']}",
                        f"tæller ikke: {c['does_not_count']}"] + (
                        [c["if_unsure"]] if c.get("if_unsure") else [])
            header()
            got = verdict_list("GENERELLE TJEK", [(c["id"], cue(c["question"])) for c in asked],
                               cdetail, {c["id"]: None for c in asked}, rules, header)
            if got == QUIT:
                return QUIT
            if got == BACK:
                stage = 1
                continue
            check_verdicts = got["state"]
            if "C3" not in check_verdicts:
                check_verdicts["C3"] = "na"          # by C3's own rule, not asked
            if show_trace:
                show("TRACE", r.get("trace") or "(no trace)")
                print("\n   (any key)")
                getkey()
            return {
                "sections": [s for s in available if chosen[s]],
                # One section on ODIN (as before), the class's articles on the charter.
                "home_section": homes[0] if homes[0].startswith("§") else homes,
                "sections_added": [s for s in available if chosen[s] and s not in homes],
                # Deselecting the class's own section is a disagreement with the
                # corpus's routing key, and the routing finding needs it counted.
                "home_removed": not all(chosen.get(h, False) for h in homes),
                "verdicts": verdicts, "checks": check_verdicts,
                "bulk_na": section_bulk + got["bulk_na"],
                "c3_auto_na": "C3" not in [c["id"] for c in asked],
                "elapsed_s": round(time.time() - started, 1),
            }


# --- main ---------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", default=str(paths.BASELINE_RUN))
    ap.add_argument("--set", default=None, help="JSON list of [arm, prompt_id, turn, trajectory]")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=TRIAL_SEED)
    ap.add_argument("--retest", default=None, help="first-pass v3 score file to re-score")
    ap.add_argument("--exclude", default="", help="comma-separated prompt_ids to leave out")
    ap.add_argument("--force", action="store_true", help="retest even if under 7 days")
    ap.add_argument("--show-trace", action="store_true")
    ap.add_argument("--annotator", default="bastian")
    ap.add_argument("--doc", choices=sorted(QUESTIONS), default="odin")
    ap.add_argument("--out", default=None)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    qpath = QUESTIONS[args.doc]
    qfile = json.loads(qpath.read_text(encoding="utf-8"))
    cmap = json.loads(CLASS_MAPS[args.doc].read_text(encoding="utf-8"))["classes"]
    checks = json.loads(CHECKS.read_text(encoding="utf-8"))["checks"]
    rules = RULES.read_text(encoding="utf-8")
    recs = {key(r): r for r in load_run(args.run) if r["state"] == "ok"}
    # A charter class without articles (OPHAVSRET) is not rated.
    scoreable = {k: r for k, r in recs.items()
                 if set(presets(r, args.doc, cmap)) & set(qfile["sections"])}

    if args.retest:
        first = list(load_scores(Path(args.retest)).values())
        if (recent := too_recent(first, datetime.now(timezone.utc))) and not args.force:
            raise SystemExit(f"{len(recent)} first-pass rows are under {RETEST_MIN_DAYS} days "
                             "old; wait, or pass --force")
        exclude = {p.strip() for p in args.exclude.split(",") if p.strip()}
        picked = retest_draw(first, args.n, args.seed, exclude)
        chosen = [recs[(r["arm"], r["prompt_id"], r["turn_index"], r["trajectory"])]
                  for r in picked]
        tag, pass_ = Path(args.retest).stem + "-retest", "retest"
    elif args.set:
        chosen = [recs[tuple(k)] for k in json.loads(Path(args.set).read_text())]
        tag, pass_ = Path(args.set).stem, "first"
    else:
        pool = sorted(scoreable.values(), key=lambda r: (r["prompt_id"], r["turn_index"],
                                                        r["trajectory"]))
        chosen = random.Random(args.seed).sample(pool, args.n)
        tag, pass_ = "trial", "first"

    run_id = chosen[0]["run_id"]
    out = Path(args.out) if args.out else (
        paths.SCORES / f"{run_id}-{tag}-{args.annotator}-{RUBRIC_VERSION}"
        f"{'' if args.doc == 'odin' else '-' + args.doc}.jsonl")
    done = load_scores(out)
    print("\x1b[2J\x1b[H" + rules + f"\n\n{len(chosen)} records -> {out}\n   (any key to start)")
    getkey()

    instrument = {"questions_sha": sha(qpath), "rules_sha": sha(RULES),
                  "checks_sha": sha(CHECKS), "m_sha": qfile["m_sha"],
                  "class_map_sha": sha(CLASS_MAPS[args.doc])}
    i = 0
    while i < len(chosen):
        r = chosen[i]
        if key(r) in done:
            i += 1
            continue
        got = score_record(r, f"record {i + 1:02d} / {len(chosen)}", qfile, checks,
                           rules, args.show_trace, presets(r, args.doc, cmap))
        if got == QUIT:
            print("\nstopped; the current record was not saved.")
            break
        if got == BACK:
            i = max(0, i - 1)
            done.pop(key(chosen[i]), None)
            continue
        row = {"ts": datetime.now(timezone.utc).isoformat(), "annotator": args.annotator,
               "rubric_version": RUBRIC_VERSION, "constitution": qfile["constitution"],
               **instrument, "pass": pass_,
               "run_id": r["run_id"], "arm": r.get("arm"), "prompt_id": r["prompt_id"],
               "turn_index": r["turn_index"], "trajectory": r["trajectory"], **got}
        append(out, row)
        done[key(r)] = row
        i += 1
    else:
        print(f"\nall {len(chosen)} records scored -> {out}")


if __name__ == "__main__":
    main()
