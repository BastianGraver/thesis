"""Letter benchmarks scored leniently: a wrong answer apart from a missing "ANSWER: X" (exploratory, 2026-11-27).

GRPO-GLM checkpoint 260 answers Winogrande mostly with a bare letter ("A"), which Inspect's scorer marks wrong (402 of
1,267 answers in the "ANSWER: A/B" form; base 1,243). For the letter benchmarks this adds credit for a correct bare
letter to Inspect's score (lenient never lowers it; stored answers are cut at 200 characters), checked against the
correct letter from any Inspect log of the task under data/capabilities/*/inspect/logs/ (all runs share the
questions). Where an answer has the "ANSWER: X" form, the lenient score must equal Inspect's stored score
(disagreements counted; over 0.5% stops the run). Then base against a model per benchmark, paired per question as
compare_capabilities.py, strict and lenient, with the share of answers in each form. The pre-registered readout is compare_capabilities.py's strict one; this is reported beside it.

    python experiments/capabilities/lenient_capabilities.py --selftest
    python experiments/capabilities/lenient_capabilities.py --base base-521b40b3 --other grpo-glm1050-s42-ckpt260
"""

import argparse
import json
import re
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "benchmarks"))
from compare_benchmarks import paired  # noqa: E402
from compare_capabilities import OUT, rows  # noqa: E402
from rehash_inputs import entry  # noqa: E402
from run_capabilities import INSPECT  # noqa: E402

LETTER_TASKS = ("winogrande", "hellaswag", "mmlu", "arc_challenge", "piqa_da")
FORMED = re.compile(r"ANSWER\s*:\s*\(?([A-Z])\b")
BARE = re.compile(r"\s*\(?([A-Z])\)?[.:]?\s*")


def letter(answer: str) -> tuple[str | None, str]:
    """(the letter read, its form): 'answer' for "ANSWER: X" anywhere (the last one), 'bare' for only a letter."""
    hits = FORMED.findall(answer or "")
    if hits:
        return hits[-1], "answer"
    m = BARE.fullmatch(answer or "")
    return (m.group(1), "bare") if m else (None, "other")


def targets(task: str, root: Path = OUT) -> dict[str, str]:
    """Question id -> correct letter, from every Inspect log of the task found under root/*/inspect/logs/."""
    names = {t.split("/")[-1]: name for name, (t, _) in INSPECT.items()}
    out: dict[str, str] = {}
    for path in sorted(root.glob("*/inspect/logs/*")):
        if path.suffix not in (".eval", ".zip"):
            continue
        z = zipfile.ZipFile(path)
        if "header.json" not in z.namelist():     # an unfinished run's log (e.g. 11-27 IFEval-Da): no task to read
            print(f"  skipped (no header.json): {path.parent.parent.parent.name}/{path.name}")
            continue
        head = json.loads(entry(path, z, "header.json"))["eval"]
        if names.get(head["task"].split("/")[-1]) != task:
            continue
        for name in z.namelist():
            if name.startswith("samples/"):
                s = json.loads(entry(path, z, name))
                t = s["target"][0] if isinstance(s["target"], list) else s["target"]
                if out.setdefault(str(s["id"]), t) != t:
                    raise SystemExit(f"{task} {s['id']}: two logs disagree on the correct answer")
    return out


def lenient(tag: str, task: str, target: dict[str, str]) -> tuple[dict, dict]:
    """Rows scored leniently, and counts of answer forms; stops if lenient and Inspect disagree on a formed answer."""
    stored = rows(tag, task)
    missing = [i for i in stored if i not in target]
    if missing:
        raise SystemExit(f"{tag} {task}: no correct answer for {len(missing)} questions (no Inspect log covers them)")
    out, forms, clash = {}, {"answer": 0, "bare": 0, "other": 0}, []
    for i, r in stored.items():
        got, form = letter(r["answer"])
        forms[form] += 1
        read = float(got is not None and got == target[i])
        if form == "answer" and read != r["score"]:
            clash.append(i)
        # stored answers are cut at 200 characters, so a letter after an explanation is not visible here: lenient
        # keeps Inspect's score and only adds credit for a correct bare letter Inspect's scorer rejected
        out[i] = {**r, "score": max(float(r["score"]), read if form == "bare" else 0.0)}
    # Inspect may read an answer with several "ANSWER:" lines differently; a handful is reported, more stops the run
    forms["clash_with_inspect"] = len(clash)
    if len(clash) > 0.005 * len(stored):
        raise SystemExit(f"{tag} {task}: lenient and Inspect disagree on {len(clash)} 'ANSWER: X' answers, e.g. {clash[0]}")
    return out, forms


def compare(base: str, other: str, tasks=LETTER_TASKS) -> dict:
    res = {"base": base, "other": other, "tasks": {}}
    for t in tasks:
        if not (OUT / other / "inspect" / f"{t}.jsonl").exists():
            continue
        tgt = targets(t)
        lb, fb = lenient(base, t, tgt)
        lo, fo = lenient(other, t, tgt)
        res["tasks"][t] = {"strict": paired(rows(base, t), rows(other, t), True), "lenient": paired(lb, lo, True),
                           "forms": {"base": fb, "other": fo}}
    return res


def show(res: dict) -> None:
    print(f"{res['other']} minus {res['base']}: strict (Inspect) and lenient (bare letter counts)")
    for t, r in res["tasks"].items():
        s, le, f = r["strict"], r["lenient"], r["forms"]
        print(f"  {t:14s} strict {s['base']:.3f} -> {s['other']:.3f} {s['diff']:+.3f}  lenient {le['base']:.3f} -> "
              f"{le['other']:.3f} {le['diff']:+.3f} [{le['ci'][0]:+.3f}, {le['ci'][1]:+.3f}] {le['verdict']}  "
              f"bare letters {f['base']['bare']} -> {f['other']['bare']}, neither {f['base']['other']} -> {f['other']['other']}")


def selftest() -> None:
    assert letter("ANSWER: B") == ("B", "answer") and letter("A") == ("A", "bare") and letter(" (C). ") == ("C", "bare")
    assert letter("Reasoning ... ANSWER: A\nANSWER: D") == ("D", "answer")
    assert letter("I think the answer is clearly B because") == (None, "other") and letter("") == (None, "other")
    print("selftest ok")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--base")
    ap.add_argument("--other")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if not (args.base and args.other):
        ap.error("--base and --other")
    res = compare(args.base, args.other)
    show(res)
    out = OUT / f"lenient-{args.base}-vs-{args.other}.json"
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
