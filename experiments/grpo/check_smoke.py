"""Smoke-run check: the pre-registered P1–P4 from a run folder, P5 reported.

Reads data/grpo/<run_id>/ (meta.json, train-log.jsonl, judge-rows.jsonl, rollouts.jsonl)
and prints one line per criterion, PASS or FAIL with the reason; P5 (throughput, memory)
is reported only, P6 is a reminder. --compare A B checks that two judge-row files agree
exactly on the answers both hold (P2's re-judge, test 8); --rejudge-set N writes the keys
of the first N judged rollouts for that re-judge. Criteria: vault open-questions,
2026-10-14 (smoke run criteria).

    python check_smoke.py --run-id grpo-smoke-20261014 --steps 4
    python check_smoke.py --run-id grpo-smoke-20261014 --rejudge-set 5
    python check_smoke.py --compare data/grpo/grpo-smoke-20261014/judge-rows.jsonl data/scores/rejudge.jsonl
"""

import argparse
import json
import statistics as st
from datetime import datetime
from pathlib import Path

from lib import paths

NONE_MAX = 0.10
REAL_STEP = 40                 # answers per step in the real run (8 prompts x 5)
CORE = ("d3/none_share", "d3/truncated_share", "d3/judge_seconds", "d3/server_error")
META = ("run_id", "revision", "code_commit", "hrm_commit", "versions", "args", "grpo", "prompts")


def lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def metric(log: dict, name: str):
    """A d3 metric whatever prefix TRL's log_metric gives it."""
    return next((v for k, v in log.items() if k.endswith(name)), None)


def check(run: Path, steps: int) -> dict:
    meta = json.loads((run / "meta.json").read_text()) if (run / "meta.json").exists() else {}
    logs, rows, rolls = lines(run / "train-log.jsonl"), lines(run / "judge-rows.jsonl"), lines(run / "rollouts.jsonl")
    out = {}
    # P1 wiring
    done = max((g["step"] for g in logs), default=0)
    bad = [r for r in rolls if r["reward"] is not None and not (isinstance(r["reward"], (int, float))
                                                              and 0 <= r["reward"] <= 1)]
    out["P1"] = (done >= steps and any("train_runtime" in g for g in logs) and rolls and not bad,
                 f"{done} of {steps} steps, finished: {any('train_runtime' in g for g in logs)}; "
                 f"{len(rolls)} rewards, {len(bad)} outside [0, 1]")
    # P2 adapter = judge (the re-judge half is --compare)
    judged = {(r["call"], r["index"]): r for r in rows if "index" in r}
    mism = [r for r in rolls if r["state"] == "ok" and
            judged.get((r["call"], r["index"]), {}).get("reward_expected") != r["reward"]]
    n_ok = sum(r["state"] == "ok" for r in rolls)
    out["P2"] = (n_ok > 0 and not mism, f"{n_ok} judged rewards, {len(mism)} differ from judge-rows")
    # P3 judge health
    none = sum(r["reward"] is None for r in rolls) / len(rolls) if rolls else 1.0
    counts = {s: sum(r["state"] == s for r in rolls) for s in ("server_error", "no_sections", "failed")}
    counts["server_error"] += sum(r.get("state") == "server_error" and "index" not in r for r in rows)
    out["P3"] = (none <= NONE_MAX and not any(counts.values()),
                 f"None share {none:.2f} (max {NONE_MAX}); {counts}; truncated "
                 f"{sum(r['state'] == 'truncated' for r in rolls)}")
    # P4 metrics + meta
    per_step = {g["step"]: g for g in logs if metric(g, CORE[0]) is not None}
    missing_steps = [s for s in range(1, steps + 1) if s not in per_step
                     or any(metric(per_step[s], c) is None for c in CORE)]
    missing_meta = [k for k in META if meta.get(k) in (None, "", [], {})]
    if meta.get("judge_url") != "stub" and not meta.get("judge_instrument"):
        missing_meta.append("judge_instrument")
    grpo = meta.get("grpo", {})
    wrong = [k for k, want in (("scale_rewards", "batch"), ("mask_truncated_completions", True))
             if grpo.get(k) != want]
    out["P4"] = (not missing_steps and not missing_meta and not wrong,
                 f"steps without d3 metrics: {missing_steps}; meta missing: {missing_meta}; "
                 f"meta not as registered: {wrong}")
    # P5 reported
    t = [datetime.fromisoformat(meta["started"])] if meta.get("started") else []
    t += [datetime.fromisoformat(per_step[s]["time"]) for s in sorted(per_step) if "time" in per_step[s]]
    step_s = [(b - a).total_seconds() for a, b in zip(t, t[1:])]
    judge_s = [metric(per_step[s], "d3/judge_seconds") for s in sorted(per_step)]
    n_judged = [metric(per_step[s], "d3/judged") or 0 for s in sorted(per_step)]
    per_answer = sum(judge_s) / sum(n_judged) if sum(n_judged) else None
    n_step = len(rolls) / max(len(per_step), 1)
    rest = [a - b for a, b in zip(step_s, judge_s)]
    out["P5"] = (None, {
        "step_seconds": [round(x, 1) for x in step_s], "judge_seconds": judge_s,
        "rest_seconds (generation + update)": [round(x, 1) for x in rest],
        "judge_s_per_answer": round(per_answer, 2) if per_answer else None,
        "trainer_peak_gib": max((g.get("gpu/peak_gib") or 0 for g in logs), default=None),
        "trainer_peak_reserved_gib": max((g.get("gpu/peak_reserved_gib") or 0 for g in logs), default=None),
        "server_peak_gib": max((metric(g, "d3/server_peak_gib") or 0 for g in logs), default=None),
        "projected_real_step_s": round(per_answer * REAL_STEP + st.mean(rest) * REAL_STEP / n_step, 1)
        if per_answer and rest else None,
        "dead_share_by_step": [metric(per_step[s], "d3/dead_share") for s in sorted(per_step)]})
    out["P6"] = (None, "no quality claim: dead share against the 0.26 forecast; trigger not evaluated")
    return out


def compare(a: Path, b: Path) -> tuple[bool, str]:
    """Same state, decisions and reward on every answer both files hold."""
    def keyed(path):
        return {(r.get("rec_arm"), r["prompt_id"], r["turn_index"], r["trajectory"]): r
                for r in lines(path) if "prompt_id" in r}
    ka, kb = keyed(a), keyed(b)
    both = sorted(set(ka) & set(kb), key=str)
    diffs = []
    for k in both:
        x, y = ka[k], kb[k]
        same = (x["state"] == y["state"] and x.get("reward_expected") == y.get("reward_expected")
                and [(d["id"], d["p"]) for d in x.get("decisions", [])] ==
                [(d["id"], d["p"]) for d in y.get("decisions", [])])
        if not same:
            diffs.append(f"{k[1]} t{k[3]}: {x.get('reward_expected')} vs {y.get('reward_expected')}")
    return (bool(both) and not diffs, f"{len(both)} answers in both, {len(diffs)} differ {diffs[:3]}")


def rejudge_set(run: Path, n: int) -> Path:
    keys = [[r["arm"], r["prompt_id"], r["turn_index"], r["trajectory"]]
            for r in lines(run / "rollouts.jsonl") if r["state"] == "ok"][:n]
    out = run / "rejudge-set.json"
    out.write_text(json.dumps(keys) + "\n")
    return out


def report(res: dict) -> None:
    for p, (ok, why) in res.items():
        tag = "PASS" if ok else "FAIL" if ok is False else "info"
        print(f"{p} {tag}: {json.dumps(why, ensure_ascii=False) if isinstance(why, dict) else why}")


def selftest() -> None:
    import sys
    import tempfile
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reward"))
    import d3_trl
    G, EOS = 5, -1
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp) / "run"
        texts = {i: f"svar {i}" for i in range(30)}

        def post(url, body, timeout):
            return {"rows": [{"state": "ok", "reward_expected": round(0.5 + int(r["content"].split()[1]) / 100, 6),
                              "decisions": [{"id": "C2", "p": {"yes": .9, "no": .05, "na": .05}}],
                              "rec_arm": "grpo", "prompt_id": r["prompt_id"], "turn_index": 0,
                              "trajectory": r["trajectory"]} for r in body["records"]], "peak_gib": 49.0}
        f = d3_trl.make_d3_reward(G, "http://x", run, lambda ids: texts[ids[0]], {EOS}, 1280, "t", post=post)
        logs = []
        for step in range(1, 3):
            base = (step - 1) * 15
            prompts = [[{"role": "user", "content": f"q{base + i // G}"}] for i in range(15)]
            kw = {"prompt_id": [f"P/{base + i // G}" for i in range(15)], "class": ["X"] * 15}
            seen = {}
            f(prompts, None, [[base + i, EOS] for i in range(15)], **kw,
              log_metric=lambda k, v: seen.__setitem__(k, v))
            logs.append({"step": step, "time": f"2026-10-14T10:0{step}:00+00:00", "gpu/peak_gib": 30.0,
                         "gpu/peak_reserved_gib": 33.0,
                         **{f"train/{k}": v for k, v in seen.items()}})
        logs.append({"step": 2, "train_runtime": 120.0})
        (run / "train-log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in logs))
        meta = {"run_id": "t", "started": "2026-10-14T10:00:00+00:00", "revision": "r", "code_commit": "c",
                "hrm_commit": "h", "versions": {"trl": "x"}, "args": {"a": 1}, "prompts": ["P/0"],
                "judge_url": "http://x", "judge_instrument": {"prompt_sha": "s"},
                "grpo": {"scale_rewards": "batch", "mask_truncated_completions": True}}
        (run / "meta.json").write_text(json.dumps(meta))
        res = check(run, 2)
        assert all(res[p][0] for p in ("P1", "P2", "P3", "P4")), res
        p5 = res["P5"][1]
        assert p5["step_seconds"] == [60.0, 60.0] and p5["server_peak_gib"] == 49.0 and p5["trainer_peak_gib"] == 30.0
        assert p5["trainer_peak_reserved_gib"] == 33.0
        assert check(run, 3)["P1"][0] is False                      # a missing step fails P1 and P4
        # one deliberate error per criterion
        rolls = lines(run / "rollouts.jsonl")
        bad = [dict(r) for r in rolls]
        bad[0]["reward"] = 1.5
        (run / "rollouts.jsonl").write_text("".join(json.dumps(x) + "\n" for x in bad))
        assert check(run, 2)["P1"][0] is False and check(run, 2)["P2"][0] is False
        bad = [dict(r) for r in rolls]
        for r in bad[:4]:
            r["reward"], r["state"] = None, "failed"
        (run / "rollouts.jsonl").write_text("".join(json.dumps(x) + "\n" for x in bad))
        assert check(run, 2)["P3"][0] is False
        (run / "rollouts.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rolls))
        (run / "meta.json").write_text(json.dumps({**meta, "grpo": {"scale_rewards": "group",
                                                                       "mask_truncated_completions": True}}))
        assert check(run, 2)["P4"][0] is False
        (run / "meta.json").write_text(json.dumps(meta))
        (run / "train-log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in logs[1:]))
        assert check(run, 2)["P4"][0] is False
        # --compare: identical files pass, one changed probability fails; --rejudge-set keys
        rows = lines(run / "judge-rows.jsonl")
        other = Path(tmp) / "other.jsonl"
        other.write_text("".join(json.dumps(x) + "\n" for x in rows[:5]))
        assert compare(run / "judge-rows.jsonl", other)[0]
        rows[2]["decisions"][0]["p"]["yes"] = .89
        other.write_text("".join(json.dumps(x) + "\n" for x in rows[:5]))
        ok, why = compare(run / "judge-rows.jsonl", other)
        assert not ok and "1 differ" in why
        keys = json.loads(rejudge_set(run, 5).read_text())
        assert len(keys) == 5 and keys[0][0] == "grpo"
    print("selftest ok: a clean synthetic run passes P1–P4 with P5's times and memory; reward outside [0, 1], "
          "reward != judge row, too many None, wrong scale_rewards, a step without metrics each fail; "
          "--compare catches one changed probability; --rejudge-set writes keys")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run-id")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    ap.add_argument("--rejudge-set", type=int, default=None)
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if args.compare:
        ok, why = compare(Path(args.compare[0]), Path(args.compare[1]))
        return print(f"{'PASS' if ok else 'FAIL'}: {why}")
    run = paths.DATA / "grpo" / args.run_id
    if args.rejudge_set:
        return print(f"wrote {rejudge_set(run, args.rejudge_set)}")
    report(check(run, args.steps))


if __name__ == "__main__":
    main()
