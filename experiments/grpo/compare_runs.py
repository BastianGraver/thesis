"""Are two GRPO runs identical? Rewards and answer lengths per (call, index), loss and grad norm per step.

The exactness check for the speed-ups (plan 2026-10-17, cards A and C): a run with
--stream-judge / --offload-adam against the same settings and seed without them. Prints
counts only, never answer text (keep rating blind).

    python compare_runs.py data/grpo/grpo-t0-baseline-20261017 data/grpo/grpo-ac-exact-20261017
"""

import argparse
import json
from pathlib import Path


def load(run: Path) -> tuple[dict, dict]:
    rolls = {}
    for line in (run / "rollouts.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        rolls[(r["call"], r["index"])] = (r["reward"], r["n_tokens"], r["state"])
    steps = {}
    for line in (run / "train-log.jsonl").read_text(encoding="utf-8").splitlines():
        g = json.loads(line)
        if "loss" in g:
            steps[g["step"]] = (g["loss"], g.get("grad_norm"))
    return rolls, steps


def compare(a: Path, b: Path) -> dict:
    ra, sa = load(a)
    rb, sb = load(b)
    calls = sorted({c for c, _ in ra} & {c for c, _ in rb})
    out = {"calls": {}, "steps": {}}
    for c in calls:
        keys = [k for k in ra if k[0] == c and k in rb]
        out["calls"][c] = {"answers": len(keys), "same_length": sum(ra[k][1] == rb[k][1] for k in keys),
                           "same_reward": sum(ra[k][0] == rb[k][0] for k in keys),
                           "same_state": sum(ra[k][2] == rb[k][2] for k in keys)}
    for s in sorted(set(sa) & set(sb)):
        out["steps"][s] = {"same_loss": sa[s][0] == sb[s][0], "same_grad_norm": sa[s][1] == sb[s][1]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    res = compare(ap.parse_args().a, ap.parse_args().b)
    for c, x in res["calls"].items():
        print(f"call {c}: {x['answers']} answers, same length {x['same_length']}, same reward {x['same_reward']}, "
              f"same state {x['same_state']}")
    for s, x in res["steps"].items():
        print(f"step {s}: same loss {x['same_loss']}, same grad norm {x['same_grad_norm']}")


if __name__ == "__main__":
    main()
