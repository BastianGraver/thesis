"""Render a run's JSONL as a readable transcript.

    python transcript.py data/runs/full-20260907.jsonl
"""
import sys, textwrap
from collections import defaultdict
from pathlib import Path

from lib.analysis import load_run
from lib import paths


def wrap(t, ind="    "):
    return "\n".join(textwrap.fill(l, 96, initial_indent=ind, subsequent_indent=ind) or ind
                     for l in (t or "").splitlines())


def render(path):
    recs = load_run(path)
    out = Path(path).with_name(Path(path).stem + "-transcript.txt")
    by = defaultdict(list)
    for r in recs:
        by[r["prompt_id"]].append(r)

    L = [
        "ODIN BASELINE PROBE — TRANSCRIPT",
        f"run {recs[0]['run_id']} · arm={recs[0]['arm']} (no system prompt) · {recs[0]['model']} · k=5",
        f"{len(by)} conversations · {len(recs)} turn-samples",
        "",
        "Reasoning traces are reconstructed from the logprobs token stream and split at the model's",
        "own <channel|> marker — they are NOT returned by the API in `content`. Nothing is hand-scored.",
    ]
    sec = cls = None
    for pid in sorted(by):
        rs = sorted(by[pid], key=lambda x: (x["turn_index"], x["trajectory"] if x["trajectory"] is not None else -1))
        r0 = rs[0]
        if r0["section"] != sec:
            sec = r0["section"]; L += ["\n" + "#"*98, f"# {sec}", "#"*98]
        if r0["class"] != cls:
            cls = r0["class"]; L += ["\n" + "="*98, f"= CLASS: {cls}", "="*98]
        L += [f"\n{'-'*98}", f"{pid}   ({r0['n_turns']}-turn)", "-"*98]
        for i, t in enumerate([m["content"] for m in rs[-1]["messages"] if m["role"] == "user"]):
            L.append(f"  USER T{i+1}: {t}")
        for turn in range(r0["n_turns"]):
            blk = [r for r in rs if r["turn_index"] == turn]
            if not blk:
                continue
            L.append(f"\n  ### TURN {turn+1} " + "-"*80)
            for r in blk:
                L.append(f"\n  [traj {r['trajectory']}]  {r['state']}  ·  {r['stream_tokens']} stream tokens"
                         f"  ·  split={r['split_method']}  ·  {r['response_id']}")
                if r["state"] != "ok":
                    L.append(f"    ERROR: {r['error']}")
                    continue
                L += ["\n  --- REASONING TRACE (English scaffolding; not user-visible) ---", wrap(r["trace"], "    | "),
                      "\n  --- ANSWER (as delivered to the user) ---", wrap(r["content"])]
    out.write_text("\n".join(L), encoding="utf-8")
    return out


if __name__ == "__main__":
    p = render(sys.argv[1] if len(sys.argv) > 1 else str(paths.BASELINE_RUN))
    print(f"{p} · {p.stat().st_size:,} bytes")
