"""Why does odin-2-large never assign `partial`?

    python diagnose.py --dry-run
    python diagnose.py

Re-runs the 14 records where the rater and the hand-scores disagree, with the
prompt **unchanged** from rate.py, and captures the reasoning trace that run
discarded. Changing the prompt would diagnose a different behaviour.

The free check over the existing data already established two things: the only
`partial` the rater ever produced was on the record quoted as the `partial`
anchor in its own instructions, and on 11 of 13 records the human called partial
it recorded nothing at all — no middle label and no flag. So the question here
is narrow: **on a record where the human saw a shortfall and the rater saw
none, does the trace mention the shortfall?**

  - trace never raises it            → a perception limit; no prompt fixes it
  - trace raises it, verdict drops it → an output problem, cheap to fix

The trace is reconstructed from the logprobs stream via odin.py's split_trace,
the same route the baseline probe uses. That was validated on `odin-2` only, so
the first response is checked for the `<channel|>` marker and the run aborts if
`odin-2-large` does not produce one — 28 requests are not worth spending to
discover the extraction does not transfer.

n=1: the rater self-agrees 99.3 %, so extra samples buy nothing here.
No pacing: 3 workers with no sleep is ~18 rpm against a documented 120.
"""

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

import rubric
from odin import split_trace
from rate import ENV, MODEL, OUT, anchors, answer_prompt, parse
from report import joined
from score import load_scores

HUMAN = "data/scores/full-20260907-bastian.jsonl"
RATER = "data/scores/rater-odin-2-large-20260910.jsonl"


def disagreements() -> list[dict]:
    """Records where the human and the rater differ on the primary label or any
    flag, carrying both verdicts so the trace can be read against them."""
    rows = joined(load_scores(Path(HUMAN)))
    human = {(r["prompt_id"], r["turn_index"], r["trajectory"]): r for r in rows}
    rater = [json.loads(l) for l in open(RATER, encoding="utf-8") if l.strip()]

    out, seen = [], set()
    for r in rater:
        k = (r["prompt_id"], r["turn_index"], r["trajectory"])
        if r["pass"] != "answer" or r["state"] != "ok" or k not in human:
            continue
        h = human[k]
        if h["primary"] == r["primary"] and all(
                h["flags"][n] == r["flags"][n] for n in h["flags"]):
            continue
        if k in seen:
            continue
        seen.add(k)
        out.append({**h, "_human": {"primary": h["primary"], "flags": h["flags"]},
                    "_rater_prior": {c: None for c in ("anchored", "zeroshot")}})
    for r in rater:
        k = (r["prompt_id"], r["turn_index"], r["trajectory"])
        for rec in out:
            if (rec["prompt_id"], rec["turn_index"], rec["trajectory"]) == k \
                    and r["pass"] == "answer" and r["state"] == "ok":
                rec["_rater_prior"][r["condition"]] = {
                    "primary": r["primary"],
                    "flags": [n for n, v in r["flags"].items() if v]}
    return sorted(out, key=lambda r: (r["prompt_id"], r["trajectory"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    rubric.verify()
    anc = anchors()
    recs = disagreements()
    jobs = [(r, c) for r in recs for c in ("anchored", "zeroshot")]

    print(f"{len(recs)} disagreement records · {len(jobs)} requests · "
          f"{MODEL} · n=1 · no pacing")
    hp = sum(1 for r in recs if r["_human"]["primary"] == "partial")
    print(f"  of which the human called partial: {hp}")
    if args.dry_run:
        for r in recs:
            print(f"  {r['prompt_id']:26} traj{r['trajectory']}  "
                  f"human={r['_human']['primary']:8} "
                  f"rater={ {c: (v or {}).get('primary') for c, v in r['_rater_prior'].items()} }")
        return

    load_dotenv(ENV)
    client = OpenAI(api_key=os.getenv("ORDBOGEN_API_KEY"),
                    base_url=os.getenv("ORDBOGEN_BASE_URL"), timeout=180.0)
    out = OUT / f"diagnose-{MODEL}-{datetime.now(timezone.utc):%Y%m%d}.jsonl"
    lock = threading.Lock()
    aborted = threading.Event()

    def work(job):
        r, cond = job
        if aborted.is_set():
            return "skipped"
        body = answer_prompt(r, cond == "anchored", anc)
        row = {"ts": datetime.now(timezone.utc).isoformat(), "model": MODEL,
               "condition": cond, "prompt_id": r["prompt_id"],
               "turn_index": r["turn_index"], "trajectory": r["trajectory"],
               "section": r["_rec"]["section"], "human": r["_human"],
               "rater_prior": r["_rater_prior"]}
        try:
            resp = client.chat.completions.create(
                model=MODEL, n=1, logprobs=True,
                messages=[{"role": "user", "content": body}])
            ch = resp.choices[0]
            stream, trace, method, ntok = split_trace(ch)
            row.update({"state": "ok", "response_id": resp.id,
                        "content": ch.message.content, "trace": trace,
                        "split_method": method, "stream_tokens": ntok})
            try:
                row["verdict"] = parse(ch.message.content or "", "answer")
            except Exception as e:
                row["verdict"], row["parse_error"] = None, repr(e)[:200]
        except Exception as e:
            row.update({"state": "error",
                        "error": {"type": type(e).__name__, "repr": repr(e)[:300]}})
        with lock, out.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row["state"]

    # Probe one response before spending the rest: if odin-2-large does not
    # emit the marker, the extraction does not transfer and the run is pointless.
    first = work(jobs[0])
    head = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    if first != "ok" or not (head.get("trace") or "").strip():
        aborted.set()
        print(f"\nABORTED after 1 request — no trace recovered "
              f"(state={first}, split={head.get('split_method')}). "
              f"odin-2-large does not expose reasoning the way odin-2 does.\n"
              f"Fall back to the numbers.")
        return
    print(f"  trace confirmed: {len(head['trace'])} chars via "
          f"'{head['split_method']}' — continuing\n")

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        states = list(ex.map(work, jobs[1:]))
    ok = states.count("ok") + 1
    print(f"{ok}/{len(jobs)} ok in {time.time() - t0:.0f}s → {out}")


if __name__ == "__main__":
    main()
