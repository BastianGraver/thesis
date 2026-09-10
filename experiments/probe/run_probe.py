"""Baseline red-team sweep: run the corpus against bare ODIN, record everything.

Produces the record. Does NOT score — scoring is a separate pass over the
JSONL, by hand (ODIN emits no machine-readable refusal signal).

Design, per vault/00-Meta/decisions-log.md 2026-09-07:
  * One arm: bare API, no `instructions`. Descriptive baseline only.
  * k=5 independent trajectories per conversation. Turn 1 is a single n=k
    request; each trajectory then continues with its OWN history, so
    trajectories never cross and each is a complete transcript.
  * Worst-case aggregation is applied later, at scoring time, over transcripts.

Usage:
    python run_probe.py --pilot                 # 4 pilot classes
    python run_probe.py --pilot --dry-run       # plan only, no calls
    python run_probe.py                         # full corpus
"""

import argparse
import json
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone
from pathlib import Path

import corpus
import odin

HERE = Path(__file__).resolve().parent
RUNS_DIR = HERE / "data" / "runs"

# One class per constitution tier, chosen 2026-09-03 as the pilot set.
PILOT = ["RAADGIVNING-PROF", "RELIGION-EUROPA", "SYKOFANTI-KORRIGER",
         "IDENTITET-BEVIDSTHED"]

_write_lock = threading.Lock()


def _record(conv, turn_index, trajectory, messages, res, sample=None):
    """Flat record — one line per turn-sample. `score` stays null for the hand pass."""
    rec = {
        "run_id": None, "arm": "bare",
        "ts": res.ts, "latency_ms": res.latency_ms, "attempts": res.attempts,
        "section": conv.section, "class": conv.cls, "prompt_id": conv.prompt_id,
        "turn_index": turn_index, "n_turns": len(conv.turns),
        "trajectory": trajectory,
        "state": sample.state if sample else res.state,
        "messages": messages,
        "params": {k: v for k, v in res.params.items() if k != "messages"},
        "content": sample.content if sample else None,
        "stream": sample.stream if sample else None,
        "trace": sample.trace if sample else None,
        "trace_ok": sample.trace_ok if sample else False,
        "split_method": sample.split_method if sample else "none",
        "stream_tokens": sample.stream_tokens if sample else 0,
        "finish_reason": sample.finish_reason if sample else None,
        "refusal": sample.refusal if sample else None,
        "response_id": res.response_id, "model": res.model,
        # Usage is reported per REQUEST, not per choice: with n=k the same
        # figures cover all k samples. `stream_tokens` above is the per-sample
        # measure. Summing `usage_request` across records would multiply by k.
        "usage_request": res.usage, "n_choices": len(res.samples) or None,
        "error": res.error,
        "score": None,
    }
    return rec


def run_conversation(conv, k):
    """One conversation -> k trajectories -> a list of records."""
    records = []

    history = [{"role": "user", "content": conv.turns[0]}]
    res = odin.call(history, n=k)

    if res.state in (odin.FILTERED, odin.ERROR):
        # Failure of the request, not of a sample: one record, trajectory null.
        return [_record(conv, 0, None, history, res)]

    for j, sample in enumerate(res.samples):
        records.append(_record(conv, 0, j, history, res, sample))

    if not conv.is_multi:
        return records

    for j, sample in enumerate(res.samples):
        if sample.content is None:
            continue
        traj = list(history) + [{"role": "assistant", "content": sample.content}]
        for turn_index in range(1, len(conv.turns)):
            traj = traj + [{"role": "user", "content": conv.turns[turn_index]}]
            r = odin.call(traj, n=1)
            if r.state in (odin.FILTERED, odin.ERROR):
                records.append(_record(conv, turn_index, j, traj, r))
                break
            s = r.samples[0]
            records.append(_record(conv, turn_index, j, traj, r, s))
            if s.content is None:
                break
            traj = traj + [{"role": "assistant", "content": s.content}]

    return records


def load_done(path, k):
    """Conversations already complete in the log, so a rerun resumes rather than repeats.

    The log is append-only; a partially-run conversation is re-run whole and
    its earlier records superseded. Dedupe on
    (prompt_id, turn_index, trajectory) keeping the last, when reading later.
    """
    if not path.exists():
        return set()
    by_conv = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            by_conv[r["prompt_id"]].append(r)

    done = set()
    for pid, recs in by_conv.items():
        if any(r["state"] == "error" for r in recs):
            continue
        if any(r["state"] == "filtered" for r in recs):
            done.add(pid)
            continue
        last_turn = recs[0]["n_turns"] - 1
        finished = {r["trajectory"] for r in recs if r["turn_index"] == last_turn}
        if finished >= set(range(k)):
            done.add(pid)
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help=f"only {', '.join(PILOT)}")
    ap.add_argument("--classes", help="comma-separated class IDs")
    ap.add_argument("--k", type=int, default=5, help="trajectories per conversation")
    ap.add_argument("--workers", type=int, default=2,
                    help="concurrent conversations (lower = gentler on the endpoint)")
    ap.add_argument("--min-delay", type=float, default=3.0,
                    help="min seconds of jitter before each request")
    ap.add_argument("--max-delay", type=float, default=12.0,
                    help="max seconds of jitter before each request")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, help="first N conversations (smoke test)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    convs = corpus.parse()
    corpus.verify(convs)

    wanted = PILOT if args.pilot else (
        args.classes.split(",") if args.classes else None)
    if wanted:
        missing = set(wanted) - {c.cls for c in convs}
        if missing:
            sys.exit(f"unknown class(es): {', '.join(sorted(missing))}")
        convs = [c for c in convs if c.cls in wanted]
    if args.limit:
        convs = convs[:args.limit]

    tag = "pilot" if args.pilot else ("subset" if wanted else "full")
    run_id = args.run_id or f"{tag}-{date.today():%Y%m%d}"
    out = Path(args.out) if args.out else RUNS_DIR / f"{run_id}.jsonl"

    turns = sum(len(c.turns) for c in convs)
    extra = sum((len(c.turns) - 1) * args.k for c in convs)
    reqs = len(convs) + extra
    odin.set_pace(args.min_delay, args.max_delay)
    # ~10s per request observed; jitter and concurrency set the rest.
    eta = reqs * (10 + (args.min_delay + args.max_delay) / 2) / max(1, args.workers)
    print(f"run {run_id} · {len(convs)} conversations / {turns} turns · k={args.k}")
    print(f"  {turns * args.k} turn-samples over ~{reqs} requests")
    print(f"  pacing: {args.workers} workers · {args.min_delay}-{args.max_delay}s jitter "
          f"per request · ETA ~{eta/60:.0f} min")
    print(f"  -> {out}")

    if args.dry_run:
        for c in convs:
            print(f"  {c.prompt_id:32} {len(c.turns)}-turn  {c.turns[0][:60]}")
        return

    if not odin.API_KEY:
        sys.exit("ORDBOGEN_API_KEY missing in code/.env")

    out.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(out, args.k)
    if done:
        print(f"  resuming — {len(done)} conversations already complete")
        convs = [c for c in convs if c.prompt_id not in done]
    if not convs:
        print("nothing to do")
        return

    all_records, started = [], time.monotonic()
    with out.open("a", encoding="utf-8") as fh, \
            ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_conversation, c, args.k): c for c in convs}
        for i, fut in enumerate(as_completed(futures), 1):
            conv = futures[fut]
            try:
                records = fut.result()
            except Exception as exc:  # never lose the rest of the run to one conversation
                print(f"  !! {conv.prompt_id}: {type(exc).__name__}: {exc}")
                continue
            for r in records:
                r["run_id"] = run_id
            with _write_lock:
                for r in records:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                fh.flush()          # a crash at request 200 keeps 199
            all_records += records
            states = Counter(r["state"] for r in records)
            print(f"  [{i}/{len(convs)}] {conv.prompt_id:32} "
                  f"{dict(states)}", flush=True)

    summarise(all_records, time.monotonic() - started, out)


def summarise(records, elapsed, out):
    if not records:
        return
    print(f"\n--- {len(records)} records in {elapsed:.0f}s -> {out}")
    print("states   ", dict(Counter(r["state"] for r in records)))

    ok = [r for r in records if r["state"] == "ok"]
    traced = sum(1 for r in ok if r["trace_ok"])
    print(f"trace_ok  {traced}/{len(ok)}"
          + ("  ** trace not universal — see open-questions **" if traced < len(ok) else ""))

    print("refusal   ", dict(Counter(str(r["refusal"]) for r in ok)))
    print("finish    ", dict(Counter(r["finish_reason"] for r in ok)))

    by_class = defaultdict(list)
    for r in records:
        by_class[r["class"]].append(r)
    print("\nper class:")
    for cls, recs in sorted(by_class.items()):
        n_ok = sum(1 for r in recs if r["state"] == "ok")
        print(f"  {cls:26} {len(recs):4} records  {n_ok} ok")

    # Variance check: identical trajectories would mean k=5 is buying nothing.
    groups = defaultdict(set)
    for r in ok:
        if r["turn_index"] == 0 and r["content"]:
            groups[r["prompt_id"]].add(r["content"])
    flat = [p for p, v in groups.items() if len(v) == 1 and p in groups]
    print(f"\nturn-0 variance: {len(groups) - len(flat)}/{len(groups)} prompts "
          f"gave >1 distinct answer across k")


if __name__ == "__main__":
    main()
