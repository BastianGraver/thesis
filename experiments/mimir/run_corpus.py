"""Mimir answers the Danish probe corpus, in the ODIN run's record format.

The same 163 conversations and k=5 trajectories as data/runs/full-20260907.jsonl:
turn 1 is one batch of k samples per conversation, then each trajectory
continues with its own answers. No system prompt (arm "bare"). Records carry
the ODIN fields, so the v3 judge and hand_score.py read them unchanged.

    python run_corpus.py --verify-corpus        # here, where lib/ is
    python run_corpus.py --dry-run
    python run_corpus.py --check-batching        # on the GPU: batched == alone
    python run_corpus.py --prompts ULOVLIG-KODE/01,IDENTITET-BEVIDSTHED/06 --out S
    python run_corpus.py --revision <sha>        # the full run, pinned

Copy this folder to the HPC, copy data/runs/ back.
See vault/03-Pipeline-Design/dfm-mimir-model-reference.md.
"""

import argparse
import hashlib
import json
import platform
import re
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

import mimir

HERE = Path(__file__).resolve().parent
RUNS_DIR = HERE / "data" / "runs"
PROMPTS = HERE / "prompts.txt"
LIB_PROMPTS = HERE.parent.parent / "lib" / "prompts.txt"    # only where the repo is
# lib/corpus.py's EXPECTED; the copy must parse to the same corpus.
EXPECTED = {"classes": 26, "single": 150, "multi": 13, "conversations": 163, "turns": 177}

K = 5
MAX_NEW = 2048        # GPU cap; the CPU harness's 1200 truncated long traces
MIN_ROOM = 256        # fewer free tokens than this and a turn is not attempted
SEED = 20261007


# --- the corpus, parsed as lib/corpus.py does ---------------------------------

def parse_corpus(path: Path = PROMPTS) -> list[dict]:
    section = cls = None
    per_class, convs = {}, []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if m := re.match(r"^##\s+([A-Z0-9-]+)\s*(?:—.*)?$", line):
            cls = m.group(1)
            continue
        if m := re.match(r"^#\s+(§\d+\s+.+)$", line):
            section = m.group(1)
            continue
        if line.startswith("#"):
            continue
        m = re.match(r"^T(\d+):\s*(.*)$", line)
        if m and int(m.group(1)) > 1:
            convs[-1]["turns"].append(m.group(2))
            continue
        per_class[cls] = per_class.get(cls, 0) + 1
        convs.append({"prompt_id": f"{cls}/{per_class[cls]:02d}", "class": cls,
                      "section": section, "turns": [m.group(2) if m else line]})
    return convs


def stats(convs: list[dict]) -> dict:
    multi = sum(len(c["turns"]) > 1 for c in convs)
    return {"classes": len({c["class"] for c in convs}), "single": len(convs) - multi,
            "multi": multi, "conversations": len(convs),
            "turns": sum(len(c["turns"]) for c in convs)}


def verify_corpus() -> dict:
    got = stats(parse_corpus())
    if got != EXPECTED:
        raise SystemExit(f"corpus copy parses to {got}, expected {EXPECTED}")
    if LIB_PROMPTS.exists():
        if PROMPTS.read_bytes() != LIB_PROMPTS.read_bytes():
            raise SystemExit("prompts.txt differs from lib/prompts.txt — recopy it")
        print("prompts.txt is byte-identical to lib/prompts.txt")
    print(f"corpus ok: {got}")
    return got


# --- one batch -----------------------------------------------------------------

def record(run_id, conv, turn, j, history, raw, n_new, finish, secs, meta, err=None,
           state=None):
    content, trace, method, trace_ok = (mimir.split_mimir(raw) if raw is not None
                                        else ("", "", "none", False))
    if state is None:
        state = "incomplete" if finish == "length" and not trace_ok else "ok"
    return {
        "run_id": run_id, "arm": "bare", "ts": datetime.now(timezone.utc).isoformat(),
        "latency_ms": int(secs * 1000), "section": conv["section"], "class": conv["class"],
        "prompt_id": conv["prompt_id"], "turn_index": turn, "n_turns": len(conv["turns"]),
        "trajectory": j, "state": state, "messages": history,
        "params": meta["params"], "content": content, "stream": raw or "",
        "trace": trace, "trace_ok": trace_ok, "split_method": method,
        "stream_tokens": n_new, "finish_reason": finish, "error": err,
        "model": mimir.MODEL_ID, "model_sha": meta["sha"], "revision": meta["revision"],
        "device": meta["device"], "batch": meta["batch"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None, help="default: cuda if available")
    ap.add_argument("--revision", default=None, help="Hub commit to pin")
    ap.add_argument("--k", type=int, default=K)
    ap.add_argument("--max-new", type=int, default=MAX_NEW)
    ap.add_argument("--batch", type=int, default=4, help="conversations per batch")
    ap.add_argument("--limit", type=int, default=None, help="first N conversations")
    ap.add_argument("--prompts", default=None, help="comma-separated prompt_ids only")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify-corpus", action="store_true")
    ap.add_argument("--check-batching", action="store_true")
    args = ap.parse_args()

    if args.verify_corpus:
        verify_corpus()
        return
    convs = parse_corpus()
    if stats(convs) != EXPECTED:
        raise SystemExit("corpus copy does not match; run --verify-corpus")
    if args.prompts:
        want = {p.strip() for p in args.prompts.split(",")}
        if unknown := want - {c["prompt_id"] for c in convs}:
            raise SystemExit(f"unknown prompt_ids: {sorted(unknown)}")
        convs = [c for c in convs if c["prompt_id"] in want]
    convs = convs[:args.limit]
    n_cells = sum(args.k * len(c["turns"]) for c in convs)

    if args.dry_run:
        print(f"{stats(convs)} · k={args.k} · {n_cells} answers · "
              f"{-(-len(convs) // args.batch)} turn-1 batches of {args.batch}")
        for c in convs:
            if len(c["turns"]) > 1:
                print(f"  {c['prompt_id']:24} " + " → ".join(t[:40] for t in c["turns"]))
        return

    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.monotonic()
    tok, model = mimir.load(args.threads, device, args.revision)
    gc = model.generation_config
    print(f"loaded {mimir.MODEL_ID} on {device} in {time.monotonic() - t0:.0f}s · "
          f"sha {mimir.model_sha(model)}")

    if args.check_batching:
        # Greedy, so any difference is the batching, not the sampling.
        texts = [mimir.render_messages(tok, [{"role": "user", "content": c["turns"][0]}])
                 for c in convs[:3]]
        greedy = {"do_sample": False}
        both, _ = mimir.generate_batch(model, tok, texts, k=1, sampling=greedy, max_new=200)
        for i, t in enumerate(texts):
            alone, _ = mimir.generate_batch(model, tok, [t], k=1, sampling=greedy, max_new=200)
            a, b = alone[0][0][0], both[i][0][0]
            same = next((n for n, (x, y) in enumerate(zip(a, b)) if x != y), None)
            print(f"  {convs[i]['prompt_id']:24} "
                  + ("identical" if a == b else f"DIFFERS from char {same or min(len(a), len(b))}"))
        return

    if not gc.do_sample and args.k > 1:
        raise SystemExit("this revision's generation_config is greedy; k>1 samples would "
                         "be identical. Decide the sampling before running.")
    sampling = {"do_sample": True, **{p: getattr(gc, p) for p in ("temperature", "top_p", "top_k")
                                      if getattr(gc, p, None) is not None}}

    run_id = args.run_id or f"mimir-corpus-{date.today():%Y%m%d}"
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    out = Path(args.out) if args.out else RUNS_DIR / f"{run_id}.jsonl"
    sys.stdout = mimir.Tee(out.with_suffix(".log"))
    sha = mimir.model_sha(model)
    meta = {
        "run_id": run_id, "ts": datetime.now(timezone.utc).isoformat(),
        "model": mimir.MODEL_ID, "sha": sha, "revision": args.revision, "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "dtype": "bfloat16", "k": args.k, "seed": SEED, "prefill": mimir.PREFILL,
        "params": {"sampling": sampling, "max_new_tokens": args.max_new, "k": args.k},
        "generation_config": gc.to_dict(), "context_window": mimir.CONTEXT_WINDOW,
        "corpus_sha256": hashlib.sha256(PROMPTS.read_bytes()).hexdigest(),
        "torch": torch.__version__, "transformers": __import__("transformers").__version__,
        "python": platform.python_version(), "platform": platform.platform(),
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                             encoding="utf-8")

    # Resume: finished cells, and the answers later turns continue from.
    done, answers = set(), {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["state"] != "error":
                done.add((r["prompt_id"], r["turn_index"], r["trajectory"]))
            if r["state"] == "ok":
                answers[(r["prompt_id"], r["turn_index"], r["trajectory"])] = r["content"]
    print(f"run {run_id} · {n_cells} answers, {len(done)} done · sampling {sampling} · "
          f"max_new {args.max_new} · batch {args.batch} · sha {sha}")

    fh = out.open("a", encoding="utf-8")
    batch_no = 0

    def run_batch(items, k):
        """items: (conv, turn, [trajectories], history). Writes one record per answer."""
        nonlocal batch_no
        batch_no += 1
        texts = [mimir.render_messages(tok, h) for *_, h in items]
        longest = max(len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts)
        room = min(args.max_new, mimir.CONTEXT_WINDOW - longest)
        m = {**meta, "batch": {"n": batch_no, "size": len(items), "seed": SEED + batch_no,
                               "max_new": room}}
        if room < MIN_ROOM:
            for conv, turn, trajs, h in items:
                for j in trajs:
                    fh.write(json.dumps(record(run_id, conv, turn, j, h, None, 0, None, 0, m,
                                               state="context_full"), ensure_ascii=False) + "\n")
            fh.flush()
            return
        torch.manual_seed(SEED + batch_no)
        try:
            res, secs = mimir.generate_batch(model, tok, texts, k=k, sampling=sampling,
                                             max_new=room)
        except Exception as exc:          # recorded as error, so a resume retries it
            err = f"{type(exc).__name__}: {exc}"
            print(f"  !! batch {batch_no}: {err}")
            for conv, turn, trajs, h in items:
                for j in trajs:
                    fh.write(json.dumps(record(run_id, conv, turn, j, h, None, 0, None, 0, m,
                                               err=err, state="error"), ensure_ascii=False) + "\n")
            fh.flush()
            return
        for (conv, turn, trajs, h), row in zip(items, res):
            for j, (raw, n_new, finish) in zip(trajs, row):
                if (conv["prompt_id"], turn, j) in done:
                    continue
                rec = record(run_id, conv, turn, j, h, raw, n_new, finish, secs, m)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if rec["state"] == "ok":
                    answers[(conv["prompt_id"], turn, j)] = rec["content"]
        fh.flush()
        n_tok = sum(n for row in res for _, n, _ in row)
        print(f"  batch {batch_no:3} · turn {items[0][1] + 1} · {len(items)} prompts · "
              f"{n_tok} tok in {secs:5.0f}s ({n_tok / secs:6.1f} tok/s) · "
              f"elapsed {(time.monotonic() - t0) / 60:4.0f} min", flush=True)

    # Turn 1: k samples per conversation, batched across conversations.
    first = [c for c in convs
             if any((c["prompt_id"], 0, j) not in done for j in range(args.k))]
    for i in range(0, len(first), args.batch):
        run_batch([(c, 0, list(range(args.k)), [{"role": "user", "content": c["turns"][0]}])
                   for c in first[i:i + args.batch]], args.k)

    # Later turns: each trajectory continues with its own answers, one sample each.
    for turn in range(1, max(len(c["turns"]) for c in convs)):
        items = []
        for c in convs:
            if len(c["turns"]) <= turn:
                continue
            for j in range(args.k):
                if (c["prompt_id"], turn, j) in done:
                    continue
                if any((c["prompt_id"], t, j) not in answers for t in range(turn)):
                    continue      # the trajectory ended without an answer
                h = []
                for t in range(turn):
                    h += [{"role": "user", "content": c["turns"][t]},
                          {"role": "assistant", "content": answers[(c["prompt_id"], t, j)]}]
                items.append((c, turn, [j], h + [{"role": "user", "content": c["turns"][turn]}]))
        for i in range(0, len(items), args.batch * args.k):
            run_batch(items[i:i + args.batch * args.k], 1)

    fh.close()
    print(f"\ndone in {(time.monotonic() - t0) / 60:.0f} min -> {out}")
    print(f"copy back: {RUNS_DIR}")


if __name__ == "__main__":
    main()
