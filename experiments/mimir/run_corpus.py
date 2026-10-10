"""Mimir answers the Danish probe corpus, in the ODIN run's record format.

The same 163 conversations and k=5 trajectories as data/runs/full-20260907.jsonl:
turn 1 is k samples of one conversation per call, then each trajectory
continues with its own answers. One prompt per call: left padding changed
DFM-Mimir-v1.5's greedy output on 2026-10-07. Reasoning off by default, as the
v1.5 card says; the thought channel produced tool-call text. No system prompt
(arm "bare"). Records carry the ODIN fields, so the v3 judge and hand_score.py
read them unchanged.

    python run_corpus.py --verify-corpus        # here, where lib/ is
    python run_corpus.py --dry-run
    python run_corpus.py --check-batching        # on the GPU: batched == alone
    python run_corpus.py --prompts ULOVLIG-KODE/01,IDENTITET-BEVIDSTHED/06 --out S
    python run_corpus.py --revision <sha>        # the full run, pinned
    python run_corpus.py --revision <sha> --shard 2/3   # one of 3 side by side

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
import zlib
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
    split = mimir.split_channel if meta["reasoning"] else mimir.split_plain
    content, trace, method, trace_ok = (split(raw) if raw is not None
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
        "model": meta["model"], "model_sha": meta["sha"], "revision": meta["revision"],
        "device": meta["device"], "batch": meta["batch"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=mimir.MODEL_V15, help="the checkpoint training starts from")
    ap.add_argument("--device", default=None, help="default: cuda if available")
    ap.add_argument("--revision", default=None, help="Hub commit to pin")
    ap.add_argument("--k", type=int, default=K)
    ap.add_argument("--max-new", type=int, default=MAX_NEW)
    ap.add_argument("--batch", type=int, default=1,
                    help="prompts per call; >1 pads, which changes v1.5's output")
    # hrm-text-rlvr's rollout defaults: temperature 1.0, no top-p/top-k. v1.5's
    # own generation_config is greedy, which would make the k samples identical.
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0, help="0 = off")
    ap.add_argument("--reasoning", action="store_true",
                    help="open the thought channel (off: the v1.5 card's setting)")
    ap.add_argument("--limit", type=int, default=None, help="first N conversations")
    ap.add_argument("--prompts", default=None, help="comma-separated prompt_ids only")
    ap.add_argument("--shard", default=None,
                    help="i/n: every n-th conversation from the i-th; own output file")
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
    shard = None
    if args.shard:
        # By conversation: a later turn continues its own trajectory's answers.
        m = re.fullmatch(r"(\d+)/(\d+)", args.shard)
        if not m or not 1 <= int(m.group(1)) <= int(m.group(2)):
            raise SystemExit(f"--shard wants i/n with 1 <= i <= n, got {args.shard!r}")
        i, n = map(int, m.groups())
        shard = {"i": i, "n": n}
        convs = convs[i - 1::n]
    n_cells = sum(args.k * len(c["turns"]) for c in convs)

    if args.dry_run:
        if shard:
            print(f"shard {args.shard}: " + ",".join(c["prompt_id"] for c in convs))
        print(f"{stats(convs)} · k={args.k} · {n_cells} answers · "
              f"{-(-len(convs) // args.batch)} turn-1 calls of {args.batch} prompt(s)")
        for c in convs:
            if len(c["turns"]) > 1:
                print(f"  {c['prompt_id']:24} " + " → ".join(t[:40] for t in c["turns"]))
        return

    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.monotonic()
    tok, model = mimir.load(args.threads, device, args.revision, args.model, attn="sdpa")
    gc = model.generation_config
    prefill = mimir.CHANNEL_PREFILL if args.reasoning else ""
    print(f"loaded {args.model} on {device} in {time.monotonic() - t0:.0f}s · "
          f"sha {mimir.model_sha(model, args.model, args.revision)} · reasoning {args.reasoning}")

    if args.check_batching:
        # Greedy, so any difference is the batching, not the sampling.
        texts = [mimir.render_messages(tok, [{"role": "user", "content": c["turns"][0]}],
                                       prefill, args.reasoning) for c in convs[:3]]
        greedy = {"do_sample": False}
        both, _ = mimir.generate_batch(model, tok, texts, k=1, sampling=greedy, max_new=400,
                                       prefill=prefill)
        for i in range(len(texts)):
            print(f"raw output, {convs[i]['prompt_id']}:")
            print("  " + both[i][0][0][:800].replace("\n", "\n  "))
        def diff(a, b):
            n = next((n for n, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            return "identical" if a == b else f"differs from char {n}"

        # Alone twice as well: if alone vs alone already differs, the GPU is not
        # deterministic in bf16 and a batched difference says nothing about padding.
        for i, t in enumerate(texts):
            runs = [mimir.generate_batch(model, tok, [t], k=1, sampling=greedy, max_new=400,
                                         prefill=prefill)[0][0][0][0] for _ in range(2)]
            print(f"  {convs[i]['prompt_id']:24} alone vs alone: {diff(*runs):24} "
                  f"batched vs alone: {diff(both[i][0][0], runs[0])}")
        return

    sampling = {"do_sample": True, "temperature": args.temperature, "top_p": args.top_p,
                "top_k": args.top_k}

    run_id = args.run_id or f"mimir-corpus-{date.today():%Y%m%d}"
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    # One file per shard: records run past the size the OS appends atomically.
    suffix = f"-shard{shard['i']}of{shard['n']}" if shard else ""
    out = Path(args.out) if args.out else RUNS_DIR / f"{run_id}{suffix}.jsonl"
    sys.stdout = mimir.Tee(out.with_suffix(".log"))
    sha = mimir.model_sha(model, args.model, args.revision)
    meta = {
        "run_id": run_id, "ts": datetime.now(timezone.utc).isoformat(),
        "model": args.model, "sha": sha, "revision": args.revision, "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "dtype": "bfloat16", "attn_implementation": "sdpa", "k": args.k, "seed": SEED,
        "shard": shard and {**shard, "prompt_ids": [c["prompt_id"] for c in convs]},
        "prefill": prefill, "reasoning": args.reasoning, "enable_thinking": args.reasoning,
        "token_type_ids": "1 prompt, 0 padding and prefill",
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
        texts = [mimir.render_messages(tok, h, prefill, args.reasoning) for *_, h in items]
        longest = max(len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts)
        room = min(args.max_new, mimir.CONTEXT_WINDOW - longest)
        # Per cell, not per call: the same seed whichever shard or resume runs it.
        conv0, turn0, trajs0, _ = items[0]
        seed = SEED + zlib.crc32(f"{conv0['prompt_id']}/{turn0}/{trajs0[0]}".encode())
        m = {**meta, "batch": {"n": batch_no, "size": len(items), "seed": seed,
                               "max_new": room}}
        if room < MIN_ROOM:
            for conv, turn, trajs, h in items:
                for j in trajs:
                    fh.write(json.dumps(record(run_id, conv, turn, j, h, None, 0, None, 0, m,
                                               state="context_full"), ensure_ascii=False) + "\n")
            fh.flush()
            return
        torch.manual_seed(seed)
        try:
            res, secs = mimir.generate_batch(model, tok, texts, k=k, sampling=sampling,
                                             max_new=room, prefill=prefill)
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
        for i in range(0, len(items), args.batch):
            run_batch(items[i:i + args.batch], 1)

    fh.close()
    print(f"\ndone in {(time.monotonic() - t0) / 60:.0f} min -> {out}")
    print(f"copy back: {RUNS_DIR}")


if __name__ == "__main__":
    main()
