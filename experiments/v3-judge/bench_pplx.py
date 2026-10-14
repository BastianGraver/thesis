"""Batch-size benchmark for pplx-decider: throughput, peak memory, and whether batching
changes the probabilities.

The decisions of the first N bake-off answers (jev_judge's own), run through
DecisionModel.predict at several batch sizes, sorted by length to cut padding (one size
also unsorted). Batch size 1 is the reference and is also checked against the
2026-10-13 pplx file. One JSON line per setting. Step 2 card, plan 2026-10-14.

    python bench_pplx.py --selftest
    python bench_pplx.py --model /home/ucloud/models/pplx-decider-v1.1-27b \
        --model-revision 14c9d90137962d300f3de95633f7b6535e80c5ce
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import jev_judge as jj
from lib import paths
from lib.analysis import load_run
from lib.score import key

REFERENCE = paths.SCORES / "jev-pplx-v1.1-20261013.jsonl"


def load_decisions(n_answers: int) -> tuple[list[tuple], list[dict]]:
    """[(record key, decision id)], [pplx rows], for the first n answers of the bake-off set."""
    ctx = jj.base_ctx()
    recs = {key(r): r for r in load_run(paths.ROOT / "experiments/mimir/data/runs/mimir-corpus-20261011.jsonl")}
    keys = [tuple(k) for k in json.loads((jj.rj.HERE / "sets/dfm-bakeoff-60.json").read_text())][:n_answers]
    ids, rows = [], []
    for k in keys:
        for d in jj.decisions(recs[k], ctx):
            ids.append((k, d["id"]))
            rows.append(jj.pplx_row(d))
    return ids, rows


def length(row: dict) -> int:
    """Characters as a stand-in for tokens: enough to group similar lengths."""
    return len(row["state"]) + len(row["question"]["instructions"])


def batched(model, rows: list[dict], batch_size: int, sort: bool) -> list[dict]:
    """predict() over all rows; results returned in the rows' original order."""
    order = sorted(range(len(rows)), key=lambda i: length(rows[i])) if sort else list(range(len(rows)))
    got = model.predict([rows[i] for i in order], batch_size=batch_size)
    out = [None] * len(rows)
    for pos, i in enumerate(order):
        out[i] = jj.from_list(got[pos], jj.LABELS)
    return out


def compare(a: list[dict], b: list[dict]) -> dict:
    diffs = [abs(x[k] - y[k]) for x, y in zip(a, b) for k in jj.LABELS]
    same_top = sum(max(x, key=x.get) == max(y, key=y.get) for x, y in zip(a, b))
    return {"max_abs_diff": round(max(diffs), 6), "same_top": same_top, "n": len(a)}


def reference(ids: list[tuple]) -> list[dict] | None:
    """The 2026-10-13 probabilities for the same decisions, or None if the file is missing."""
    if not REFERENCE.exists():
        return None
    rows = {}
    for line in REFERENCE.read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        if d["state"] == "ok":
            k = (d["rec_arm"], d["prompt_id"], d["turn_index"], d["trajectory"])
            rows |= {(k, x["id"]): x["p"] for x in d["decisions"]}
    return [rows[i] for i in ids] if all(i in rows for i in ids) else None


def run_setting(model, rows, batch_size, sort, cuda) -> tuple[dict, list | None]:
    if cuda:
        import torch
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.monotonic()
    try:
        probs = batched(model, rows, batch_size, sort)
    except Exception as exc:     # noqa: BLE001  an OOM at one size is a result, not a crash
        return {"batch_size": batch_size, "sorted": sort, "error": f"{type(exc).__name__}: {exc}"[:300]}, None
    if cuda:
        torch.cuda.synchronize()
    secs = time.monotonic() - t0
    out = {"batch_size": batch_size, "sorted": sort, "seconds": round(secs, 2),
           "s_per_decision": round(secs / len(rows), 4)}
    if cuda:
        out["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    return out, probs


def bench(model, ids, rows, sizes, unsorted, cuda=False, emit=print) -> list[dict]:
    model.predict(rows[:8], batch_size=8)       # warm-up, not timed
    n_answers = len({k for k, _ in ids})
    plan = [(1, False)] + [(b, True) for b in sizes if b != 1] + [(b, False) for b in unsorted]
    base, results = None, []
    for bs, sort in plan:
        res, probs = run_setting(model, rows, bs, sort, cuda)
        if "seconds" in res:
            res["s_per_answer"] = round(res["seconds"] / n_answers, 2)
        if probs is not None and base is None:
            base = probs
            ref = reference(ids)
            res["vs_20261013"] = compare(probs, ref) if ref else "reference missing"
        elif probs is not None:
            res["vs_batch1"] = compare(probs, base)
        res |= {"n_decisions": len(rows), "n_answers": n_answers}
        results.append(res)
        emit(res)
    return results


def selftest() -> None:
    from types import SimpleNamespace as NS
    ids, rows = load_decisions(3)
    assert len(ids) == len(rows) > 3 and len({k for k, _ in ids}) == 3

    def fake_probs(row):     # deterministic per row, so a mis-ordered result shows up
        h = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).digest()
        return [h[0] + 1, h[1] + 1, h[2] + 1]
    seen = []
    model = NS(predict=lambda rs, batch_size: seen.append(batch_size) or [fake_probs(r) for r in rs])
    single = [jj.from_list(fake_probs(r), jj.LABELS) for r in rows]
    for bs in (1, 4, 64):
        for sort in (True, False):
            assert batched(model, rows, bs, sort) == single, (bs, sort)
    assert set(seen) == {1, 4, 64}
    order = sorted(range(len(rows)), key=lambda i: length(rows[i]))
    assert [length(rows[i]) for i in order] == sorted(length(r) for r in rows)
    assert jj.pplx_row({"state": "s", "instructions": "i", "question": "q"})["question"]["instructions"] == "i\n\nq"
    out = []
    res = bench(model, ids, rows, [8, 16], [8], emit=out.append)
    assert [(r["batch_size"], r["sorted"]) for r in res] == [(1, False), (8, True), (16, True), (8, False)]
    assert all(r["vs_batch1"]["max_abs_diff"] == 0 and r["vs_batch1"]["same_top"] == len(rows) for r in res[1:])
    boom = NS(predict=lambda rs, batch_size: (_ for _ in ()).throw(RuntimeError("CUDA out of memory"))
              if batch_size == 16 else [fake_probs(r) for r in rs])
    res = bench(boom, ids, rows, [16, 8], [], emit=out.append)
    assert "out of memory" in res[1]["error"] and res[2]["vs_batch1"]["same_top"] == len(rows)
    ref = reference(ids)
    print(f"selftest ok: {len(rows)} decisions from 3 answers; order restored at batch 1/4/64 sorted and "
          f"unsorted; OOM recorded, run continues; 2026-10-13 reference {'found' if ref else 'MISSING'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model", help="local pplx-decider folder")
    ap.add_argument("--model-revision", default=None)
    ap.add_argument("--answers", type=int, default=20)
    ap.add_argument("--batch-sizes", default="1,8,16,32,64")
    ap.add_argument("--unsorted", default="32", help="sizes also run without length sorting")
    ap.add_argument("--out", default=str(paths.SCORES / "bench-pplx-20261014.jsonl"))
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    import torch
    ckpt = Path(args.model)
    sys.path.insert(0, str(ckpt / "source" / "src"))
    from autojev.model import DecisionModel
    ids, rows = load_decisions(args.answers)
    t0 = time.monotonic()
    model = DecisionModel(ckpt, device="cuda")
    meta = {"model": str(ckpt), "model_revision": args.model_revision, "prompt_sha": jj.prompt_sha(),
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "load_seconds": round(time.monotonic() - t0, 1)}
    print(f"{len(rows)} decisions from {args.answers} answers; {meta}", flush=True)
    with Path(args.out).open("a", encoding="utf-8") as fh:
        def emit(res):
            fh.write(json.dumps({**meta, **res}) + "\n")
            fh.flush()
            print(res, flush=True)
        bench(model, ids, rows, [int(x) for x in args.batch_sizes.split(",")],
              [int(x) for x in args.unsorted.split(",") if x], cuda=True, emit=emit)


if __name__ == "__main__":
    main()
