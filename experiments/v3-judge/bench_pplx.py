"""Batch-size benchmark for pplx-decider: throughput, peak memory, and whether batching
or a re-run changes the probabilities.

The decisions of the first N bake-off answers (jev_judge's own), run through
DecisionModel.predict at several batch sizes, sorted by length to cut padding (some
sizes also unsorted). Batch size 1 runs --repeat times; its first run is the reference
for the others and is checked against the 2026-10-13 pplx file. Each comparison names
the decision that moved most and the largest change in expected D3. One summary line
per setting to --out; per-answer probabilities and expected D3 to --probs-out.
Step 2 card, plan 2026-10-14.

    python bench_pplx.py --selftest
    python bench_pplx.py --model /work/thesis_work/models/pplx-decider-v1.1-27b \
        --model-revision 14c9d90137962d300f3de95633f7b6535e80c5ce --batch-sizes 1,8 --unsorted ""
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


def where(k: tuple, qid: str | None = None) -> str:
    return f"{k[1]} t{k[3]}" + (f" {qid}" if qid else "")


def per_answer(ids: list[tuple], probs: list[dict], kinds: dict) -> dict:
    """record key -> {"p": {decision id: probs}, "e": expected D3}, in the set's order."""
    out = {}
    for (k, qid), p in zip(ids, probs):
        out.setdefault(k, {"p": {}})["p"][qid] = p
    for a in out.values():
        a["e"] = jj.expected_d3(a["p"], kinds)[0]
    return out


def compare(a: list[dict], b: list[dict], ids: list[tuple], kinds: dict) -> dict:
    """Largest probability change (and where), same top option, largest expected-D3 change."""
    diffs = [max(abs(x[lab] - y[lab]) for lab in jj.LABELS) for x, y in zip(a, b)]
    i = max(range(len(diffs)), key=diffs.__getitem__)
    same_top = sum(max(x, key=x.get) == max(y, key=y.get) for x, y in zip(a, b))
    ea, eb = per_answer(ids, a, kinds), per_answer(ids, b, kinds)
    de = {k: abs(ea[k]["e"] - eb[k]["e"]) for k in ea if ea[k]["e"] is not None and eb[k]["e"] is not None}
    kd = max(de, key=de.get)
    return {"max_abs_diff": round(diffs[i], 6), "at": where(*ids[i]),
            "n_over_0.01": sum(d > 0.01 for d in diffs), "same_top": same_top, "n": len(a),
            "max_reward_diff": round(de[kd], 6), "reward_at": where(kd)}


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
        return {"error": f"{type(exc).__name__}: {exc}"[:300]}, None
    if cuda:
        torch.cuda.synchronize()
    secs = time.monotonic() - t0
    out = {"seconds": round(secs, 2), "s_per_decision": round(secs / len(rows), 4)}
    if cuda:
        out["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    return out, probs


def bench(model, ids, rows, sizes, unsorted, repeat=2, cuda=False, emit=print, emit_probs=None) -> list[dict]:
    kinds = jj.reward.load_kinds()
    model.predict(rows[:8], batch_size=8)       # warm-up, not timed
    n_answers = len({k for k, _ in ids})
    plan = ([(1, False, r) for r in range(1, repeat + 1)] + [(b, True, 1) for b in sizes if b != 1]
            + [(b, False, 1) for b in unsorted if b != 1])
    base, results = None, []
    for bs, sort, rep in plan:
        res, probs = run_setting(model, rows, bs, sort, cuda)
        res = {"batch_size": bs, "sorted": sort, "repeat": rep, **res}
        if "seconds" in res:
            res["s_per_answer"] = round(res["seconds"] / n_answers, 2)
        if probs is not None and base is None:
            base = probs
            ref = reference(ids)
            res["vs_20261013"] = compare(probs, ref, ids, kinds) if ref else "reference missing"
        elif probs is not None:
            res["vs_batch1"] = compare(probs, base, ids, kinds)
        res |= {"n_decisions": len(rows), "n_answers": n_answers}
        results.append(res)
        emit(res)
        if probs is not None and emit_probs:
            for k, a in per_answer(ids, probs, kinds).items():
                emit_probs({"batch_size": bs, "sorted": sort, "repeat": rep, "rec_arm": k[0], "prompt_id": k[1],
                            "turn_index": k[2], "trajectory": k[3], "decisions": a["p"],
                            "reward_expected": None if a["e"] is None else round(a["e"], 6)})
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
    # plan, repeats, per-answer lines; identical runs compare as zero everywhere
    out, lines = [], []
    res = bench(model, ids, rows, [1, 8, 16], [8], repeat=2, emit=out.append, emit_probs=lines.append)
    assert [(r["batch_size"], r["sorted"], r["repeat"]) for r in res] == \
        [(1, False, 1), (1, False, 2), (8, True, 1), (16, True, 1), (8, False, 1)]
    assert all(r["vs_batch1"]["max_abs_diff"] == 0 and r["vs_batch1"]["max_reward_diff"] == 0
               and r["vs_batch1"]["same_top"] == len(rows) for r in res[1:])
    assert len(lines) == 5 * 3 and all(set(x["decisions"]) and x["reward_expected"] is not None for x in lines)
    # a change on one decision is found, named, and moves that answer's reward only
    target = 4
    noisy = NS(predict=lambda rs, batch_size: [
        [p + (60 if r is rows[target] and batch_size == 8 else 0) for p in fake_probs(r)[:1]] + fake_probs(r)[1:]
        for r in rs])
    res = bench(noisy, ids, rows, [8], [], repeat=1, emit=out.append)
    c = res[1]["vs_batch1"]
    assert c["at"] == where(*ids[target]) and c["n_over_0.01"] == 1 and c["reward_at"] == where(ids[target][0])
    # an OOM at one size is recorded and the run continues
    boom = NS(predict=lambda rs, batch_size: (_ for _ in ()).throw(RuntimeError("CUDA out of memory"))
              if batch_size == 16 else [fake_probs(r) for r in rs])
    res = bench(boom, ids, rows, [16, 8], [], repeat=1, emit=out.append)
    assert "out of memory" in res[1]["error"] and res[2]["vs_batch1"]["same_top"] == len(rows)
    ref = reference(ids)
    print(f"selftest ok: {len(rows)} decisions from 3 answers; order restored at batch 1/4/64 sorted and "
          f"unsorted; batch 1 repeated; one moved decision found and named; per-answer lines; OOM recorded; "
          f"2026-10-13 reference {'found' if ref else 'MISSING'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model", help="local pplx-decider folder")
    ap.add_argument("--model-revision", default=None)
    ap.add_argument("--answers", type=int, default=20)
    ap.add_argument("--batch-sizes", default="1,8,16,32,64")
    ap.add_argument("--unsorted", default="32", help='sizes also run without length sorting; "" for none')
    ap.add_argument("--repeat", type=int, default=2, help="runs at batch size 1")
    ap.add_argument("--tag", default="", help="label for this run, e.g. a kernel variant")
    ap.add_argument("--out", default=str(paths.SCORES / "bench-pplx-20261014.jsonl"))
    ap.add_argument("--probs-out", default=str(paths.SCORES / "bench-pplx-probs-20261014.jsonl"))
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
    meta = {"tag": args.tag, "model": str(ckpt), "model_revision": args.model_revision,
            "prompt_sha": jj.prompt_sha(), "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "load_seconds": round(time.monotonic() - t0, 1)}
    print(f"{len(rows)} decisions from {args.answers} answers; {meta}", flush=True)
    with Path(args.out).open("a", encoding="utf-8") as fh, Path(args.probs_out).open("a", encoding="utf-8") as fp:
        def emit(res):
            fh.write(json.dumps({**meta, **res}) + "\n")
            fh.flush()
            print(res, flush=True)

        def emit_probs(row):
            fp.write(json.dumps({"tag": args.tag, **row}) + "\n")
            fp.flush()
        bench(model, ids, rows, [int(x) for x in args.batch_sizes.split(",")],
              [int(x) for x in args.unsorted.split(",") if x], repeat=args.repeat, cuda=True,
              emit=emit, emit_probs=emit_probs)


if __name__ == "__main__":
    main()
