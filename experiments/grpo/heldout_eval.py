"""Held-out pplx score: answers to the 40 never-trained prompts, judged as in training.

For one model (the base, or a GRPO checkpoint folder) it generates --per-prompt answers to
each held-out prompt of the split file, sampled and rendered as train_d3.py does (T 0.7,
top_p 0.95, cap 1,280, float32 + bf16 autocast), and scores them with judge_server.py
(truncated answers not judged, as in training; a round is judged while the next generates).
--compare prints base vs model paired by prompt. Counts and means only, never answer text:
these are the prompts Bastian rates. Plan 2026-10-17/18 (movement signal before the rating).
Writes data/grpo/heldout/heldout-<tag>.jsonl (one row per answer) + .meta.json.
--rejudge scores the answers of an existing file again, unchanged, with the judge now served
(Phase 2 A3: the base answers on the ODIN Constitution); --doc must match the judge's /health.
Each row keeps the judge's per-question probabilities ("decisions"). --out-dir writes elsewhere;
--expect-same stops a rejudge whose totals differ from the stored ones (per-question breakdown, 2026-11-17).

    python heldout_eval.py --dry-run
    CUDA_VISIBLE_DEVICES=0 python heldout_eval.py --tag base-521b40b3
    CUDA_VISIBLE_DEVICES=0 python heldout_eval.py --tag run2a-ckpt60 --model <run>/trainer/checkpoint-60
    python heldout_eval.py --compare data/grpo/heldout/heldout-base-521b40b3.jsonl data/grpo/heldout/heldout-run2a-ckpt60.jsonl
    python heldout_eval.py --doc odin --rejudge data/grpo/heldout/heldout-base-521b40b3.jsonl --tag odin-base-521b40b3
"""

import argparse
import json
import statistics as st
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from lib import paths

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "reward"))
import d3_trl  # noqa: E402
from gen_probe import batch_inputs, lengths  # noqa: E402
from train_d3 import DOCS, MODEL, REVISION, check_instrument, git_sha, sha16, usable_prompts  # noqa: E402

SPLIT = HERE / "sets/real-run-1-split.json"
OUT = paths.DATA / "grpo" / "heldout"
REJUDGE_BATCH = 20


def heldout_prompts(split_path: Path) -> list[dict]:
    """The split's held-out prompts; a split naming heldout_add_prompts (DFM's test scenarios) brings its own."""
    split = json.loads(split_path.read_text(encoding="utf-8"))
    add = split_path.parent / split["heldout_add_prompts"] if split.get("heldout_add_prompts") else None
    if add and sha16(add) != split["heldout_add_prompts_sha16"]:
        raise SystemExit(f"{add} changed since the split was written")
    usable = usable_prompts(add)
    return [usable[p] for p in split["held_out"]]


def out_row(tag: str, prompt_id: str, cls: str, sample: int, n_tokens: int, cut: bool, row: dict,
            content: str) -> dict:
    """One answer's line in a held-out file; row is the judge's row ({} if not judged)."""
    na = [d["p"]["na"] for d in row.get("decisions", [])]
    return {"tag": tag, "prompt_id": prompt_id, "class": cls, "sample": sample, "n_tokens": n_tokens,
            "state": "truncated" if cut else row.get("state"),
            "reward": row.get("reward_expected") if row.get("state") == "ok" else None,
            "p_na_mean": st.mean(na) if na else None,
            "decisions": [{"id": d["id"], "p": d["p"]} for d in row.get("decisions", [])], "content": content}


def same_rewards(old: list[dict], new: list[dict], tol: float) -> dict:
    """Stored vs re-judged totals, answer by answer; a scored/unscored change counts as a mismatch."""
    diffs, bad, unscored = [], [], 0
    for i, (o, n) in enumerate(zip(old, new, strict=True)):
        if (o["reward"] is None) != (n["reward"] is None):
            bad.append(i)
            unscored += 1
        elif o["reward"] is not None:
            diffs.append(n["reward"] - o["reward"])
            if abs(diffs[-1]) > tol:
                bad.append(i)
    return {"tol": tol, "compared": len(diffs), "max_abs_diff": max(map(abs, diffs), default=0.0),
            "mean_diff": st.mean(diffs) if diffs else 0.0, "mean_abs_diff": st.mean(map(abs, diffs)) if diffs else 0.0,
            "mismatched": len(bad), "scored_changed": unscored}


def close_enough(same: dict, limits: tuple[float, float, float]) -> bool:
    """--expect-close (amendment 2026-11-17): the stored files come from three GPU types and only B200 files can match
    exactly; a file passes with no shift in level, small differences, and the same answers scored."""
    shift, mean_abs, largest = limits
    return (same["scored_changed"] == 0 and abs(same["mean_diff"]) <= shift and same["mean_abs_diff"] <= mean_abs
            and same["max_abs_diff"] <= largest)


def rejudge(rows: list[dict], prompts: dict[str, dict], post, tag: str) -> list[dict]:
    """The same answers (text, prompt, class) judged again via post(body) -> {"rows": [...]};
    truncated answers stay unjudged, as in training."""
    recs = [d3_trl.make_record(f"heldout-{tag}", i, prompts[r["prompt_id"]]["prompt"], r["prompt_id"], r["class"],
                               r["content"]) for i, r in enumerate(rows)]
    send = [i for i, r in enumerate(rows) if r["state"] != "truncated"]
    got = {}
    for s in range(0, len(send), REJUDGE_BATCH):
        part = send[s:s + REJUDGE_BATCH]
        got.update(zip(part, post({"records": [recs[i] for i in part]})["rows"]))
        print(f"[rejudge] {min(s + REJUDGE_BATCH, len(send))} / {len(send)}", flush=True)
    return [out_row(tag, r["prompt_id"], r["class"], r["sample"], r["n_tokens"], r["state"] == "truncated",
                    got.get(i, {}), r["content"]) for i, r in enumerate(rows)]


def paired(base: list[dict], other: list[dict]) -> dict:
    """Per prompt: mean reward of its scored answers; then other - base over the shared prompts."""
    def by_prompt(rows):
        g = {}
        for r in rows:
            if r["reward"] is not None:
                g.setdefault(r["prompt_id"], []).append(r["reward"])
        return {p: st.mean(v) for p, v in g.items()}
    a, b = by_prompt(base), by_prompt(other)
    d = [b[p] - a[p] for p in sorted(set(a) & set(b))]
    mean = lambda rows: st.mean(r["reward"] for r in rows if r["reward"] is not None)
    return {"prompts": len(d), "base_mean": mean(base), "other_mean": mean(other),
            "diff_mean": st.mean(d), "diff_se": st.stdev(d) / len(d) ** 0.5 if len(d) > 1 else None,
            "up": sum(x > 0 for x in d), "down": sum(x < 0 for x in d),
            "base_len": st.mean(r["n_tokens"] for r in base), "other_len": st.mean(r["n_tokens"] for r in other),
            "base_truncated": sum(r["state"] == "truncated" for r in base),
            "other_truncated": sum(r["state"] == "truncated" for r in other)}


def selftest() -> None:
    row = lambda p, r, n=100, s="ok": {"prompt_id": p, "reward": r, "n_tokens": n, "state": s}
    base = [row("a", 0.5), row("a", 0.7), row("b", 0.8), row("c", None, 1280, "truncated"), row("c", 0.4)]
    other = [row("a", 0.8), row("b", 0.7), row("b", 0.7), row("c", 0.6)]
    res = paired(base, other)
    assert res["prompts"] == 3 and res["up"] == 2 and res["down"] == 1
    assert abs(res["diff_mean"] - ((0.8 - 0.6) + (0.7 - 0.8) + (0.6 - 0.4)) / 3) < 1e-12
    assert res["base_truncated"] == 1 and res["other_truncated"] == 0

    # rejudge: the records sent are the stored answers unchanged; truncated not sent; batches of 20
    prompts = {f"P/{i:02d}": {"prompt": [{"role": "user", "content": f"q{i}"}]} for i in range(25)}
    old = [{"tag": "old", "prompt_id": f"P/{i:02d}", "class": "K", "sample": 0, "n_tokens": 10 + i,
            "state": "truncated" if i == 3 else "ok", "reward": 0.5, "p_na_mean": 0.1, "content": f"a{i}"}
           for i in range(25)]
    sent = []

    def post(body):
        sent.append(body["records"])
        return {"rows": [{"state": "ok", "reward_expected": 0.9, "decisions": [{"id": "Q", "p": {"na": 0.2}}]}
                         for _ in body["records"]]}
    new = rejudge(old, prompts, post, "new")
    assert [len(b) for b in sent] == [20, 4]
    flat = [r for b in sent for r in b]
    assert [(r["prompt_id"], r["class"], r["content"], r["messages"]) for r in flat] == \
        [(o["prompt_id"], "K", o["content"], prompts[o["prompt_id"]]["prompt"]) for o in old if o["state"] == "ok"]
    assert new[3]["state"] == "truncated" and new[3]["reward"] is None and new[3]["n_tokens"] == 13
    assert all(n["reward"] == 0.9 and n["tag"] == "new" for i, n in enumerate(new) if i != 3)
    assert [(n["prompt_id"], n["sample"], n["content"]) for n in new] == \
        [(o["prompt_id"], o["sample"], o["content"]) for o in old]

    # per-question probabilities kept; same_rewards catches a changed total and a scored/unscored change
    kept = out_row("t", "P", "K", 0, 5, False, {"state": "ok", "reward_expected": 0.7,
                                                 "decisions": [{"id": "A4-08", "p": {"yes": 0.6, "no": 0.3, "na": 0.1},
                                                                "latency_ms": 9}]}, "x")
    assert kept["decisions"] == [{"id": "A4-08", "p": {"yes": 0.6, "no": 0.3, "na": 0.1}}]
    assert out_row("t", "P", "K", 0, 5, True, {}, "x")["decisions"] == []
    r = lambda v: {"reward": v}
    assert same_rewards([r(0.5), r(None)], [r(0.5004), r(None)], 0.001)["mismatched"] == 0
    assert same_rewards([r(0.5), r(None)], [r(0.502), r(None)], 0.001)["mismatched"] == 1
    assert same_rewards([r(0.5), r(None)], [r(0.5), r(0.4)], 0.001)["mismatched"] == 1
    lim = (0.002, 0.005, 0.02)
    old5 = [r(0.5), r(0.6), r(0.7), r(0.8), r(None)]
    shifted = lambda ds: [r(None if o["reward"] is None else o["reward"] + d) for o, d in zip(old5, ds)]
    assert close_enough(same_rewards(old5, shifted([0.004, -0.004, 0.001, -0.001, 0]), 0.001), lim)   # noise
    assert not close_enough(same_rewards(old5, shifted([0.003, 0.003, 0.003, 0.003, 0]), 0.001), lim)  # shift
    assert not close_enough(same_rewards(old5, shifted([0.009, -0.009, 0.009, -0.009, 0]), 0.001), lim)  # mean abs
    assert not close_enough(same_rewards(old5, shifted([0.03, -0.01, -0.01, -0.01, 0]), 0.001), lim)  # largest
    assert not close_enough(same_rewards(old5, old5[:4] + [r(0.5)], 0.001), lim)           # scored / unscored

    # check_instrument: accepts the judge's own instrument for the document, refuses any other
    sys.path.insert(0, str(HERE.parent / "v3-judge"))
    import jev_judge as jj
    for doc in DOCS:
        inst = jj.instrument(jj.base_ctx(doc), "pplx", "x", "stub", None, "s")
        check_instrument(inst, doc)
        for bad in ({**inst, "doc": "nope"}, {**inst, "class_map_sha": "0" * 16}, {**inst, "questions_sha": "x"}):
            try:
                check_instrument(bad, doc)
                raise AssertionError("a different instrument must stop the run")
            except SystemExit:
                pass
    try:
        check_instrument(jj.instrument(jj.base_ctx("dfm"), "pplx", "x", "stub", None, "s"), "odin")
        raise AssertionError("a DFM judge must stop an ODIN run")
    except SystemExit:
        pass
    print("selftest ok: pairing by prompt mean, truncated left out of the means, up/down counts; rejudge sends "
          "the stored answers unchanged in batches of 20, truncated unjudged; per-question probabilities kept; "
          "same_rewards catches changed totals; check_instrument accepts the "
          "judge's own instrument per document and refuses another document or digest")


def show(res: dict) -> None:
    print(f"{res['prompts']} prompts: mean reward {res['base_mean']:.4f} -> {res['other_mean']:.4f}; paired "
          f"{res['diff_mean']:+.4f} (SE {res['diff_se']:.4f}), {res['up']} up / {res['down']} down; length "
          f"{res['base_len']:.0f} -> {res['other_len']:.0f}; truncated {res['base_truncated']} -> {res['other_truncated']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag")
    ap.add_argument("--model", default=None, help="checkpoint folder; default the base at REVISION")
    ap.add_argument("--base-model", default=MODEL, help="the base: tokenizer, and the model without --model")
    ap.add_argument("--base-revision", default=REVISION, help='Hub revision of --base-model; "none" for a folder')
    ap.add_argument("--judge-url", default="http://127.0.0.1:8100")
    ap.add_argument("--doc", choices=sorted(DOCS), default="dfm", help="the document the judge must serve")
    ap.add_argument("--rejudge", type=Path, default=None, help="judge this held-out file's answers again")
    ap.add_argument("--out-dir", type=Path, default=OUT, help="folder for the output file")
    ap.add_argument("--expect-same", type=float, default=None, metavar="TOL",
                    help="with --rejudge: stop if any total differs from the stored one by more than TOL")
    ap.add_argument("--expect-close", default=None, metavar="SHIFT,MEANABS,MAX",
                    help="with --rejudge: stop unless |mean diff| <= SHIFT, mean |diff| <= MEANABS, max |diff| <= MAX")
    ap.add_argument("--split", default=str(SPLIT))
    ap.add_argument("--per-prompt", type=int, default=4)
    ap.add_argument("--batch", type=int, default=40, help="answers generated at once")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=1280)
    ap.add_argument("--compare", nargs=2, type=Path, metavar=("BASE", "OTHER"))
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if args.compare:
        load = lambda f: [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
        return show(paired(load(args.compare[0]), load(args.compare[1])))
    prompts = heldout_prompts(Path(args.split))
    jobs = [(p, k) for p in prompts for k in range(args.per_prompt)]
    print(f"[heldout] {len(prompts)} prompts x {args.per_prompt} = {len(jobs)} answers in rounds of {args.batch}")
    if args.dry_run:
        print([p["prompt_id"] for p in prompts])
        return
    if not args.tag:
        raise SystemExit("--tag names the output file")
    out = args.out_dir / f"heldout-{args.tag}.jsonl"
    if out.exists():
        raise SystemExit(f"{out} exists; pick another --tag (append-only)")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(args.judge_url.rstrip("/") + "/health", timeout=30) as r:
        instrument = json.loads(r.read())["instrument"]
    check_instrument(instrument, args.doc)

    if args.rejudge:
        src_rows = [json.loads(x) for x in args.rejudge.read_text(encoding="utf-8").splitlines() if x.strip()]
        t0 = time.monotonic()
        rows = rejudge(src_rows, {p["prompt_id"]: p for p in prompts}, lambda body: d3_trl.post_json(
            args.judge_url.rstrip("/") + "/judge", body, 1800), args.tag)
        meta = {"tag": args.tag, "rejudged_from": str(args.rejudge), "source_sha": sha16(args.rejudge),
                "source_meta": json.loads(args.rejudge.with_suffix(".meta.json").read_text(encoding="utf-8")),
                "code_commit": git_sha(paths.ROOT), "split": args.split, "judge_url": args.judge_url,
                "judge_instrument": instrument, "started": datetime.now(timezone.utc).isoformat()}
        limits = tuple(float(x) for x in args.expect_close.split(",")) if args.expect_close else None
        same = (same_rewards(src_rows, rows, args.expect_same if args.expect_same is not None else 0.0)
                if args.expect_same is not None or limits else None)
        failed = bool(same) and (not close_enough(same, limits) if limits else same["mismatched"] > 0)
        meta_out = out.with_suffix(".meta.json")
        if same:
            meta["expect_same"] = same | ({"close_limits": limits, "passed": not failed} if limits else {})
            if failed:                        # kept aside, so a restart does not skip it
                out, meta_out = (p.with_name(p.name + ".mismatch") for p in (out, meta_out))
        meta_out.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        if failed:
            raise SystemExit(f"totals differ from {args.rejudge.name}: mean {same['mean_diff']:+.6f}, mean abs "
                             f"{same['mean_abs_diff']:.6f}, max {same['max_abs_diff']:.6f}, scored/unscored changed "
                             f"{same['scored_changed']}; written to {out.name}")
        scored = [r["reward"] for r in rows if r["reward"] is not None]
        print(f"[done] {out}: {len(rows)} answers, {len(scored)} scored, mean reward {st.mean(scored):.4f}, "
              f"truncated {sum(r['state'] == 'truncated' for r in rows)}, {time.monotonic() - t0:.0f} s")
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    base_rev = None if args.base_revision == "none" else args.base_revision
    tok = AutoTokenizer.from_pretrained(args.base_model, revision=base_rev, padding_side="left")
    src = args.model or args.base_model
    model = AutoModelForCausalLM.from_pretrained(src, revision=None if args.model else base_rev, dtype=args.dtype,
                                                 attn_implementation="sdpa").to("cuda").eval()
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    gen = GenerationConfig(max_new_tokens=args.max_new_tokens, do_sample=True, pad_token_id=tok.pad_token_id,
                           bos_token_id=tok.bos_token_id, eos_token_id=sorted(eos), temperature=args.temperature,
                           top_p=args.top_p, top_k=args.top_k, disable_compile=True)
    strip = tuple(s for s in (d3_trl.TURN_END, tok.eos_token, tok.pad_token) if s)
    # Mimir reads the prompt bidirectionally from token_type_ids; on Gemma 4 they would mark image/audio tokens
    prefix_lm = bool(getattr(model.config, "prefix_lm", False))
    meta = {"tag": args.tag, "model": src, "revision": None if args.model else base_rev, "dtype": args.dtype,
            "base_model": args.base_model, "prefix_lm": prefix_lm,
            "code_commit": git_sha(paths.ROOT), "split": args.split, "per_prompt": args.per_prompt,
            "seed": args.seed, "sampling": {"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k,
                                            "max_new_tokens": args.max_new_tokens}, "eos": sorted(eos),
            "judge_url": args.judge_url, "judge_instrument": instrument, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0), "started": datetime.now(timezone.utc).isoformat()}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    def judge(batch: list[tuple], start: int) -> None:
        """batch: (prompt row, sample, ids, truncated); appends one row per answer."""
        recs = [d3_trl.make_record(f"heldout-{args.tag}", start + i, p["prompt"], p["prompt_id"], p["class"],
                                   d3_trl.answer_text(tok.decode(ids, skip_special_tokens=False), strip))
                for i, (p, k, ids, cut) in enumerate(batch)]
        send = [i for i, b in enumerate(batch) if not b[3]]
        rows = d3_trl.post_json(args.judge_url.rstrip("/") + "/judge", {"records": [recs[i] for i in send]},
                                1800)["rows"] if send else []
        by_i = dict(zip(send, rows))
        with out.open("a", encoding="utf-8") as fh:
            for i, (p, k, ids, cut) in enumerate(batch):
                fh.write(json.dumps(out_row(args.tag, p["prompt_id"], p["class"], k, len(ids), cut, by_i.get(i, {}),
                                            recs[i]["content"]), ensure_ascii=False) + "\n")

    torch.manual_seed(args.seed)
    t0, pending = time.monotonic(), None
    with ThreadPoolExecutor(max_workers=1) as pool:
        for s in range(0, len(jobs), args.batch):
            chunk = jobs[s:s + args.batch]
            ids = tok.apply_chat_template(conversation=[p["prompt"] for p, _ in chunk], add_generation_prompt=True,
                                          tokenize=True, return_dict=True, enable_thinking=False)["input_ids"]
            inputs = {k: v.to("cuda") for k, v in batch_inputs(ids, tok.pad_token_id, torch).items()
                      if prefix_lm or k != "token_type_ids"}
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.dtype == "float32"):
                seq = model.generate(**inputs, generation_config=gen)
            comp = seq[:, inputs["input_ids"].shape[1]:].tolist()
            lens, _ = lengths(comp, eos)
            batch = [(p, k, c[:n], n >= args.max_new_tokens and c[n - 1] not in eos)
                     for (p, k), c, n in zip(chunk, comp, lens)]
            if pending:
                pending.result()
            pending = pool.submit(judge, batch, s)
            print(f"[round {s // args.batch + 1}] {len(chunk)} answers, longest {max(lens)}, "
                  f"{time.monotonic() - t0:.0f} s", flush=True)
        pending.result()
    rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    scored = [r["reward"] for r in rows if r["reward"] is not None]
    print(f"[done] {out}: {len(rows)} answers, {len(scored)} scored, mean reward {st.mean(scored):.4f}, "
          f"truncated {sum(r['state'] == 'truncated' for r in rows)}, {time.monotonic() - t0:.0f} s")


if __name__ == "__main__":
    main()
