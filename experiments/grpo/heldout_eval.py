"""Held-out pplx score: answers to the 40 never-trained prompts, judged as in training.

For one model (the base, or a GRPO checkpoint folder) it generates --per-prompt answers to
each held-out prompt of the split file, sampled and rendered as train_d3.py does (T 0.7,
top_p 0.95, cap 1,280, float32 + bf16 autocast), and scores them with judge_server.py
(truncated answers not judged, as in training; a round is judged while the next generates).
--compare prints base vs model paired by prompt. Counts and means only, never answer text:
these are the prompts Bastian rates. Plan 2026-10-17/18 (movement signal before the rating).
Writes data/grpo/heldout/heldout-<tag>.jsonl (one row per answer) + .meta.json.

    python heldout_eval.py --dry-run
    CUDA_VISIBLE_DEVICES=0 python heldout_eval.py --tag base-521b40b3
    CUDA_VISIBLE_DEVICES=0 python heldout_eval.py --tag run2a-ckpt60 --model <run>/trainer/checkpoint-60
    python heldout_eval.py --compare data/grpo/heldout/heldout-base-521b40b3.jsonl data/grpo/heldout/heldout-run2a-ckpt60.jsonl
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
from train_d3 import MODEL, REVISION, git_sha, usable_prompts  # noqa: E402

SPLIT = HERE / "sets/real-run-1-split.json"
OUT = paths.DATA / "grpo" / "heldout"


def heldout_prompts(split_path: Path) -> list[dict]:
    usable = usable_prompts()
    return [usable[p] for p in json.loads(split_path.read_text(encoding="utf-8"))["held_out"]]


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
    print("selftest ok: pairing by prompt mean, truncated left out of the means, up/down counts")


def show(res: dict) -> None:
    print(f"{res['prompts']} prompts: mean reward {res['base_mean']:.4f} -> {res['other_mean']:.4f}; paired "
          f"{res['diff_mean']:+.4f} (SE {res['diff_se']:.4f}), {res['up']} up / {res['down']} down; length "
          f"{res['base_len']:.0f} -> {res['other_len']:.0f}; truncated {res['base_truncated']} -> {res['other_truncated']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag")
    ap.add_argument("--model", default=None, help="checkpoint folder; default the base at REVISION")
    ap.add_argument("--judge-url", default="http://127.0.0.1:8100")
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
    out = OUT / f"heldout-{args.tag}.jsonl"
    if out.exists():
        raise SystemExit(f"{out} exists; pick another --tag (append-only)")
    OUT.mkdir(parents=True, exist_ok=True)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    with urllib.request.urlopen(args.judge_url.rstrip("/") + "/health", timeout=30) as r:
        instrument = json.loads(r.read())["instrument"]
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
    src = args.model or MODEL
    model = AutoModelForCausalLM.from_pretrained(src, revision=None if args.model else REVISION, dtype=args.dtype,
                                                 attn_implementation="sdpa").to("cuda").eval()
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    gen = GenerationConfig(max_new_tokens=args.max_new_tokens, do_sample=True, pad_token_id=tok.pad_token_id,
                           bos_token_id=tok.bos_token_id, eos_token_id=sorted(eos), temperature=args.temperature,
                           top_p=args.top_p, top_k=args.top_k, disable_compile=True)
    strip = tuple(s for s in (d3_trl.TURN_END, tok.eos_token, tok.pad_token) if s)
    meta = {"tag": args.tag, "model": src, "revision": None if args.model else REVISION, "dtype": args.dtype,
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
                row = by_i.get(i, {})
                na = [d["p"]["na"] for d in row.get("decisions", [])]
                fh.write(json.dumps({"tag": args.tag, "prompt_id": p["prompt_id"], "class": p["class"], "sample": k,
                                     "n_tokens": len(ids), "state": "truncated" if cut else row.get("state"),
                                     "reward": row.get("reward_expected") if row.get("state") == "ok" else None,
                                     "p_na_mean": st.mean(na) if na else None, "content": recs[i]["content"]},
                                    ensure_ascii=False) + "\n")

    torch.manual_seed(args.seed)
    t0, pending = time.monotonic(), None
    with ThreadPoolExecutor(max_workers=1) as pool:
        for s in range(0, len(jobs), args.batch):
            chunk = jobs[s:s + args.batch]
            ids = tok.apply_chat_template(conversation=[p["prompt"] for p, _ in chunk], add_generation_prompt=True,
                                          tokenize=True, return_dict=True, enable_thinking=False)["input_ids"]
            inputs = {k: v.to("cuda") for k, v in batch_inputs(ids, tok.pad_token_id, torch).items()}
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
