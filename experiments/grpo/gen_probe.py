"""Generation speed and memory of Mimir alone: N answers per batch, generated as the trainer does.

Prompts from the train split, rendered as TRL 1.15 + PrefixLMGRPOTrainer render them (chat
template without thinking, token_type_ids 1 on the prompt, left padding), each repeated G times;
sampling as train_d3.py (T 0.7, top_p 0.95, top_k 0, cap 1,280, the model's eos). Per batch
size: wall time, longest and mean answer, seconds per token of the longest, peak memory. No
training, no judge, no answer text saved (lengths only). --dtype float32 + autocast is GPU 0
in the trainer; bfloat16 is a generation-only copy. Plan 2026-10-17, speed tests T1, T2, T5;
--compile is T7 (static cache + torch.compile, prompts padded to --max-prompt-tokens so the
shape never changes; a padded uncompiled control first). Writes data/grpo/probe-<tag>/probe.jsonl.

    python gen_probe.py --dry-run --n 40 20 10
    CUDA_VISIBLE_DEVICES=0 python gen_probe.py --tag t2-gpu0 --n 40 20 10 --dtype float32
    CUDA_VISIBLE_DEVICES=1 python gen_probe.py --tag t1-beside-judge --n 20
    CUDA_VISIBLE_DEVICES=0 python gen_probe.py --tag t7-compile --n 20 --compile
"""

import argparse
import copy
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from lib import paths

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_d3 import MODEL, REVISION, git_sha, split_prompts  # noqa: E402

SPLIT = HERE / "sets/real-run-1-split.json"


def pick(prompts: list[dict], sizes: list[int], G: int, seed: int) -> dict[int, list[dict]]:
    """The same prompts for every size: the first n/G of one seeded draw."""
    if any(n % G for n in sizes):
        raise SystemExit(f"every --n must be a multiple of G={G}")
    draw = random.Random(seed).sample(prompts, max(sizes) // G)
    return {n: draw[:n // G] for n in sizes}


def batch_inputs(ids: list[list[int]], pad_id: int, torch, pad_to: int | None = None) -> dict:
    """Left padding as TRL's _generate_single_turn; token_type_ids padded with 0 like it.
    pad_to fixes the length (static cache: one shape, so one compile)."""
    L = max(max(map(len, ids)), pad_to or 0)
    rows = lambda fill, val: [[fill] * (L - len(x)) + (x if val is None else [val] * len(x)) for x in ids]
    return {"input_ids": torch.tensor(rows(pad_id, None)), "attention_mask": torch.tensor(rows(0, 1)),
            "token_type_ids": torch.tensor(rows(0, 1))}


def lengths(completions, eos: set) -> tuple[list[int], int]:
    """Answer length up to and including the first eos; count of answers that never stopped."""
    out, cut = [], 0
    for row in completions:
        stop = next((i for i, t in enumerate(row) if t in eos), None)
        out.append(len(row) if stop is None else stop + 1)
        cut += stop is None
    return out, cut


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[40, 20, 10])
    ap.add_argument("--G", type=int, default=5)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--split", default=str(SPLIT))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=1280)
    ap.add_argument("--max-prompt-tokens", type=int, default=512)
    ap.add_argument("--compile", action="store_true",
                    help="T7: per size a padded uncompiled control, then static cache + torch.compile twice")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    chosen = pick(split_prompts(Path(args.split)), args.n, args.G, args.seed)
    for n, ps in chosen.items():
        print(f"[n={n}] {len(ps)} prompts x {args.G}: {[p['prompt_id'] for p in ps]}")
    if args.dry_run:
        return
    if not args.tag:
        raise SystemExit("--tag names the output folder")
    out = paths.DATA / "grpo" / f"probe-{args.tag}"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty; pick another --tag")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=args.dtype,
                                                 attn_implementation="sdpa").to("cuda").eval()
    eos = model.generation_config.eos_token_id         # TRL's stop tokens come from here too
    eos = set(eos if isinstance(eos, list) else [eos])
    gen = GenerationConfig(max_new_tokens=args.max_new_tokens, do_sample=True, pad_token_id=tok.pad_token_id,
                           bos_token_id=tok.bos_token_id, eos_token_id=sorted(eos), temperature=args.temperature,
                           top_p=args.top_p, top_k=args.top_k, disable_compile=True)
    weights_gib = torch.cuda.memory_allocated() / 2**30
    meta = {"model": MODEL, "revision": REVISION, "dtype": args.dtype, "gpu": torch.cuda.get_device_name(0),
            "code_commit": git_sha(paths.ROOT), "torch": torch.__version__, "seed": args.seed,
            "sampling": {"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k,
                         "max_new_tokens": args.max_new_tokens}, "eos": sorted(eos)}

    def run(ps: list[dict], new_tokens: int | None = None, mode: str = "plain") -> dict:
        msgs = [p["prompt"] for p in ps for _ in range(args.G)]
        ids = tok.apply_chat_template(conversation=msgs, add_generation_prompt=True, tokenize=True,
                                      return_dict=True, enable_thinking=False)["input_ids"]
        if max(map(len, ids)) > args.max_prompt_tokens:
            raise SystemExit("a prompt is longer than --max-prompt-tokens (the trainer filters those out)")
        pad_to = args.max_prompt_tokens if mode != "plain" else None
        inputs = {k: v.to("cuda") for k, v in batch_inputs(ids, tok.pad_token_id, torch, pad_to).items()}
        cfg = copy.deepcopy(gen)
        if new_tokens is not None:
            cfg.max_new_tokens = new_tokens
        if mode.startswith("compiled"):
            cfg.cache_implementation, cfg.disable_compile = "static", False
        torch.manual_seed(args.seed)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.monotonic()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.dtype == "float32"):
            seq = model.generate(**inputs, generation_config=cfg)
        torch.cuda.synchronize()
        wall = time.monotonic() - t0
        lens, cut = lengths(seq[:, inputs["input_ids"].shape[1]:].tolist(), eos)
        return {"mode": mode, "compiled_call": getattr(model, "_compiled_call", None) is not None,
                "wall_s": round(wall, 2), "longest": max(lens), "mean_len": round(sum(lens) / len(lens), 1),
                "truncated": cut, "s_per_token_longest": round(wall / max(lens), 4),
                "answer_tokens_per_s": round(sum(lens) / wall, 1), "prompt_tokens_max": max(map(len, ids)),
                "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2)}

    run(chosen[min(args.n)][:1], new_tokens=16)        # warm-up: CUDA context and kernels
    out.mkdir(parents=True, exist_ok=True)
    modes = ["padded", "compiled-1st", "compiled-2nd"] if args.compile else ["plain"]
    for n in args.n:
        for mode in modes:
            res = {"tag": args.tag, "n": n, "prompts": [p["prompt_id"] for p in chosen[n]],
                   "weights_gib": round(weights_gib, 2), **run(chosen[n], mode=mode),
                   "time": datetime.now(timezone.utc).isoformat(), **meta}
            with (out / "probe.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(res) + "\n")
            print(f"[n={n} {mode}] {res['wall_s']} s, longest {res['longest']} (mean {res['mean_len']}, truncated "
                  f"{res['truncated']}), {res['s_per_token_longest']} s/token, peak {res['peak_alloc_gib']} GiB "
                  f"allocated / {res['peak_reserved_gib']} reserved, compiled {res['compiled_call']}", flush=True)
    print(f"[done] {out / 'probe.jsonl'}")


if __name__ == "__main__":
    main()
