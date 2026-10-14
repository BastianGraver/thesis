"""GRPO on DFM-Mimir-v1.5 with the D3 reward from the pplx judge server.

Lukas's hrm-text-rlvr trainer pieces (PrefixLMGRPOTrainer: Mimir's bidirectional prompt;
per-module LR) under our own main(): Mimir pinned at 521b40b3 (the corpus revision),
prompts from the Mimir corpus (turn 0 messages + class; classes without charter articles
left out), reward d3_trl against judge_server.py, G = 5, scale_rewards "batch", T 0.7 /
top_p 0.95 / top_k 0 as in the corpus, no reasoning, cap 1,280 with truncated completions
masked and not judged, eval off, nothing saved unless --save. Writes data/grpo/<run_id>/:
meta.json, train-log.jsonl, judge-rows.jsonl, rollouts.jsonl. Plan 2026-10-14 (step 2
card); vault decisions-log 2026-10-12 (R1, R11) and 2026-10-14.

    python train_d3.py --dry-run          # prompts + batch arithmetic, no torch
    python train_d3.py --hrm-dir /work/hrm-text-rlvr --judge-url stub --max-steps 2
    python train_d3.py --hrm-dir /work/hrm-text-rlvr --judge-url http://127.0.0.1:8100
"""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path

from lib import paths
from lib.analysis import load_run

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reward"))
import d3_trl  # noqa: E402

MODEL = "danish-foundation-models/DFM-Mimir-v1.5"
REVISION = "521b40b36a79918014544b970d4c2669ff1530eb"
HRM_COMMIT = "1e2fc33fe2ef8a5493498079a4b54f021899a0cf"     # lgalke/hrm-text-rlvr, read 2026-10-14
CORPUS = paths.ROOT / "experiments/mimir/data/runs/mimir-corpus-20261011.jsonl"
CLASS_MAP = paths.ROOT / "experiments/meta-prompt/questions/dfm-class-articles.json"
SIBLINGS = paths.ROOT / "experiments/v3-judge/sets/dfm-siblings-all.json"


def build_prompts(set_path: Path, extra: int, seed: int) -> list[dict]:
    """The set's prompts (turn 0), then `extra` more drawn from the corpus; classes whose
    class-map entry is empty (no charter article, e.g. OPHAVSRET) are never used (R10)."""
    cmap = json.loads(CLASS_MAP.read_text(encoding="utf-8"))["classes"]
    first = {}
    for r in load_run(CORPUS):
        if r["turn_index"] == 0 and r["state"] == "ok" and r["prompt_id"] not in first:
            first[r["prompt_id"]] = {"prompt": r["messages"], "class": r["class"], "prompt_id": r["prompt_id"]}
    usable = {p: x for p, x in first.items() if cmap.get(x["class"])}
    chosen = list(dict.fromkeys(k[1] for k in json.loads(set_path.read_text())))
    missing = [p for p in chosen if p not in usable]
    if missing:
        raise ValueError(f"set prompts not usable (no turn 0 or no charter article): {missing}")
    pool = sorted(p for p in usable if p not in chosen)
    chosen += random.Random(seed).sample(pool, extra)
    return [usable[p] for p in chosen]


def batch_plan(G: int, per_device: int, accum: int, max_steps: int, n_prompts: int) -> dict:
    gen = per_device * accum
    if gen % G:
        raise ValueError(f"generation batch {per_device} x {accum} = {gen} is not a multiple of G={G} (R8)")
    per_step = gen // G
    return {"generation_batch": gen, "prompts_per_step": per_step, "prompts_needed": per_step * max_steps,
            "prompts_available": n_prompts, "prompts_repeat": per_step * max_steps > n_prompts}


def stub_post(url: str, body: dict, timeout: float) -> dict:
    """No judge: a reward from the answer's hash, so the training loop runs without pplx."""
    rows = []
    for r in body["records"]:
        h = int(hashlib.sha256(r["content"].encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        rows.append({"state": "ok", "reward_expected": round(h, 6), "decisions": [], "stub": True})
    return {"rows": rows}


def git_sha(folder: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="prompts and batch arithmetic only, no torch")
    ap.add_argument("--hrm-dir", default="/work/hrm-text-rlvr", help="clone of lgalke/hrm-text-rlvr")
    ap.add_argument("--judge-url", default="http://127.0.0.1:8100", help='"stub" runs without the judge')
    ap.add_argument("--run-id", default=None, help="default grpo-smoke-YYYYMMDD")
    ap.add_argument("--set", default=str(SIBLINGS), help="prompts used first (a key-list set file)")
    ap.add_argument("--extra-prompts", type=int, default=2)
    ap.add_argument("--num-generations", type=int, default=5)
    ap.add_argument("--per-device-train-batch-size", type=int, default=5)
    ap.add_argument("--gradient-accumulation-steps", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=4)
    ap.add_argument("--learning-rate", type=float, default=1e-5, help="Lukas's default, before the H/L dividers")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--max-completion-length", type=int, default=1280)
    ap.add_argument("--max-prompt-tokens", type=int, default=512)
    ap.add_argument("--scale-rewards", default="batch", choices=["batch", "group", "none"])
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save", action="store_true", help="save the trained model at the end")
    ap.add_argument("--report-to", default="none")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    run_id = args.run_id or f"grpo-smoke-{date.today():%Y%m%d}"
    out = paths.DATA / "grpo" / run_id
    prompts = build_prompts(Path(args.set), args.extra_prompts, args.seed)
    plan = batch_plan(args.num_generations, args.per_device_train_batch_size, args.gradient_accumulation_steps,
                      args.max_steps, len(prompts))
    print(f"[prompts] {len(prompts)}: {[p['prompt_id'] for p in prompts]}")
    print(f"[batch] {plan}")
    if args.dry_run:
        return
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty; pick another --run-id (runs are append-only)")

    import torch
    import transformers
    import trl
    from datasets import Dataset
    from transformers import AutoConfig, AutoTokenizer, TrainerCallback
    from trl import GRPOConfig
    sys.path.insert(0, args.hrm_dir)
    from train_grpo import (PrefixLMGRPOTrainer, compute_module_lr_scales, filter_by_prompt_length,
                            run_lr_scaling_check, run_self_check)

    instrument = None
    if args.judge_url != "stub":
        with urllib.request.urlopen(args.judge_url.rstrip("/") + "/health", timeout=30) as resp:
            instrument = json.loads(resp.read())["instrument"]
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left", truncation_side="left")
    dataset = filter_by_prompt_length(Dataset.from_list(prompts), tokenizer, args.max_prompt_tokens)
    # The repo has no generation_config.json; config.json carries eos_token_id (106 = <turn|>).
    model_config = AutoConfig.from_pretrained(MODEL, revision=REVISION)
    eos = model_config.eos_token_id if isinstance(model_config.eos_token_id, list) else [model_config.eos_token_id]
    eos_ids = {i for i in eos + [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids(d3_trl.TURN_END)]
               if i is not None}
    strip = tuple(s for s in (d3_trl.TURN_END, tokenizer.eos_token, tokenizer.pad_token) if s)
    reward = d3_trl.make_d3_reward(
        args.num_generations, args.judge_url, out, lambda ids: tokenizer.decode(ids, skip_special_tokens=False),
        eos_ids, args.max_completion_length, run_id, strip=strip,
        post=stub_post if args.judge_url == "stub" else d3_trl.post_json)
    reward.__name__ = "d3_reward"
    lr_scales = compute_module_lr_scales(model_config)

    class LogFile(TrainerCallback):
        """Every log dict to train-log.jsonl, with the reward's per-call metrics if TRL had no log_metric."""
        def on_log(self, a, state, control, logs=None, **kw):
            logs = dict(logs or {})
            pending = reward.state["pending"]
            if pending and not any(k.startswith("d3/") for k in logs):
                for k in pending[0]:
                    vals = [m[k] for m in pending if m[k] is not None]
                    logs[k] = sum(vals) / len(vals) if vals else None
            pending.clear()
            logs["time"] = datetime.now(timezone.utc).isoformat()
            if torch.cuda.is_available():
                logs["gpu/peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                logs["gpu/peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
            with (out / "train-log.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step": state.global_step, **logs}) + "\n")

    config = GRPOConfig(
        output_dir=str(out / "trainer"),
        model_init_kwargs={"dtype": "bfloat16", "attn_implementation": "sdpa", "revision": REVISION},
        chat_template_kwargs={"enable_thinking": False},
        beta=args.beta, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
        num_generations=args.num_generations, per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps, learning_rate=args.learning_rate,
        max_steps=args.max_steps, max_completion_length=args.max_completion_length,
        mask_truncated_completions=True, scale_rewards=args.scale_rewards,
        logging_steps=1, save_strategy="steps" if args.save else "no", eval_strategy="no",
        seed=args.seed, bf16=True, gradient_checkpointing=True, use_vllm=False,
        report_to=[] if args.report_to == "none" else [args.report_to], log_completions=False,
        remove_unused_columns=False)
    trainer = PrefixLMGRPOTrainer(model=MODEL, reward_funcs=[reward], args=config, train_dataset=dataset,
                                  processing_class=tokenizer, prefill_ids=[], lr_scales=lr_scales,
                                  callbacks=[LogFile()])
    run_self_check(trainer, tokenizer, False, "")
    run_lr_scaling_check(trainer, args.learning_rate)

    out.mkdir(parents=True, exist_ok=True)
    meta = {"run_id": run_id, "started": datetime.now(timezone.utc).isoformat(), "model": MODEL,
            "revision": REVISION, "code_commit": git_sha(paths.ROOT), "hrm_commit": git_sha(Path(args.hrm_dir)),
            "hrm_commit_expected": HRM_COMMIT, "versions": {"torch": torch.__version__, "trl": trl.__version__,
                                                            "transformers": transformers.__version__},
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "judge_url": args.judge_url, "judge_instrument": instrument, "args": vars(args), "batch": plan,
            "lr_scales": lr_scales, "eos_ids": sorted(eos_ids), "strip": list(strip),
            "prompts": [p["prompt_id"] for p in dataset],
            "env": {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF")},
            "grpo": {k: getattr(config, k, None) for k in ("loss_type", "scale_rewards", "generation_batch_size",
                                                           "steps_per_generation", "num_iterations", "epsilon",
                                                           "mask_truncated_completions", "top_k", "top_p")}}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n", encoding="utf-8")
    if meta["hrm_commit"] != HRM_COMMIT:
        print(f"[warn] hrm-text-rlvr at {meta['hrm_commit']}, read at {HRM_COMMIT}: diff its main() pieces first")
    trainer.train()
    if args.save:
        trainer.save_model(str(out / "model"))
        tokenizer.save_pretrained(str(out / "model"))
    print(f"[done] {out}")


if __name__ == "__main__":
    main()
