"""Phases 2-3 of the DFM charter classifier: base Mimir v1.5 fine-tuned to answer "yes" / "no" (next-token
classification, Sharma et al. 2025 §3.4) on the rows of build_clf_data.py.

The SFT baseline's pieces unchanged (train_sft.py: prompt rendering, PrefixLM mask, loss on the answer + <turn|> only,
Lukas's H/L learning-rate groups, float32 master weights); the "answer" is the single token "yes" or "no". Validation
loss each epoch, the best epoch kept (load_best_model_at_end). --smoke: 5 steps, no evaluation, for the phase-2 check.
Writes data/classifier/<run-id>/ (meta.json, train-log.jsonl, model/). Plan: decisions-log 2026-11-16.

    python experiments/classifier/train_clf.py --dry-run
    CUDA_VISIBLE_DEVICES=0 python experiments/classifier/train_clf.py --run-id clf-smoke --smoke
    CUDA_VISIBLE_DEVICES=0 python experiments/classifier/train_clf.py --run-id clf-dfm1088-s42
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from lib import paths

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sft"))
sys.path.insert(0, str(HERE))
from train_sft import (HRM_COMMIT, MODEL, REVISION, check_examples, collate, encode, git_sha,  # noqa: E402
                       lr_group_trainer, sha16)
from build_clf_data import LABELS, OUT as DATA, TEMPLATE  # noqa: E402


def load_rows(split: str) -> list[dict]:
    return [json.loads(x) for x in (DATA / f"dfm1088-{split}.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]


def label_ids(tok) -> dict[str, int]:
    """"yes" / "no" must each be one token, and encode() must put exactly that token first in the target."""
    ids = {}
    for lab in LABELS:
        t = tok(lab, add_special_tokens=False)["input_ids"]
        if len(t) != 1:
            raise SystemExit(f"{lab!r} is {len(t)} tokens ({t}); the classifier needs single-token labels")
        e = encode(tok, "x", lab)
        n = e["token_type_ids"].count(1)
        if e["labels"][n] != t[0]:
            raise SystemExit(f"encode() starts the {lab!r} target with {e['labels'][n]}, not {t[0]}")
        ids[lab] = t[0]
    return ids


def check_mask_reaches_model_clf(model, tok, rows: list[dict], torch) -> dict:
    """train_sft's check for a one-token label: the prefix mask must change the loss (token_type_ids reach the
    model). Unlike SFT it need not lower it at base: base Mimir was never trained to answer this question."""
    b = {k: v.to(model.device) for k, v in collate([encode(tok, r["prompt"], r["response"]) for r in rows[:4]],
                                                   tok.pad_token_id, torch).items()}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        on = model(**b).loss.item()
        off = model(**{**b, "token_type_ids": torch.zeros_like(b["token_type_ids"])}).loss.item()
    print(f"[self-check] label loss: prefix mask {on:.4f}, fully causal {off:.4f}")
    if abs(on - off) < 1e-4:
        raise SystemExit("the prefix mask does not change the loss: check that token_type_ids reach the model")
    return {"loss_prefix": on, "loss_causal": off}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="counts only, no torch")
    ap.add_argument("--selftest", action="store_true", help="all checks on the real model, then exit")
    ap.add_argument("--smoke", action="store_true", help="5 steps, no evaluation (phase-2 check)")
    ap.add_argument("--hrm-dir", default="/work/hrm-text-rlvr")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--per-device-train-batch-size", type=int, default=4)
    ap.add_argument("--gradient-accumulation-steps", type=int, default=4)
    ap.add_argument("--learning-rate", type=float, default=1e-5, help="the SFT baselines' base LR, before H/L dividers")
    ap.add_argument("--max-length", type=int, default=1536)
    ap.add_argument("--master-dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    meta_data = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    if meta_data["template"] != TEMPLATE:
        raise SystemExit("data/classifier was built with another template; rerun build_clf_data.py")
    data = {s: load_rows(s) for s in ("train", "val")}
    steps = 5 if args.smoke else int(len(data["train"]) * args.epochs) // (args.per_device_train_batch_size * args.gradient_accumulation_steps)
    print(f"[data] train {len(data['train'])} rows, val {len(data['val'])} rows; ~{steps} steps")
    if args.dry_run:
        return
    run_id = args.run_id or f"clf-selftest-{datetime.now():%Y%m%d-%H%M}"
    out = DATA / run_id
    if not args.selftest and out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty; pick another --run-id (runs are append-only)")

    import torch
    import transformers
    from datasets import Dataset
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments
    sys.path.insert(0, args.hrm_dir)
    from train_grpo import PrefixLMGRPOTrainer, compute_module_lr_scales, run_lr_scaling_check

    ClfTrainer = lr_group_trainer(Trainer, PrefixLMGRPOTrainer)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    ids = label_ids(tok)
    print(f"[self-check] labels are single tokens: {ids}")
    check_examples(tok, data["train"])
    enc = {s: [encode(tok, r["prompt"], r["response"]) for r in rows] for s, rows in data.items()}
    lens = sorted(len(e["input_ids"]) for e in enc["train"] + enc["val"])
    length = {"max": lens[-1], "p95": lens[int(.95 * len(lens))], "median": lens[len(lens) // 2]}
    print(f"[lengths] tokens {length}")
    if lens[-1] > args.max_length:
        raise SystemExit(f"{sum(x > args.max_length for x in lens)} rows exceed --max-length {args.max_length}")
    targets = {sum(1 for t in e["labels"] if t != -100) for e in enc["train"]}
    if targets != {2}:
        raise SystemExit(f"each target should be the label + <turn|> (2 tokens), got lengths {targets}")

    lr_scales = compute_module_lr_scales(AutoConfig.from_pretrained(MODEL, revision=REVISION))
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=getattr(torch, args.master_dtype),
                                                 attn_implementation="sdpa").to("cuda")
    mask_check = check_mask_reaches_model_clf(model, tok, data["train"], torch)

    class LogFile(TrainerCallback):
        def on_log(self, a, state, control, logs=None, **kw):
            row = {"step": state.global_step, **(logs or {}), "time": datetime.now(timezone.utc).isoformat(),
                   "gpu/peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
            with (out / "train-log.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")

    per_epoch = "no" if args.smoke else "epoch"
    config = TrainingArguments(
        output_dir=str(out / "trainer"), num_train_epochs=args.epochs, learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size, per_device_eval_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps, lr_scheduler_type="linear",
        max_steps=5 if args.smoke else -1, logging_steps=1, eval_strategy=per_epoch, save_strategy=per_epoch,
        load_best_model_at_end=not args.smoke, metric_for_best_model="eval_loss", greater_is_better=False,
        save_only_model=True, seed=args.seed, bf16=True, gradient_checkpointing=True, report_to=[],
        remove_unused_columns=False)
    trainer = ClfTrainer(model=model, args=config, train_dataset=Dataset.from_list(enc["train"]),
                         eval_dataset=Dataset.from_list(enc["val"]), processing_class=tok,
                         data_collator=lambda rows: collate(rows, tok.pad_token_id, torch), lr_scales=lr_scales,
                         callbacks=[LogFile()])
    run_lr_scaling_check(trainer, args.learning_rate)
    dtypes = sorted({str(p.dtype) for p in trainer.model.parameters()})
    if dtypes != [f"torch.{args.master_dtype}"]:
        raise SystemExit(f"weights are {dtypes}, expected torch.{args.master_dtype}")
    if args.selftest:
        print("[selftest] all checks passed; no training")
        return

    out.mkdir(parents=True, exist_ok=True)
    meta = {"run_id": run_id, "started": datetime.now(timezone.utc).isoformat(), "model": MODEL, "revision": REVISION,
            "data": {s: {"file": f"dfm1088-{s}.jsonl", "sha16": sha16(DATA / f"dfm1088-{s}.jsonl"), "rows": len(v)}
                     for s, v in data.items()},
            "data_meta": {k: meta_data[k] for k in ("dataset", "dataset_revision", "source_sha16", "template_sha16",
                                                    "val_share", "seed")},
            "label_ids": ids, "code_commit": git_sha(paths.ROOT), "hrm_commit": git_sha(Path(args.hrm_dir)),
            "hrm_commit_expected": HRM_COMMIT,
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
            "gpu": torch.cuda.get_device_name(0), "args": vars(args), "lr_scales": lr_scales, "weight_dtypes": dtypes,
            "token_lengths": length, "mask_check": mask_check, "planned_steps": steps,
            "env": {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF")}}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n", encoding="utf-8")
    trainer.train()
    best = trainer.state.best_model_checkpoint
    trainer.save_model(str(out / "model"))
    tok.save_pretrained(str(out / "model"))
    meta |= {"finished": datetime.now(timezone.utc).isoformat(), "best_checkpoint": best,
             "best_eval_loss": trainer.state.best_metric}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"[done] {out} (best checkpoint {best}, eval loss {trainer.state.best_metric})")


if __name__ == "__main__":
    main()
