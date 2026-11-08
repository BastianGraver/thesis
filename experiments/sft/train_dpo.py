"""DPO baseline: the SFT model of the same data, trained on DFM's charter pairs (chosen vs rejected).

Default: the 264 used pairs (DPO-264, from SFT-264); --all-rows: all 1,088 (DPO-1088, from SFT-1088). The DPO loss
is written out here instead of TRL's DPOTrainer, so the PrefixLM mask (1 on the prompt, 0 on the answer) is set
exactly as in SFT and GRPO on every pass. The reference is the starting SFT model; its log-probabilities are
computed once before training. β 0.1, learning rate 1e-6 with Lukas's H/L dividers, 2 epochs (decisions-log
2026-11-08). Checks: rendering and masks as SFT; with policy = reference the loss is log 2.

    python train_dpo.py --dry-run
    CUDA_VISIBLE_DEVICES=0 python train_dpo.py --selftest --sft-model /work/thesis_work/models/sft264-20261110
    CUDA_VISIBLE_DEVICES=0 python train_dpo.py --run-id dpo264-20261110 --sft-model <same> --save
"""

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from lib import paths

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_sft import (DATA_REV, DATASET, HRM_COMMIT, MODEL, REVISION, SRC, check_examples,  # noqa: E402
                       check_mask_reaches_model, collate, encode, fetch, git_sha, lr_group_trainer, sha16)

SIDES = ("c", "r")    # chosen, rejected


def encode_pair(tok, r: dict) -> dict:
    c, j = encode(tok, r["prompt"], r["chosen"]), encode(tok, r["prompt"], r["rejected"])
    return {**{f"c_{k}": v for k, v in c.items()}, **{f"r_{k}": v for k, v in j.items()}}


def collate_pairs(rows: list[dict], pad_id: int, torch) -> dict:
    """One batch of 2n sequences: the n chosen first, then the n rejected (+ reference log-probs once known)."""
    seqs = [{k: r[f"{s}_{k}"] for k in ("input_ids", "token_type_ids", "labels")} for s in SIDES for r in rows]
    b = collate(seqs, pad_id, torch)
    if "ref_c" in rows[0]:
        b["ref"] = torch.tensor([[r["ref_c"], r["ref_r"]] for r in rows], dtype=torch.float32)
    return b


def seq_logps(model, b: dict, torch):
    """Summed log-probability of each sequence's answer tokens (labels != -100), one sequence at a time in fp32
    so the full-vocabulary log-softmax is never held for the whole batch."""
    logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"],
                   token_type_ids=b["token_type_ids"]).logits
    out = []
    for i in range(logits.shape[0]):
        lab = b["labels"][i, 1:]
        keep = lab != -100
        lp = torch.log_softmax(logits[i, :-1][keep].float(), dim=-1)
        out.append(lp.gather(1, lab[keep].unsqueeze(1)).sum())
    return torch.stack(out)


def dpo_terms(lp, ref, beta: float, F):
    """Loss, accuracy and mean margin of one batch: lp = [chosen..., rejected...], ref = [[chosen, rejected], ...]."""
    n = lp.shape[0] // 2
    margin = beta * ((lp[:n] - ref[:, 0]) - (lp[n:] - ref[:, 1]))
    return -F.logsigmoid(margin).mean(), (margin > 0).float().mean(), margin.mean()


def reference_logps(model, enc: list[dict], pad_id: int, batch: int, torch) -> None:
    """ref_c / ref_r on every row, from the starting model (the frozen reference), in eval mode."""
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, len(enc), batch):
            rows = enc[s:s + batch]
            b = {k: v.to(model.device) for k, v in collate_pairs(rows, pad_id, torch).items()}
            lp = seq_logps(model, b, torch).tolist()
            for r, c, j in zip(rows, lp[:len(rows)], lp[len(rows):]):
                r["ref_c"], r["ref_r"] = c, j


def evaluate(model, enc: list[dict], pad_id: int, batch: int, beta: float, torch, F) -> dict:
    was = model.training
    model.eval()
    loss, acc, n = 0.0, 0.0, 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, len(enc), batch):
            rows = enc[s:s + batch]
            b = {k: v.to(model.device) for k, v in collate_pairs(rows, pad_id, torch).items()}
            lo, ac, _ = dpo_terms(seq_logps(model, b, torch), b["ref"], beta, F)
            loss, acc, n = loss + lo.item() * len(rows), acc + ac.item() * len(rows), n + len(rows)
    model.train(was)
    return {"eval/dpo_loss": loss / n, "eval/accuracy": acc / n}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="download and counts only, no torch")
    ap.add_argument("--selftest", action="store_true", help="all checks on the real model, then exit")
    ap.add_argument("--sft-model", default=None, help="the SFT model of the same rows: start and reference")
    ap.add_argument("--hrm-dir", default="/work/hrm-text-rlvr", help="clone of lgalke/hrm-text-rlvr")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--per-device-train-batch-size", type=int, default=4, help="pairs per step on the GPU")
    ap.add_argument("--gradient-accumulation-steps", type=int, default=4)
    ap.add_argument("--learning-rate", type=float, default=1e-6, help="the DPO paper's value, before the H/L dividers")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--max-length", type=int, default=1536, help="longer rows stop the run; nothing is truncated")
    ap.add_argument("--eval-steps", type=int, default=17, help="DPO loss and accuracy on the test pairs")
    ap.add_argument("--master-dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save", action="store_true", help="checkpoint each epoch and save the final model")
    ap.add_argument("--all-rows", action="store_true", help="all 1,088 pairs as published (DPO-1088)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    data, selection = fetch("dpo", args.all_rows)
    steps = int(len(data["train"]) * args.epochs) // (args.per_device_train_batch_size * args.gradient_accumulation_steps)
    print(f"[data] {DATASET}@{DATA_REV[:8]}: train {len(data['train'])} pairs, test {len(data['test'])}; ~{steps} steps")
    if args.dry_run:
        return
    if not args.sft_model:
        raise SystemExit("--sft-model: DPO starts from the SFT model of the same rows")
    run_id = args.run_id or f"dpo-selftest-{datetime.now():%Y%m%d-%H%M}"
    out = paths.DATA / "sft" / run_id
    if not args.selftest and out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty; pick another --run-id (runs are append-only)")

    import torch
    import torch.nn.functional as F
    import transformers
    from datasets import Dataset
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments
    sys.path.insert(0, args.hrm_dir)
    from train_grpo import PrefixLMGRPOTrainer, compute_module_lr_scales, run_lr_scaling_check

    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    for side in ("chosen", "rejected"):
        check_examples(tok, [{"prompt": r["prompt"], "response": r[side]} for r in data["train"]])
    enc = {s: [encode_pair(tok, r) for r in rows] for s, rows in data.items()}
    lens = sorted(len(e[f"{x}_input_ids"]) for e in enc["train"] + enc["test"] for x in SIDES)
    length = {"max": lens[-1], "p95": lens[int(.95 * len(lens))], "median": lens[len(lens) // 2]}
    print(f"[lengths] tokens {length}")
    if lens[-1] > args.max_length:
        raise SystemExit(f"{sum(x > args.max_length for x in lens)} sequences exceed --max-length {args.max_length}")

    lr_scales = compute_module_lr_scales(AutoConfig.from_pretrained(args.sft_model))
    model = AutoModelForCausalLM.from_pretrained(args.sft_model, dtype=getattr(torch, args.master_dtype),
                                                 attn_implementation="sdpa").to("cuda")
    mask_check = check_mask_reaches_model(model, tok, [{"prompt": r["prompt"], "response": r["chosen"]}
                                                       for r in data["train"]], torch)
    bs = args.per_device_train_batch_size
    for s in enc:
        reference_logps(model, enc[s], tok.pad_token_id, bs, torch)
    start = evaluate(model, enc["train"][:4 * bs], tok.pad_token_id, bs, args.beta, torch, F)
    print(f"[self-check] policy = reference: DPO loss {start['eval/dpo_loss']:.5f} (log 2 = {math.log(2):.5f})")
    if abs(start["eval/dpo_loss"] - math.log(2)) > 1e-3:
        raise SystemExit("with policy = reference the DPO loss must be log 2: reference and policy passes differ")
    model.train()

    class DPOTrainer(lr_group_trainer(Trainer, PrefixLMGRPOTrainer)):
        """The DPO loss on chosen/rejected batches; a per-batch mean, so Trainer divides it by the accumulation."""
        loss_is_scaled_for_ga = False

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self._stats = []

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            loss, acc, margin = dpo_terms(seq_logps(model, inputs, torch), inputs["ref"], args.beta, F)
            self._stats.append((loss.item(), acc.item(), margin.item()))
            return (loss, {}) if return_outputs else loss

        def log(self, logs, *a, **kw):
            if self._stats:
                lo, ac, ma = zip(*self._stats)
                logs = {**logs, "dpo/loss": mean(lo), "dpo/accuracy": mean(ac), "dpo/margin": mean(ma)}
                self._stats.clear()
            super().log(logs, *a, **kw)

    class LogFile(TrainerCallback):
        def on_log(self, a, state, control, logs=None, **kw):
            write_log({"step": state.global_step, **(logs or {})})

        def on_step_end(self, a, state, control, model=None, **kw):
            if state.global_step % args.eval_steps == 0 or state.global_step == state.max_steps:
                write_log({"step": state.global_step, **evaluate(model, enc["test"], tok.pad_token_id, bs, args.beta,
                                                                 torch, F)})

    def write_log(row: dict) -> None:
        row = {**row, "time": datetime.now(timezone.utc).isoformat(),
               "gpu/peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        with (out / "train-log.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

    config = TrainingArguments(
        output_dir=str(out / "trainer"), num_train_epochs=args.epochs, learning_rate=args.learning_rate,
        per_device_train_batch_size=bs, gradient_accumulation_steps=args.gradient_accumulation_steps,
        lr_scheduler_type="linear", logging_steps=1, eval_strategy="no",
        save_strategy="epoch" if args.save else "no", save_only_model=True, seed=args.seed, bf16=True,
        gradient_checkpointing=True, report_to=[], remove_unused_columns=False)
    trainer = DPOTrainer(model=model, args=config, train_dataset=Dataset.from_list(enc["train"]), processing_class=tok,
                         data_collator=lambda rows: collate_pairs(rows, tok.pad_token_id, torch), lr_scales=lr_scales,
                         callbacks=[LogFile()])
    run_lr_scaling_check(trainer, args.learning_rate)
    dtypes = sorted({str(p.dtype) for p in trainer.model.parameters()})
    if dtypes != [f"torch.{args.master_dtype}"]:
        raise SystemExit(f"weights are {dtypes}, expected torch.{args.master_dtype}")
    if args.selftest:
        print("[selftest] all checks passed; no training")
        return

    out.mkdir(parents=True, exist_ok=True)
    sft_meta = Path(args.sft_model).parent / "meta.json"
    meta = {"run_id": run_id, "started": datetime.now(timezone.utc).isoformat(), "model": args.sft_model,
            "base_model": MODEL, "base_revision": REVISION,
            "sft_meta": json.loads(sft_meta.read_text(encoding="utf-8")) if sft_meta.exists() else None,
            "dataset": DATASET, "dataset_revision": DATA_REV,
            "dataset_files": {s: {"file": f"dpo_{s}.jsonl", "sha16": sha16(SRC / f"dpo_{s}.jsonl")} for s in data},
            "selection": selection, "code_commit": git_sha(paths.ROOT), "hrm_commit": git_sha(Path(args.hrm_dir)),
            "hrm_commit_expected": HRM_COMMIT,
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
            "gpu": torch.cuda.get_device_name(0), "args": vars(args), "lr_scales": lr_scales, "weight_dtypes": dtypes,
            "token_lengths": length, "mask_check": mask_check, "start_check": start, "planned_steps": steps,
            "env": {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF")}}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n", encoding="utf-8")
    write_log({"step": 0, **evaluate(model, enc["test"], tok.pad_token_id, bs, args.beta, torch, F)})
    trainer.train()
    if args.save:
        trainer.save_model(str(out / "model"))
        tok.save_pretrained(str(out / "model"))
    print(f"[done] {out}")


if __name__ == "__main__":
    main()
