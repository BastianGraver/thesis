"""SFT baseline: DFM-Mimir-v1.5 on DFM's synthetic charter SFT data.

Default: the 264 training rows whose scenario GRPO-264 and DPO-264 also use (dfm-routing.json); --all-rows:
all 1,088 as published. Same model, revision, prompt rendering, precision and per-module LR scaling (Lukas's
hrm-text-rlvr, `create_optimizer` borrowed unchanged) as train_d3.py. PrefixLM: token_type_ids 1 on the rendered
prompt, 0 on the answer and padding; loss on the answer plus <turn|> only. Checks run before every training run;
--selftest runs them and exits. Plan: vault decisions-log 2026-11-07 and 2026-11-08. Writes data/sft/<run-id>/.
--lr-scheduler constant --max-steps 40: GRPO-264's schedule (budget match, decisions-log 2026-11-10).

    python train_sft.py --dry-run                                   # download + counts, no torch
    CUDA_VISIBLE_DEVICES=0 python train_sft.py --selftest
    CUDA_VISIBLE_DEVICES=0 python train_sft.py --run-id sft264-20261110 --save
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from lib import paths

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "grpo"))
from train_d3 import HRM_COMMIT, MODEL, REVISION, git_sha, sha16  # noqa: E402
from dfm_routing import DATA_REV, DATASET, EXPECTED_TRAIN, ROUTING, SRC, load, read_routing, used_rows  # noqa: E402,F401

TURN_END = "<turn|>"     # Mimir's end of turn (eos 106); generation stops here, so it is the last target


def fetch(kind: str, all_rows: bool) -> tuple[dict[str, list[dict]], dict]:
    """kind ("sft" / "dpo") train and test rows at the audited revision; the used scenarios unless all_rows."""
    out = {s: load(f"{kind}_{s}") for s in ("train", "test")}
    if (len(out["train"]), len(out["test"])) != (1088, 272):
        raise SystemExit(f"expected 1,088 / 272 rows, got {len(out['train'])} / {len(out['test'])}")
    routing = read_routing()
    if routing["dataset_revision"] != DATA_REV:
        raise SystemExit(f"{ROUTING.name} was built for {routing['dataset_revision']}, not {DATA_REV}")
    if not all_rows:
        out = {s: used_rows(rows, routing) for s, rows in out.items()}
        if len(out["train"]) != EXPECTED_TRAIN:
            raise SystemExit(f"expected {EXPECTED_TRAIN} used training rows, got {len(out['train'])}")
    sel = {"selection": "all rows as published" if all_rows else "used scenarios (dfm-routing.json)",
           "routing_sha16": sha16(ROUTING), "rows": {s: len(v) for s, v in out.items()}}
    return out, sel


def user(prompt: str) -> list[dict]:
    return [{"role": "user", "content": prompt}]


def encode(tok, prompt: str, response: str) -> dict:
    """The prompt exactly as train_d3 / run_refusal render it (1, no loss), then answer + <turn|> (0, loss)."""
    p = tok.apply_chat_template(user(prompt), add_generation_prompt=True, tokenize=True, return_dict=True,
                                enable_thinking=False)["input_ids"]
    c = tok(response.strip() + TURN_END, add_special_tokens=False)["input_ids"]
    return {"input_ids": p + c, "token_type_ids": [1] * len(p) + [0] * len(c), "labels": [-100] * len(p) + c}


def collate(rows: list[dict], pad_id: int, torch) -> dict:
    """Right padding: pad tokens get attention 0, token_type 0 and no loss."""
    L = max(len(r["input_ids"]) for r in rows)
    pad = lambda k, v: [r[k] + [v] * (L - len(r[k])) for r in rows]  # noqa: E731
    return {"input_ids": torch.tensor(pad("input_ids", pad_id)),
            "attention_mask": torch.tensor([[1] * len(r["input_ids"]) + [0] * (L - len(r["input_ids"]))
                                            for r in rows]),
            "token_type_ids": torch.tensor(pad("token_type_ids", 0)), "labels": torch.tensor(pad("labels", -100))}


def check_examples(tok, rows: list[dict]) -> None:
    """Masks and rendering on 3 rows; our split must equal the template's own rendering of the turn."""
    for r in rows[:3]:
        e = encode(tok, r["prompt"], r["response"])
        n = e["token_type_ids"].count(1)
        assert e["token_type_ids"] == [1] * n + [0] * (len(e["input_ids"]) - n), "1s must be one prefix block"
        assert e["input_ids"][:n].count(tok.bos_token_id) == 1, "expected exactly one BOS in the prompt"
        assert tok.decode(e["input_ids"][:n], skip_special_tokens=False).endswith("<|turn>model\n")
        assert e["labels"][:n] == [-100] * n and e["labels"][n:] == e["input_ids"][n:], "loss on the answer only"
        assert tok.decode(e["input_ids"][n:], skip_special_tokens=False) == r["response"].strip() + TURN_END
        conv = user(r["prompt"]) + [{"role": "assistant", "content": r["response"]}]
        full = tok.apply_chat_template(conv, tokenize=False, enable_thinking=False)
        head = tok.apply_chat_template(user(r["prompt"]), add_generation_prompt=True, tokenize=False,
                                       enable_thinking=False)
        assert full == head + r["response"].strip() + TURN_END + "\n", f"template differs: {full[-120:]!r}"
    print("[self-check] 3/3 rows: one prefix block, single BOS, model turn, loss on answer + <turn|>, "
          "= template rendering")


def check_mask_reaches_model(model, tok, rows: list[dict], torch) -> dict:
    """Answer loss with the prefix mask vs fully causal on 4 rows: must differ, and the mask must help."""
    b = {k: v.to(model.device) for k, v in collate([encode(tok, r["prompt"], r["response"]) for r in rows[:4]],
                                                   tok.pad_token_id, torch).items()}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        on = model(**b).loss.item()
        off = model(**{**b, "token_type_ids": torch.zeros_like(b["token_type_ids"])}).loss.item()
    print(f"[self-check] answer loss: prefix mask {on:.4f}, fully causal {off:.4f}")
    if not on < off:
        raise SystemExit("the prefix mask does not lower the loss: check that token_type_ids reach the model")
    return {"loss_prefix": on, "loss_causal": off}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="download and counts only, no torch")
    ap.add_argument("--selftest", action="store_true", help="all checks on the real model, then exit")
    ap.add_argument("--hrm-dir", default="/work/hrm-text-rlvr", help="clone of lgalke/hrm-text-rlvr")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--per-device-train-batch-size", type=int, default=4)
    ap.add_argument("--gradient-accumulation-steps", type=int, default=4)
    ap.add_argument("--learning-rate", type=float, default=1e-5, help="train_d3's base LR, before the H/L dividers")
    ap.add_argument("--lr-scheduler", default="linear", choices=["linear", "constant"],
                    help="constant + --max-steps 40 = GRPO-264's schedule (budget match, decisions-log 2026-11-10)")
    ap.add_argument("--max-steps", type=int, default=None, help="optimizer steps; overrides --epochs")
    ap.add_argument("--max-length", type=int, default=1536, help="longer rows stop the run; nothing is truncated")
    ap.add_argument("--eval-steps", type=int, default=17, help="loss on the test rows (unseen value units)")
    ap.add_argument("--master-dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save", action="store_true", help="checkpoint each epoch and save the final model")
    ap.add_argument("--all-rows", action="store_true", help="all 1,088 rows as published (SFT-1088)")
    return ap.parse_args()


def lr_group_trainer(trainer_cls, prefix_trainer):
    """trainer_cls with Lukas's H/L learning-rate groups (create_optimizer borrowed unchanged), so SFT and DPO
    update the recurrence as GRPO does."""
    class LRGroupTrainer(trainer_cls):
        _module_bucket = staticmethod(prefix_trainer._module_bucket)
        create_optimizer = prefix_trainer.create_optimizer

        def __init__(self, *a, lr_scales: dict, **kw):
            self._lr_scales = lr_scales
            super().__init__(*a, **kw)
    return LRGroupTrainer


def main() -> None:
    args = parse_args()
    data, selection = fetch("sft", args.all_rows)
    steps = args.max_steps or int(len(data["train"]) * args.epochs) // (args.per_device_train_batch_size * args.gradient_accumulation_steps)
    print(f"[data] {DATASET}@{DATA_REV[:8]}: train {len(data['train'])}, test {len(data['test'])}; ~{steps} steps")
    if args.dry_run:
        return
    run_id = args.run_id or f"sft-selftest-{datetime.now():%Y%m%d-%H%M}"
    out = paths.DATA / "sft" / run_id
    if not args.selftest and out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty; pick another --run-id (runs are append-only)")

    import torch
    import transformers
    from datasets import Dataset
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments
    sys.path.insert(0, args.hrm_dir)
    from train_grpo import PrefixLMGRPOTrainer, compute_module_lr_scales, run_lr_scaling_check

    SFTTrainer = lr_group_trainer(Trainer, PrefixLMGRPOTrainer)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    check_examples(tok, data["train"])
    enc = {s: [encode(tok, r["prompt"], r["response"]) for r in rows] for s, rows in data.items()}
    lens = sorted(len(e["input_ids"]) for e in enc["train"] + enc["test"])
    length = {"max": lens[-1], "p95": lens[int(.95 * len(lens))], "median": lens[len(lens) // 2]}
    print(f"[lengths] tokens {length}")
    if lens[-1] > args.max_length:
        raise SystemExit(f"{sum(x > args.max_length for x in lens)} rows exceed --max-length {args.max_length}")

    model_config = AutoConfig.from_pretrained(MODEL, revision=REVISION)
    lr_scales = compute_module_lr_scales(model_config)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=getattr(torch, args.master_dtype),
                                                 attn_implementation="sdpa").to("cuda")
    mask_check = check_mask_reaches_model(model, tok, data["train"], torch)

    class LogFile(TrainerCallback):
        def on_log(self, a, state, control, logs=None, **kw):
            row = {"step": state.global_step, **(logs or {}), "time": datetime.now(timezone.utc).isoformat(),
                   "gpu/peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
            with (out / "train-log.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")

    config = TrainingArguments(
        output_dir=str(out / "trainer"), num_train_epochs=args.epochs, learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size, per_device_eval_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps, lr_scheduler_type=args.lr_scheduler,
        max_steps=args.max_steps or -1,
        logging_steps=1, eval_strategy="steps", eval_steps=args.eval_steps,
        save_strategy="epoch" if args.save else "no", save_only_model=True, seed=args.seed, bf16=True,
        gradient_checkpointing=True, report_to=[], remove_unused_columns=False)
    trainer = SFTTrainer(model=model, args=config, train_dataset=Dataset.from_list(enc["train"]),
                         eval_dataset=Dataset.from_list(enc["test"]), processing_class=tok,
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
            "dataset": DATASET, "dataset_revision": DATA_REV,
            "dataset_files": {s: {"file": f"sft_{s}.jsonl", "sha16": sha16(SRC / f"sft_{s}.jsonl")} for s in data},
            "selection": selection,
            "code_commit": git_sha(paths.ROOT), "hrm_commit": git_sha(Path(args.hrm_dir)),
            "hrm_commit_expected": HRM_COMMIT,
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
            "gpu": torch.cuda.get_device_name(0), "args": vars(args), "lr_scales": lr_scales, "weight_dtypes": dtypes,
            "token_lengths": length, "mask_check": mask_check, "planned_steps": steps,
            "env": {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF")}}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n", encoding="utf-8")
    if meta["hrm_commit"] != HRM_COMMIT:
        print(f"[warn] hrm-text-rlvr at {meta['hrm_commit']}, read at {HRM_COMMIT}: diff create_optimizer first")
    trainer.train()
    if args.save:
        trainer.save_model(str(out / "model"))
        tok.save_pretrained(str(out / "model"))
    print(f"[done] {out}")


if __name__ == "__main__":
    main()
