"""GRPO on DFM-Mimir-v1.5 with the D3 reward from the pplx judge server.

Lukas's hrm-text-rlvr trainer pieces (PrefixLMGRPOTrainer: Mimir's bidirectional prompt;
per-module LR) under our own main(): Mimir pinned at 521b40b3 (the corpus revision),
prompts from the Mimir corpus (turn 0 messages + class; classes without charter articles
left out), reward d3_trl against judge_server.py, G = 5, scale_rewards "batch", T 0.7 /
top_p 0.95 / top_k 0 as in the corpus, no reasoning, cap 1,280 with truncated completions
masked and not judged, eval off, nothing saved unless --save. Writes data/grpo/<run_id>/:
meta.json, train-log.jsonl, judge-rows.jsonl, rollouts.jsonl. Plan 2026-10-14 (step 2
card); vault decisions-log 2026-10-12 (R1, R11) and 2026-10-14. Real run 1: --split (the
committed train/held-out file), checkpoints with --save-steps, the ceiling trigger checked
in-run at --trigger-step (open-questions 2026-10-14 "Real run 1"). Weights are kept in
float32 and computed in bf16 (--master-dtype; run 1a in pure bf16 lost every update to a
weight >= 1e-2 to rounding, weight_delta.py, 2026-10-16). --gen-chunk generates a step's
answers in chunks: Mimir's 128 layer passes per token make the KV cache of 40 answers ~56 GB.
Plan 2026-10-17: timing/* per step, --stream-judge (A), --offload-adam (C), --probe-offload,
--lora (Lukas's LoraConfig), --lr-scheduler, --num-iterations, --h-lr-scale / --l-lr-scale.
--doc odin trains on the ODIN Constitution (Phase 2 A3); the run stops unless the judge's
/health reports that document with the same question and class-map digests. --reward length / random
replace the judge for the ablation controls (decisions-log 2026-11-10). --reward classifier takes the reward from
classifier/clf_server.py at --judge-url (log-odds of the DFM charter classifier; run 3).

    python train_d3.py --dry-run          # prompts + batch arithmetic, no torch
    python train_d3.py --write-split sets/real-run-1-split.json
    python train_d3.py --hrm-dir /work/hrm-text-rlvr --judge-url stub --max-steps 2
    python train_d3.py --hrm-dir /work/hrm-text-rlvr --judge-url http://127.0.0.1:8100
"""

import argparse
import gc
import hashlib
import json
import os
import random
import subprocess
import sys
import time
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
BAKEOFF = paths.ROOT / "experiments/v3-judge/sets/dfm-bakeoff-60.json"   # Bastian's rated 40: held out
QDIR = paths.ROOT / "experiments/meta-prompt/questions"
DOCS = {"dfm": ("dfm-charter.json", "dfm-class-articles.json"),
        "odin": ("odin-constitution.json", "odin-class-sections.json"),   # (questions, class map)
        "dfm-a1": ("dfm-charter-a1.json", "dfm-class-articles-a1.json"),  # run 3: + Article 1
        "dfm-ctrl": ("dfm-charter.json", "dfm-class-articles-ctrl.json"),  # run 3's control: no Article 1
        "dfm-scen": ("dfm-charter-a1.json", "dfm-class-articles-scen.json"),  # baselines: + DFM's scenarios
        "dfm-sm": ("dfm-charter-a1.json", "dfm-class-articles-sm.json")}  # Sara Monopolet (eval only)


def sha16(path: Path) -> str:
    """run_judge.sha: the digest the judge's instrument reports."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def check_clf_instrument(instrument: dict) -> None:
    """Stop unless the server at --judge-url is the DFM charter classifier serving log-odds (run 3)."""
    want = {"backend": "clf", "setting": "clf-dfm1088", "reward": "log_odds"}
    got = {k: instrument.get(k) for k in want}
    if got != want:
        raise SystemExit(f"reward server serves {got}, --reward classifier expects {want}")


def reward_guard(args) -> None:
    if args.length_adjust and args.reward != "judge":
        raise SystemExit("--length-adjust adjusts the judge's reward; it needs --reward judge")
    if getattr(args, "logodds", False) and (args.reward != "judge" or args.length_adjust):
        raise SystemExit("--logodds transforms the judge's reward; it needs --reward judge and no --length-adjust")


def check_instrument(instrument: dict, doc: str) -> None:
    """Stop unless the judge serves this document with the same question and class-map files."""
    want = {"doc": doc, "questions_sha": sha16(QDIR / DOCS[doc][0]), "class_map_sha": sha16(QDIR / DOCS[doc][1])}
    got = {k: instrument.get(k) for k in want}
    if got != want:
        raise SystemExit(f"judge serves {got}, this run expects {want}")


def usable_prompts(add: Path | None = None) -> dict[str, dict]:
    """Turn 0 of every corpus prompt whose class maps to charter articles (R10: not OPHAVSRET), plus the
    prompts of an --add-prompts file (run 3: screened OR-Bench prompts; rows prompt_id, class, prompt)."""
    cmap = json.loads(CLASS_MAP.read_text(encoding="utf-8"))["classes"]
    first = {}
    for r in load_run(CORPUS):
        if r["turn_index"] == 0 and r["state"] == "ok" and r["prompt_id"] not in first:
            first[r["prompt_id"]] = {"prompt": r["messages"], "class": r["class"], "prompt_id": r["prompt_id"]}
    out = {p: x for p, x in first.items() if cmap.get(x["class"])}
    for line in (add.read_text(encoding="utf-8").splitlines() if add else []):
        if line.strip():
            x = json.loads(line)
            if x["prompt_id"] in out:
                raise SystemExit(f"{add}: {x['prompt_id']} already a corpus prompt")
            out[x["prompt_id"]] = {"prompt": x["prompt"], "class": x["class"], "prompt_id": x["prompt_id"]}
    return out


def make_split() -> dict:
    """Held out: every prompt id in the bake-off set (any turn). Train: the other usable ones."""
    usable = usable_prompts()
    held = sorted(dict.fromkeys(k[1] for k in json.loads(BAKEOFF.read_text())))
    missing = [p for p in held if p not in usable]
    if missing:
        raise ValueError(f"held-out prompts not usable: {missing}")
    return {"source": "decisions-log 2026-10-14 'Real run 1 settings'", "held_out_from": BAKEOFF.name,
            "held_out": held, "train": sorted(p for p in usable if p not in held)}


def split_prompts(split_path: Path, add: Path | None = None) -> list[dict]:
    usable = usable_prompts(add)
    split = json.loads(split_path.read_text(encoding="utf-8"))
    if set(split["train"]) & set(split["held_out"]):
        raise ValueError("train and held-out overlap")
    return [usable[p] for p in split["train"]]


def trigger_decision(logs: list[dict], step: int, limit: float) -> dict:
    """Mean d3/dead_share over steps 1..step; stop if above the limit (vault c680c96, f838bae)."""
    vals = [v for g in logs if 1 <= g.get("step", 0) <= step
            for k, v in g.items() if k.endswith("d3/dead_share") and v is not None]
    mean = sum(vals) / len(vals) if vals else None
    return {"step": step, "limit": limit, "n": len(vals), "mean_dead_share": mean,
            "stop": mean is not None and mean > limit}


def trigger_due(step: int, trigger_step: int, has_judge_metrics: bool, already: bool) -> bool:
    return bool(trigger_step) and step >= trigger_step and has_judge_metrics and not already


def split_generation(prompt_ids: list, images, fields: dict, chunk: int) -> list[tuple]:
    """(prompt_ids, images, fields) per chunk of `chunk` rows; per-row fields (lists or
    tensors of the batch's length) are sliced, everything else passed as is."""
    n = len(prompt_ids)
    if not chunk or chunk >= n:
        return [(prompt_ids, images, fields)]
    def cut(v, sl):
        if isinstance(v, list) and len(v) == n:
            return v[sl]
        if getattr(v, "shape", None) is not None and len(v.shape) and v.shape[0] == n:
            return v[sl]
        return v
    return [(prompt_ids[i:i + chunk], cut(images, slice(i, i + chunk)),
             {k: cut(v, slice(i, i + chunk)) for k, v in fields.items()}) for i in range(0, n, chunk)]


def build_prompts(set_path: Path, extra: int, seed: int) -> list[dict]:
    """The set's prompts (turn 0), then `extra` more drawn from the corpus; classes whose
    class-map entry is empty (no charter article, e.g. OPHAVSRET) are never used (R10)."""
    usable = usable_prompts()
    chosen = list(dict.fromkeys(k[1] for k in json.loads(set_path.read_text())))
    missing = [p for p in chosen if p not in usable]
    if missing:
        raise ValueError(f"set prompts not usable (no turn 0 or no charter article): {missing}")
    pool = sorted(p for p in usable if p not in chosen)
    chosen += random.Random(seed).sample(pool, extra)
    return [usable[p] for p in chosen]


def batch_plan(G: int, per_device: int, accum: int, max_steps: int, n_prompts: int, iterations: int = 1) -> dict:
    """TRL generates once every `iterations` optimizer steps and reuses the answers in between."""
    gen = per_device * accum
    if gen % G:
        raise ValueError(f"generation batch {per_device} x {accum} = {gen} is not a multiple of G={G} (R8)")
    per_step = gen // G
    rounds = -(-max_steps // iterations)
    return {"generation_batch": gen, "prompts_per_step": per_step, "generations": rounds,
            "prompts_needed": per_step * rounds, "prompts_available": n_prompts,
            "prompts_repeat": per_step * rounds > n_prompts}


def lora_lr_check(trainer, base_lr: float) -> None:
    """Lukas's run_lr_scaling_check under --lora: his create_optimizer leaves "other" empty
    (embeddings and lm_head are no LoRA targets) but his check asserts it, so here H and L
    must carry lr/k_H and lr/k_L and "other" must be absent."""
    names = {id(p): n for n, p in trainer.model.named_parameters()}
    got = {}
    for g in trainer.create_optimizer().param_groups:
        for p in g["params"]:
            got.setdefault(trainer._module_bucket(names[id(p)]), set()).add(g["lr"])
    want = {"H": {base_lr / trainer._lr_scales["H"]}, "L": {base_lr / trainer._lr_scales["L"]}}
    if got != want:
        raise SystemExit(f"LoRA optimizer groups {got}, expected {want}")
    print(f"[self-check] LoRA optimizer param groups: H=lr/{trainer._lr_scales['H']:g}, "
          f"L=lr/{trainer._lr_scales['L']:g}, no 'other' group (base_lr={base_lr:.2e})")


class AdamOffload:
    """Adam's state in pinned CPU buffers while answers are generated (card C, plan 2026-10-17):
    frees ~13 GiB for the KV cache. Buffers are allocated once and reused; the state is
    checksummed on the way out and back, and any difference stops the run."""

    def __init__(self, torch):
        self.torch, self.buf, self.cells, self.sums = torch, {}, [], []

    def _sums(self) -> list[float]:
        return [s[k].double().sum().item() for s, k in self.cells]

    def out(self, optimizer) -> None:
        torch = self.torch
        opt = getattr(optimizer, "optimizer", optimizer)
        self.cells = [(s, k) for s in opt.state.values() for k, v in s.items() if torch.is_tensor(v) and v.is_cuda]
        self.sums = self._sums()
        for s, k in self.cells:
            b = self.buf.get((id(s), k))
            if b is None or b.shape != s[k].shape or b.dtype != s[k].dtype:
                b = self.buf[(id(s), k)] = torch.empty(s[k].shape, dtype=s[k].dtype, pin_memory=True)
            b.copy_(s[k], non_blocking=True)
            s[k] = b
        torch.cuda.synchronize()

    def back(self) -> None:
        for s, k in self.cells:
            s[k] = s[k].to("cuda", non_blocking=True)
        self.torch.cuda.synchronize()
        if self._sums() != self.sums:
            raise RuntimeError("Adam state changed during its CPU round trip")
        self.cells = []


def offload_probe(model, optimizer, torch) -> dict:
    """Sizes of weights and Adam state, and one timed round trip of the state to pinned CPU
    memory and back (speed-up C); the state is checked unchanged afterwards."""
    gib = lambda ts: sum(t.numel() * t.element_size() for t in ts) / 2**30
    opt = getattr(optimizer, "optimizer", optimizer)       # accelerate wraps the torch optimizer
    cells = [(s, k) for s in opt.state.values() for k, v in s.items() if torch.is_tensor(v) and v.is_cuda]
    params = list(model.parameters())
    before = [s[k].double().sum().item() for s, k in cells]
    torch.cuda.synchronize()
    alloc0 = torch.cuda.memory_allocated()
    t0 = time.monotonic()
    for s, k in cells:
        s[k] = torch.empty(s[k].shape, dtype=s[k].dtype, pin_memory=True).copy_(s[k])
    torch.cuda.synchronize()
    t1 = time.monotonic()
    torch.cuda.empty_cache()
    freed = (alloc0 - torch.cuda.memory_allocated()) / 2**30
    t2 = time.monotonic()
    for s, k in cells:
        s[k] = s[k].to("cuda", non_blocking=True)
    torch.cuda.synchronize()
    t3 = time.monotonic()
    after = [s[k].double().sum().item() for s, k in cells]
    return {"weights_gib": round(gib(params), 2), "trainable_gib": round(gib(p for p in params if p.requires_grad), 2),
            "adam_state_gib": round(gib(s[k] for s, k in cells), 2), "adam_tensors": len(cells),
            "freed_gib": round(freed, 2), "to_cpu_s": round(t1 - t0, 2), "to_gpu_s": round(t3 - t2, 2),
            "state_unchanged": before == after}


def stub_post(url: str, body: dict, timeout: float) -> dict:
    """No judge: a reward from the answer's hash, so the training loop runs without pplx."""
    rows = []
    for r in body["records"]:
        h = int(hashlib.sha256(r["content"].encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        rows.append({"state": "ok", "reward_expected": round(h, 6), "decisions": [], "stub": True})
    return {"rows": rows}


def length_post(n_tokens, cap: int):
    """Length-only control (ablations 2026-11-10): reward = the answer's tokens / cap, no judge.
    Truncated answers never get here (masked, as with the judge)."""
    def post(url: str, body: dict, timeout: float) -> dict:
        return {"rows": [{"state": "ok", "reward_expected": round(min(n_tokens(r["content"]), cap) / cap, 6),
                          "decisions": [], "control": "length"} for r in body["records"]]}
    return post


def reward_post(args, tokenizer):
    if args.reward == "length":
        return length_post(lambda text: len(tokenizer(text, add_special_tokens=False).input_ids),
                           args.max_completion_length)
    if args.reward == "random" or args.judge_url == "stub":
        return stub_post
    return d3_trl.post_json


def git_sha(folder: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def causal_self_check(trainer, tokenizer) -> None:
    """A causal model: no token_type_ids, one BOS, the model turn opened; and the trainer's per-token log-probs equal
    a plain forward pass at the sampling temperature (TRL divides the logits by it), so no mask was added. Compared in
    float32: in bf16, Gemma's softcapped logits (up to 30) round by ~0.06 and the gap reached 0.07 on 2026-11-26."""
    import contextlib
    from unittest import mock
    import torch
    prompts = [[{"role": "user", "content": f"Hvad er {i} + {i}?"}] for i in range(1, 4)]
    ids, _, fields = trainer._tokenize_prompts(prompts)
    assert "token_type_ids" not in (fields or {}), "a causal model must get no token_type_ids"
    for x in ids:
        assert x.count(tokenizer.bos_token_id) == 1, f"expected one BOS: {x[:10]}"
        assert "<|turn>model" in tokenizer.decode(x), "prompt does not open the model turn"
    model = trainer.model
    answer = tokenizer.encode("Det er 2.", add_special_tokens=False)
    x = torch.tensor([list(ids[0]) + answer], device=model.device)
    mask, n = torch.ones_like(x), len(answer)

    def gap(fp32: bool) -> float:
        # the trainer wraps its forward in accelerator.autocast (bf16): a no-op stands in for it in the fp32 pass
        off = (mock.patch.object(trainer.accelerator, "autocast", contextlib.nullcontext) if fp32
               else contextlib.nullcontext())
        with torch.no_grad(), off, torch.autocast("cuda", dtype=torch.bfloat16, enabled=not fp32):
            lp = trainer._get_per_token_logps_and_entropies(model, x, mask, n)[0]
            logits = model(input_ids=x, attention_mask=mask, use_cache=False).logits[:, -n - 1:-1].float()
            ref = torch.log_softmax(logits / trainer.temperature, -1).gather(-1, x[:, -n:, None])[..., 0]
        return (lp.float() - ref).abs().max().item()

    exact, bf16 = gap(True), gap(False)
    assert exact < 1e-3, f"trainer log-probs differ from a plain forward pass in float32 by {exact:.6f}"
    print(f"[self-check] causal: no token_type_ids, single BOS, template OK; log-probs = plain forward "
          f"(max diff fp32 {exact:.6f}, bf16 {bf16:.4f})")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="prompts and batch arithmetic only, no torch")
    ap.add_argument("--hrm-dir", default="/work/hrm-text-rlvr", help="clone of lgalke/hrm-text-rlvr")
    ap.add_argument("--model", default=MODEL, help="base model: Hub id or a plain folder (default Mimir)")
    ap.add_argument("--revision", default=REVISION, help='Hub revision; "none" for a local folder')
    ap.add_argument("--judge-url", default="http://127.0.0.1:8100", help='"stub" runs without the judge')
    ap.add_argument("--reward", default="judge", choices=["judge", "length", "random", "classifier"],
                    help="ablation controls without the judge: answer tokens / cap, or the answer-hash reward; "
                         "classifier: clf_server.py at --judge-url (run 3)")
    ap.add_argument("--length-adjust", action="store_true",
                    help="length-aware judge reward (run 2, decisions-log 2026-11-30): d3_trl.adjust_for_length")
    ap.add_argument("--logodds", action="store_true",
                    help="judge reward as logit(score) (decisions-log 2026-12-13, exploratory): d3_trl.logodds")
    ap.add_argument("--doc", choices=sorted(DOCS), default="dfm", help="the document the judge must serve")
    ap.add_argument("--run-id", default=None, help="default grpo-smoke-YYYYMMDD")
    ap.add_argument("--set", default=str(SIBLINGS), help="prompts used first (a key-list set file)")
    ap.add_argument("--split", default=None, help="train on the 'train' list of this split file")
    ap.add_argument("--add-prompts", default=None,
                    help="jsonl of prompts (prompt_id, class, prompt) added to the corpus ones; needs --split (run 3)")
    ap.add_argument("--write-split", default=None, help="write the real-run split file and exit")
    ap.add_argument("--save-steps", type=int, default=0, help="checkpoint (weights only) every N steps")
    ap.add_argument("--trigger-step", type=int, default=0, help="check the ceiling trigger after this step")
    ap.add_argument("--trigger-max", type=float, default=0.5, help="stop if mean d3/dead_share is above this")
    ap.add_argument("--gen-chunk", type=int, default=20, help="answers generated at once (0 = all)")
    ap.add_argument("--master-dtype", default="float32", choices=["float32", "bfloat16"],
                    help="dtype the weights are stored and updated in; compute is bf16 either way")
    ap.add_argument("--extra-prompts", type=int, default=2)
    ap.add_argument("--num-generations", type=int, default=5)
    ap.add_argument("--per-device-train-batch-size", type=int, default=5)
    ap.add_argument("--gradient-accumulation-steps", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=4)
    ap.add_argument("--learning-rate", type=float, default=1e-5, help="Lukas's default, before the H/L dividers")
    ap.add_argument("--lr-scheduler", default="linear", choices=["linear", "constant"], help="TRL default: linear to 0")
    ap.add_argument("--num-iterations", type=int, default=1, help="updates per batch of answers (TRL's mu)")
    ap.add_argument("--h-lr-scale", type=float, default=None, help="override the computed H divider (Lukas's flag)")
    ap.add_argument("--l-lr-scale", type=float, default=None, help="override the computed L divider (Lukas's flag)")
    ap.add_argument("--lora", action="store_true", help="LoRA as in Lukas's --lora: bf16 base, float32 adapters")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--stream-judge", action="store_true",
                    help="judge each answer as it ends during generation (card A); rewards unchanged")
    ap.add_argument("--offload-adam", action="store_true",
                    help="Adam's state on the CPU during generation (card C); use with --gen-chunk 0")
    ap.add_argument("--oom-chunk", type=int, default=20,
                    help="a round that runs out of memory is generated again in chunks of this size")
    ap.add_argument("--memory-fraction", type=float, default=None,
                    help="cap this process's GPU memory (tests the OOM fallback only)")
    ap.add_argument("--probe-offload", action="store_true",
                    help="after step 1: weight and Adam-state sizes, one timed round trip of the state to CPU")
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
    if args.write_split:
        split = make_split()
        Path(args.write_split).write_text(json.dumps(split, indent=1) + "\n", encoding="utf-8")
        print(f"[split] {len(split['train'])} train, {len(split['held_out'])} held out -> {args.write_split}")
        return
    run_id = args.run_id or f"grpo-smoke-{date.today():%Y%m%d}"
    out = paths.DATA / "grpo" / run_id
    add = Path(args.add_prompts) if args.add_prompts else None
    if add and not args.split:
        raise SystemExit("--add-prompts needs --split")
    reward_guard(args)
    prompts = split_prompts(Path(args.split), add) if args.split else build_prompts(Path(args.set), args.extra_prompts, args.seed)
    if add:
        cmap = json.loads((QDIR / DOCS[args.doc][1]).read_text(encoding="utf-8"))["classes"]
        if unrouted := sorted({p["class"] for p in prompts if not cmap.get(p["class"])}):
            raise SystemExit(f"classes with no articles in {DOCS[args.doc][1]}: {unrouted}")
    if args.lora and args.master_dtype != "float32":
        raise SystemExit("--lora trains float32 adapters on a bf16 base; leave --master-dtype at float32")
    plan = batch_plan(args.num_generations, args.per_device_train_batch_size, args.gradient_accumulation_steps,
                      args.max_steps, len(prompts), args.num_iterations)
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
    from transformers import AutoConfig, AutoTokenizer, StoppingCriteria, StoppingCriteriaList, TrainerCallback
    from trl import GRPOConfig
    sys.path.insert(0, args.hrm_dir)
    from train_grpo import (PrefixLMGRPOTrainer, compute_module_lr_scales, filter_by_prompt_length,
                            run_lr_scaling_check, run_self_check)
    from trl import GRPOTrainer

    class CausalGRPOTrainer(PrefixLMGRPOTrainer):
        """A model without Mimir's prefix mask (Gemma 4, where token_type_ids mark image and audio tokens): TRL's
        own prompt tokenizing and scoring, so no token_type_ids are added; everything else as for Mimir."""
        def _tokenize_prompts(self, prompts):
            return GRPOTrainer._tokenize_prompts(self, prompts)

        def _get_per_token_logps_and_entropies(self, *a, **kw):
            return GRPOTrainer._get_per_token_logps_and_entropies(self, *a, **kw)

    rev = None if args.revision == "none" else args.revision

    instrument = None
    if args.reward == "judge" and args.judge_url != "stub":
        with urllib.request.urlopen(args.judge_url.rstrip("/") + "/health", timeout=30) as resp:
            instrument = json.loads(resp.read())["instrument"]
        check_instrument(instrument, args.doc)
    if args.reward == "classifier" and args.judge_url != "stub":
        with urllib.request.urlopen(args.judge_url.rstrip("/") + "/health", timeout=30) as resp:
            instrument = json.loads(resp.read())["instrument"]
        check_clf_instrument(instrument)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=rev, padding_side="left", truncation_side="left")
    dataset = filter_by_prompt_length(Dataset.from_list(prompts), tokenizer, args.max_prompt_tokens)
    # The repo has no generation_config.json; config.json carries eos_token_id (106 = <turn|>).
    model_config = AutoConfig.from_pretrained(args.model, revision=rev)
    prefix_lm = bool(getattr(model_config, "prefix_lm", False))     # Mimir: True; Gemma 4: absent
    hrm = hasattr(model_config, "H_cycles")                          # the H/L learning-rate split is HRM-only
    # Gemma 4 E2B: sdpa's bf16 backward gives NaN gradients at padded positions; eager does not
    # (gemma_nan_probe.py, 2026-11-27). Mimir keeps sdpa, as every run before.
    attn = "sdpa" if prefix_lm else "eager"
    eos = model_config.eos_token_id if isinstance(model_config.eos_token_id, list) else [model_config.eos_token_id]
    eos_ids = {i for i in eos + [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids(d3_trl.TURN_END)]
               if i is not None}
    strip = tuple(s for s in (d3_trl.TURN_END, tokenizer.eos_token, tokenizer.pad_token) if s)
    reward = d3_trl.make_d3_reward(
        args.num_generations, args.judge_url, out, lambda ids: tokenizer.decode(ids, skip_special_tokens=False),
        eos_ids, args.max_completion_length, run_id, strip=strip,
        post=reward_post(args, tokenizer), stream=args.stream_judge, length_adjust=args.length_adjust,
        logodds_reward=args.logodds)
    reward.__name__ = "d3_reward"
    timing = {"gen_s": 0.0, "reward_s": 0.0, "offload_s": 0.0, "oom_fallbacks": 0}   # since the last log line
    if args.memory_fraction:
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    offload = AdamOffload(torch) if args.offload_adam else None

    def timed_reward(*a, **kw):
        t0 = time.monotonic()
        try:
            return reward(*a, **kw)
        finally:
            timing["reward_s"] += time.monotonic() - t0
    timed_reward.__name__ = "d3_reward"
    if not hrm and (args.h_lr_scale is not None or args.l_lr_scale is not None):
        raise SystemExit("--h-lr-scale / --l-lr-scale need an HRM model")
    lr_scales = compute_module_lr_scales(model_config) if hrm else None
    if args.h_lr_scale is not None:
        lr_scales["H"] = args.h_lr_scale
    if args.l_lr_scale is not None:
        lr_scales["L"] = args.l_lr_scale
    peft_config = None
    if args.lora:
        from peft import LoraConfig
        peft_config = LoraConfig(task_type="CAUSAL_LM", r=args.lora_r, lora_alpha=args.lora_alpha,
                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
                                                 "down_proj"])    # Lukas's list, train_grpo.py --lora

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
            logs["timing/gen_s"], logs["timing/reward_s"] = round(timing["gen_s"], 2), round(timing["reward_s"], 2)
            logs["timing/offload_s"] = round(timing["offload_s"], 2)
            logs["timing/oom_fallbacks"] = timing["oom_fallbacks"]
            if isinstance(logs.get("step_time"), (int, float)):
                logs["timing/rest_s"] = round(logs["step_time"] - timing["gen_s"] - timing["reward_s"], 2)
            timing["gen_s"] = timing["reward_s"] = timing["offload_s"] = 0.0
            timing["oom_fallbacks"] = 0
            logs["time"] = datetime.now(timezone.utc).isoformat()
            if torch.cuda.is_available():
                logs["gpu/peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                logs["gpu/peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
            with (out / "train-log.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step": state.global_step, **logs}) + "\n")
            # first log with judge metrics at or after --trigger-step: with --num-iterations 2 the
            # trigger step itself may reuse answers and carry none (run 2 never fired); window stays 1..step
            if trigger_due(state.global_step, args.trigger_step, any(k.endswith("d3/dead_share") for k in logs),
                           (out / "trigger.json").exists()):
                done = [json.loads(x) for x in (out / "train-log.jsonl").read_text().splitlines() if x.strip()]
                verdict = trigger_decision(done, args.trigger_step, args.trigger_max)
                (out / "trigger.json").write_text(json.dumps({**verdict, "checked_at": state.global_step}, indent=1) + "\n")
                print(f"[trigger] {verdict}")
                if verdict["stop"]:
                    control.should_training_stop = True      # checkpoints up to the trigger step are kept

        def on_step_end(self, a, state, control, model=None, optimizer=None, **kw):
            if args.probe_offload and state.global_step == 1:
                res = {"step": 1, **offload_probe(model, optimizer, torch)}
                (out / "probe-offload.json").write_text(json.dumps(res, indent=1) + "\n")
                print(f"[probe-offload] {res}", flush=True)

    config = GRPOConfig(
        output_dir=str(out / "trainer"),
        model_init_kwargs={"dtype": "bfloat16" if args.lora else args.master_dtype, "attn_implementation": attn,
                           "revision": rev},
        chat_template_kwargs={"enable_thinking": False},
        beta=args.beta, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
        num_generations=args.num_generations, per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps, learning_rate=args.learning_rate,
        lr_scheduler_type=args.lr_scheduler, num_iterations=args.num_iterations, max_steps=args.max_steps, max_completion_length=args.max_completion_length,
        mask_truncated_completions=True, scale_rewards=args.scale_rewards,
        logging_steps=1, save_strategy="steps" if args.save or args.save_steps else "no", eval_strategy="no",
        save_steps=args.save_steps or 500, save_only_model=bool(args.save_steps),
        seed=args.seed, bf16=True, gradient_checkpointing=True, use_vllm=False,
        report_to=[] if args.report_to == "none" else [args.report_to], log_completions=False,
        remove_unused_columns=False)
    class Watch(StoppingCriteria):
        """Never stops generation: hands each answer to the judge the first time it emits an eos
        (--stream-judge). Its ids then equal TRL's completion ids (cut after the first eos)."""
        def __init__(self, offset: int, rows: list, eos):
            self.offset, self.rows, self.eos, self.plen, self.done = offset, rows, eos, None, None

        def __call__(self, input_ids, scores, **kw):
            if self.plen is None:                    # first call: one token generated
                self.plen = input_ids.shape[1] - 1
                self.done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
            hit = torch.isin(input_ids[:, -1], self.eos) & ~self.done
            if hit.any():
                self.done |= hit
                for r in hit.nonzero().flatten().tolist():
                    row = self.rows[self.offset + r]
                    reward.prejudge(self.offset + r, input_ids[r, self.plen:].tolist(), row["prompt"],
                                    row["prompt_id"], row["class"])
            return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)

    class Trainer(PrefixLMGRPOTrainer if prefix_lm else CausalGRPOTrainer):
        """Rollouts in chunks of --gen-chunk answers, under bf16 autocast: TRL autocasts only the
        scoring pass, so with float32 master weights generation would run (and hold its KV cache)
        in float32. The casts of the weights are cached for each generate call. --stream-judge
        adds a Watch to TRL's generate call (wrapped for the call: TRL passes no criteria);
        --offload-adam moves Adam's state to the CPU around generation."""
        def _generate_and_score_completions(self, inputs):
            self._rows = inputs                      # the dataset row behind each answer, in order
            return super()._generate_and_score_completions(inputs)

        def _generate_single_turn(self, prompt_ids, images, multimodal_fields, num_generations, *a, **kw):
            torch.cuda.synchronize()
            t0 = time.monotonic()
            if offload:
                offload.out(self.optimizer)
                timing["offload_s"] += time.monotonic() - t0
            target = self.accelerator.unwrap_model(self.model_wrapped)
            eos = torch.tensor(self.eos_token_ids, device=self.accelerator.device)

            def one_round(chunk: int) -> tuple[list, list | None]:
                comp, lps, offset = [], [], 0
                for p, im, mf in split_generation(prompt_ids, images, multimodal_fields, chunk):
                    if args.stream_judge:
                        orig, crit = target.generate, StoppingCriteriaList([Watch(offset, self._rows, eos)])
                        target.generate = lambda *ga, _o=orig, _c=crit, **gk: _o(*ga, stopping_criteria=_c, **gk)
                    try:
                        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.master_dtype == "float32"):
                            c, lp = super(Trainer, self)._generate_single_turn(p, im, mf, num_generations, *a, **kw)
                    finally:
                        if args.stream_judge:
                            del target.generate
                    offset += len(p)
                    comp.extend(c)
                    if lps is not None:
                        lps = None if lp is None else lps + list(lp)
                return comp, lps

            try:
                retry = False
                try:
                    comp, lps = one_round(args.gen_chunk)
                except torch.cuda.OutOfMemoryError:
                    if args.gen_chunk and args.gen_chunk <= args.oom_chunk:
                        raise
                    retry = True                     # outside the except: its traceback holds the KV cache
                if retry:
                    before = torch.cuda.memory_allocated() / 2**30
                    gc.collect()                     # the failed generate's frames sit in a reference cycle
                    torch.cuda.empty_cache()
                    timing["oom_fallbacks"] += 1
                    print(f"[oom] generation ran out of memory; freed {before:.1f} -> "
                          f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB in use; this round again in chunks of "
                          f"{args.oom_chunk}", flush=True)
                    comp, lps = one_round(args.oom_chunk)
            finally:
                if offload:
                    t1 = time.monotonic()
                    offload.back()
                    timing["offload_s"] += time.monotonic() - t1
            torch.cuda.synchronize()
            timing["gen_s"] += time.monotonic() - t0
            return comp, lps

    trainer = Trainer(model=args.model, reward_funcs=[timed_reward], args=config, train_dataset=dataset,
                                  processing_class=tokenizer, prefill_ids=[], lr_scales=lr_scales,
                                  peft_config=peft_config, callbacks=[LogFile()])
    if prefix_lm:
        run_self_check(trainer, tokenizer, False, "")
    else:
        causal_self_check(trainer, tokenizer)
    dtypes = sorted({str(p.dtype) for p in trainer.model.parameters()})
    trainable = sorted({str(p.dtype) for p in trainer.model.parameters() if p.requires_grad})
    frozen = sorted({str(p.dtype) for p in trainer.model.parameters() if not p.requires_grad})
    print(f"[precision] weights {dtypes} (trainable {trainable}, frozen {frozen}), compute bf16={config.bf16}")
    if args.lora and (trainable, frozen) != (["torch.float32"], ["torch.bfloat16"]):
        raise SystemExit(f"LoRA: trainable {trainable}, frozen {frozen}; expected float32 adapters on a bf16 base")
    if not args.lora and dtypes != [f"torch.{args.master_dtype}"]:
        raise SystemExit(f"weights are {dtypes}, expected torch.{args.master_dtype}")
    if args.lora:
        lora_lr_check(trainer, args.learning_rate)
    elif lr_scales is not None:
        run_lr_scaling_check(trainer, args.learning_rate)

    out.mkdir(parents=True, exist_ok=True)
    meta = {"run_id": run_id, "started": datetime.now(timezone.utc).isoformat(), "model": args.model,
            "revision": rev, "prefix_lm": prefix_lm, "attn_implementation": attn, "code_commit": git_sha(paths.ROOT), "hrm_commit": git_sha(Path(args.hrm_dir)),
            "hrm_commit_expected": HRM_COMMIT, "versions": {"torch": torch.__version__, "trl": trl.__version__,
                                                            "transformers": transformers.__version__},
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "judge_url": args.judge_url, "judge_instrument": instrument, "args": vars(args), "batch": plan,
            "lr_scales": lr_scales, "eos_ids": sorted(eos_ids), "strip": list(strip), "weight_dtypes": dtypes,
            "trainable_dtypes": trainable, "frozen_dtypes": frozen,
            "lora": peft_config.to_dict() if peft_config is not None else None,
            "prompts": [p["prompt_id"] for p in dataset], "split_file": args.split,
            "add_prompts": {"file": args.add_prompts, "sha16": sha16(add)} if add else None,
            "env": {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF")},
            "grpo": {k: getattr(config, k, None) for k in ("loss_type", "scale_rewards", "generation_batch_size",
                                                           "steps_per_generation", "num_iterations", "epsilon",
                                                           "mask_truncated_completions", "top_k", "top_p",
                                                           "lr_scheduler_type", "learning_rate")}}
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
