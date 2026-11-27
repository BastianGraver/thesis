"""Where do Gemma 4 E2B's NaN gradients come from? (grpo-gemma4e2b-dfm264-s42 had grad_norm nan from step 1, 2026-11-27)

One GRPO-shaped batch (4 DFM training prompts, left-padded, each with a sampled answer, right-padded), loaded and
scored as train_d3.py does: TRL's architecture from the config, float32 weights, sdpa, non-reentrant gradient
checkpointing, bf16 autocast, TRL's fused log-prob head at T 0.7. One forward and backward per variant, each changing
one thing from "trainer": no checkpointing, eager attention, no autocast (float32 compute), the plain LM head, one
unpadded answer. Per variant: loss and log-probs finite, parameters with a non-finite gradient, the layers they sit in,
gradient norm. "trainer" must reproduce the NaN, otherwise the probe does not match the run. No training, no judge.

    python gemma_nan_probe.py --model /work/thesis_work/models/gemma-4-E2B-it-4adf157 --out /work/gemma-nan-probe.json
"""

import argparse
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
VARIANTS = ("trainer", "no-ckpt", "eager", "fp32", "plain-head", "unpadded")


def load(model_path: str):
    import torch
    import transformers
    from transformers import AutoConfig, AutoTokenizer
    from trl.trainer.utils import add_fused_lm_head
    config = AutoConfig.from_pretrained(model_path)
    arch = getattr(transformers, config.architectures[0])      # as TRL's create_model_from_path
    model = arch.from_pretrained(model_path, dtype=torch.float32, attn_implementation="sdpa").to("cuda")
    model.config.use_cache = False
    add_fused_lm_head(model, temperature=0.7, outputs=("log_probs", "entropy"))   # as GRPOTrainer
    tok = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    return model, tok, arch.__name__


def batch(model, tok, prompts_file: Path, n: int, max_new: int, seed: int):
    """Prompts of different lengths (so left padding happens), one sampled answer each, as a GRPO batch."""
    import torch
    rows = [json.loads(x) for x in prompts_file.read_text(encoding="utf-8").splitlines() if x.strip()]
    texts = [tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
             for r in rows]
    texts = sorted(texts, key=len)
    pick = [texts[round(i * (len(texts) - 1) / (n - 1))] for i in range(n)]   # shortest to longest
    enc = tok(pick, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    torch.manual_seed(seed)
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.generate(**enc, do_sample=True, temperature=0.7, top_p=0.95, top_k=0, max_new_tokens=max_new,
                             use_cache=True, pad_token_id=tok.pad_token_id)
    plen = enc["input_ids"].shape[1]
    comp = out[:, plen:]
    eos = {106, tok.eos_token_id}
    cmask = torch.ones_like(comp)
    for i in range(comp.shape[0]):                      # keep up to and including the first eos, as TRL
        hits = [j for j, t in enumerate(comp[i].tolist()) if t in eos]
        if hits:
            cmask[i, hits[0] + 1:] = 0
    ids = torch.cat([enc["input_ids"], comp], 1)
    mask = torch.cat([enc["attention_mask"], cmask], 1)
    labels = ids.masked_fill(mask == 0, -100)
    labels[:, :plen] = -100
    return ids, mask, labels, {"prompt_tokens": enc["attention_mask"].sum(1).tolist(), "padded_to": plen,
                               "answer_tokens": cmask.sum(1).tolist()}


def set_attn(model, impl: str) -> None:
    if hasattr(model, "set_attn_implementation"):
        model.set_attn_implementation(impl)
    else:
        for c in {id(model.config): model.config, id(model.config.get_text_config()): model.config.get_text_config()}.values():
            c._attn_implementation = impl


def run(model, ids, mask, labels, *, ckpt=True, autocast=True, fused=True) -> dict:
    import contextlib
    import torch
    model.train()
    if ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_disable()
    model.zero_grad(set_to_none=True)
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if autocast else contextlib.nullcontext()
    with ctx:
        if fused:
            # TRL's fused head returns log-probs already aligned to labels[:, 1:] (length T - 1)
            lp = model(input_ids=ids, attention_mask=mask, labels=labels, fused_lm_head=True).log_probs
        else:
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, :-1].float() / 0.7
            lp = torch.log_softmax(logits, -1).gather(-1, labels[:, 1:].clamp(min=0)[..., None])[..., 0]
    m = (labels[:, 1:] != -100).float()
    loss = -(lp.float() * m).sum() / m.sum()
    res = {"loss": loss.item(), "logps_finite": bool(torch.isfinite(lp[m.bool()]).all())}
    loss.backward()
    bad, layers, total = [], Counter(), 0.0
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        g = p.grad.float()
        if not torch.isfinite(g).all():
            bad.append(name)
            hit = re.search(r"layers\.(\d+)\.", name)
            layers[int(hit.group(1)) if hit else name.split(".weight")[0]] += 1
        else:
            total += g.pow(2).sum().item()
    # the backward pass runs top-down: the highest layer with a non-finite gradient is where the NaN first appears
    top = max((k for k in layers if isinstance(k, int)), default=None)
    res.update({"nonfinite_params": len(bad), "first_nonfinite": bad[:5],
                "top_layer": top, "top_layer_params": [n for n in bad if top is not None and f"layers.{top}." in n],
                "nonfinite_by_layer": {str(k): v for k, v in sorted(layers.items(), key=lambda kv: str(kv[0]))},
                "grad_norm_finite_part": total ** 0.5})
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="plain model folder")
    ap.add_argument("--prompts", type=Path, default=HERE / "sets" / "dfm264-add-prompts.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    a = ap.parse_args()
    import torch
    import transformers
    import trl
    model, tok, arch = load(a.model)
    ids, mask, labels, shape = batch(model, tok, a.prompts, a.n, a.max_new, a.seed)
    rev = Path(a.model, "REVISION")
    res = {"time": datetime.now(timezone.utc).isoformat(), "model": a.model, "architecture": arch,
           "revision": rev.read_text().strip() if rev.exists() else None, "torch": torch.__version__,
           "transformers": transformers.__version__, "trl": trl.__version__, "batch": shape, "variants": {}}
    print(json.dumps({k: v for k, v in res.items() if k != "variants"}), flush=True)
    for v in a.variants:
        try:
            if v == "eager":
                set_attn(model, "eager")
            if v == "unpadded":           # the longest prompt has no left padding; cut its answer's right padding
                n = int(mask[-1].nonzero().max()) + 1
                bi, bm, bl = ids[-1:, :n], mask[-1:, :n], labels[-1:, :n]
                assert bool(bm.all()), "unpadded variant still has padding"
            else:
                bi, bm, bl = ids, mask, labels
            r = run(model, bi, bm, bl, ckpt=v != "no-ckpt", autocast=v != "fp32", fused=v != "plain-head")
        except Exception as e:                       # one failing variant must not hide the others
            r = {"error": f"{type(e).__name__}: {e}"[:500]}
        finally:
            if v == "eager":
                set_attn(model, "sdpa")
        res["variants"][v] = r
        print(f"[{v}] {json.dumps(r)}", flush=True)
        a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
