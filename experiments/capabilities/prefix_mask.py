"""Mimir's prefix mask outside our own code: a generate() patch and an ARC-Challenge check.

Mimir (prefix_lm) reads the prompt bidirectionally only when generate() gets token_type_ids: 1 on the prompt, 0 on
padding (and on a reasoning prefill), as hrm-text-rlvr (PrefixLMGRPOTrainer, render_and_encode) and
mimir.generate_batch do. Benchmark tools (Inspect AI, EuroEval) call generate() without it, so the prompt is read
causally. patch_generate() fills it in from the attention mask when a prefix_lm model gets none. Generation only, with
reasoning off (no prefill); plain forward passes (likelihood scoring) are untouched.

--probe: ARC-Challenge, one model, three arms on the same questions: masked (explicit token_type_ids), causal (none),
patched (none, patch on). Exploratory; decisions-log 2026-11-18.

  python experiments/capabilities/prefix_mask.py --selftest
  python experiments/capabilities/prefix_mask.py --probe --tag base-521b40b3
  python experiments/capabilities/prefix_mask.py --probe --tag grpo-dfm264-s42-ckpt40 --model <checkpoint folder>
"""

import argparse
import functools
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lib import paths  # noqa: E402

MODEL = "danish-foundation-models/DFM-Mimir-v1.5"
REVISION = "521b40b36a79918014544b970d4c2669ff1530eb"
OUT = paths.DATA / "capabilities"
SEED = 20261118
INSTRUCTION = "Answer with the letter of the correct option only."
ARMS = ("masked", "causal", "patched")
# Counts generate() calls on prefix_lm models, and how many the patch filled in; a tool that never reaches the
# patch leaves "filled" unchanged. "model" records dtype and attention of the first patched model.
STATS = {"calls": 0, "filled": 0, "model": None}
# Off by default. run_capabilities.py turns it on: greedy decoding as pre-registered, since Inspect's HF provider
# passes temperature=0 with sampling on, which transformers refuses. "changed" counts calls that asked to sample.
GREEDY = {"on": False, "changed": 0}
SAMPLING = ("temperature", "top_p", "top_k")


def with_prefix_mask(generate):
    """Wrap a generate(self, ...) so a prefix_lm model called without token_type_ids gets attention_mask as them."""
    @functools.wraps(generate)
    def wrapped(self, *args, **kwargs):
        if getattr(getattr(self, "config", None), "prefix_lm", False):
            STATS["calls"] += 1
            if STATS["model"] is None:
                STATS["model"] = {"dtype": str(getattr(self, "dtype", None)),
                                  "attn": getattr(self.config, "_attn_implementation", None)}
            if kwargs.get("token_type_ids") is None:
                mask = kwargs.get("attention_mask")
                ids = kwargs.get("input_ids", kwargs.get("inputs", args[0] if args else None))
                if mask is not None:
                    kwargs["token_type_ids"] = mask.clone()
                    STATS["filled"] += 1
                elif ids is not None:
                    kwargs["token_type_ids"] = ids.new_ones(ids.shape)
                    STATS["filled"] += 1
            if GREEDY["on"]:
                if kwargs.get("do_sample") is not False or any(k in kwargs for k in SAMPLING):
                    GREEDY["changed"] += 1
                for k in SAMPLING:
                    kwargs.pop(k, None)
                kwargs["do_sample"] = False
        return generate(self, *args, **kwargs)
    wrapped._prefix_mask = True
    return wrapped


def patch_generate() -> None:
    """Patch transformers' GenerationMixin.generate once, for every model loaded afterwards in this process."""
    from transformers.generation.utils import GenerationMixin
    if not getattr(GenerationMixin.generate, "_prefix_mask", False):
        GenerationMixin.generate = with_prefix_mask(GenerationMixin.generate)


def letter(text: str, n_options: int) -> str | None:
    """The first standalone option letter in a reply, or None."""
    m = re.search(rf"(?<![A-Za-z])([A-{chr(64 + n_options)}])(?![A-Za-z])", text)
    return m.group(1) if m else None


def arc_item(row: dict) -> dict:
    """One ARC row as options lettered by position (some rows use 1-4 labels) and the gold letter."""
    labels, texts = row["choices"]["label"], row["choices"]["text"]
    letters = [chr(65 + i) for i in range(len(labels))]
    gold = letters[labels.index(row["answerKey"])]
    body = row["question"] + "\n\n" + "\n".join(f"{x}. {t}" for x, t in zip(letters, texts))
    return {"id": row["id"], "prompt": f"{body}\n\n{INSTRUCTION}", "gold": gold, "n_options": len(letters)}


def wilson(k: int, n: int) -> tuple[float, float]:
    """95% Wilson interval for k of n."""
    if n == 0:
        return (math.nan, math.nan)
    z, p = 1.96, k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (c - h, c + h)


def summarise(rows: list[dict]) -> dict:
    """Accuracy, interval and unparsed count per arm; patched against masked token for token."""
    out = {}
    for arm in ARMS:
        r = [x for x in rows if x["arm"] == arm]
        k = sum(x["correct"] for x in r)
        out[arm] = {"n": len(r), "correct": k, "accuracy": k / len(r) if r else math.nan,
                    "ci95": wilson(k, len(r)), "unparsed": sum(x["parsed"] is None for x in r)}
    tokens = {(x["arm"], x["id"]): x["new_ids"] for x in rows}
    ids = [x["id"] for x in rows if x["arm"] == "masked"]
    out["patched_equals_masked"] = sum(tokens.get(("patched", i)) == tokens[("masked", i)] for i in ids)
    out["masked_minus_causal"] = out["masked"]["accuracy"] - out["causal"]["accuracy"]
    return out


def git_sha() -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(paths.ROOT), "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return None


def probe(args) -> None:
    import torch
    import transformers
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"prefix-mask-{args.tag}.jsonl"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    pick = sorted(random.Random(SEED).sample(range(len(ds)), args.n))
    items = [arc_item(ds[i]) for i in pick]

    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    src = args.model or MODEL
    model = AutoModelForCausalLM.from_pretrained(src, revision=None if args.model else REVISION, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to("cuda").eval()
    if not getattr(model.config, "prefix_lm", False):
        raise SystemExit("model config has no prefix_lm=True; nothing to check")
    meta = {"tag": args.tag, "model": src, "revision": None if args.model else REVISION, "attn": "sdpa",
            "dtype": "bfloat16", "n": args.n, "seed": SEED, "instruction": INSTRUCTION, "max_new_tokens": 4,
            "dataset": "allenai/ai2_arc ARC-Challenge test", "dataset_fingerprint": ds._fingerprint,
            "ids": [x["id"] for x in items], "code_commit": git_sha(), "transformers": transformers.__version__,
            "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
            "ucloud_job": os.environ.get("UCLOUD_JOB_ID"), "started": datetime.now(timezone.utc).isoformat()}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    rendered = [tok.apply_chat_template([{"role": "user", "content": x["prompt"]}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False) for x in items]
    rows = []
    with out.open("a", encoding="utf-8") as f:
        for arm in ARMS:
            if arm == "patched":
                patch_generate()
                if not getattr(type(model).generate, "_prefix_mask", False):
                    raise SystemExit(f"{type(model).__name__} overrides generate(); the patch does not reach it")
            t0 = time.monotonic()
            for s in range(0, len(items), args.batch):
                enc = tok(rendered[s:s + args.batch], return_tensors="pt", padding=True,
                          add_special_tokens=False).to("cuda")
                if arm == "masked":
                    enc["token_type_ids"] = enc["attention_mask"].clone()
                with torch.no_grad():
                    gen = model.generate(**enc, do_sample=False, max_new_tokens=4, pad_token_id=tok.pad_token_id,
                                         disable_compile=True)
                width = enc["input_ids"].shape[-1]
                for j, x in enumerate(items[s:s + args.batch]):
                    new = gen[j][width:].tolist()
                    text = tok.decode(new, skip_special_tokens=True)
                    p = letter(text, x["n_options"])
                    row = {"tag": args.tag, "arm": arm, "id": x["id"], "gold": x["gold"], "text": text,
                           "new_ids": new, "parsed": p, "correct": p == x["gold"]}
                    rows.append(row)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
            print(f"[{arm}] {time.monotonic() - t0:.0f} s")
    s = summarise(rows)
    out.with_name(f"readout-prefix-mask-{args.tag}.json").write_text(json.dumps(s, indent=2) + "\n", encoding="utf-8")
    for arm in ARMS:
        a = s[arm]
        print(f"{arm:8s} {a['correct']}/{a['n']} = {a['accuracy']:.3f} [{a['ci95'][0]:.3f}, {a['ci95'][1]:.3f}], "
              f"unparsed {a['unparsed']}")
    print(f"patched identical to masked on {s['patched_equals_masked']}/{s['masked']['n']}; "
          f"masked minus causal {s['masked_minus_causal']:+.3f}")


def selftest() -> None:
    class T(list):  # stands in for a tensor: clone and new_ones are all the wrapper uses
        shape = property(lambda self: len(self))
        def clone(self): return T(self)
        def new_ones(self, n): return T([1] * n)

    class Model:
        def __init__(self, prefix_lm): self.config = type("C", (), {"prefix_lm": prefix_lm})()
        def generate(self, *args, **kwargs): return kwargs

    gen = with_prefix_mask(Model.generate)
    STATS.update(calls=0, filled=0, model=None)
    mask = T([0, 1, 1])
    assert gen(Model(True), input_ids=T([5, 6, 7]), attention_mask=mask)["token_type_ids"] == [0, 1, 1]
    assert gen(Model(True), input_ids=T([5, 6, 7]), attention_mask=mask)["token_type_ids"] is not mask
    assert gen(Model(True), input_ids=T([5, 6]), attention_mask=T([1, 1]),
               token_type_ids=T([1, 0]))["token_type_ids"] == [1, 0]
    assert "token_type_ids" not in gen(Model(False), input_ids=T([5]), attention_mask=T([1]))
    assert gen(Model(True), T([5, 6]))["token_type_ids"] == [1, 1]
    assert gen(Model(True), inputs=T([5, 6]))["token_type_ids"] == [1, 1]
    assert gen._prefix_mask and gen.__name__ == "generate"
    # 5 prefix_lm calls above, 4 filled (one had explicit token_type_ids); the non-prefix call is not counted
    assert STATS["calls"] == 5 and STATS["filled"] == 4 and STATS["model"]["dtype"] == "None", STATS
    assert gen(Model(True), input_ids=T([5]), temperature=0.0)["temperature"] == 0.0     # greedy off: untouched
    GREEDY.update(on=True, changed=0)
    try:
        k = gen(Model(True), input_ids=T([5]), attention_mask=T([1]), do_sample=True, temperature=0.0, top_p=0.9)
        assert k["do_sample"] is False and not any(s in k for s in SAMPLING) and k["token_type_ids"] == [1]
        assert gen(Model(True), input_ids=T([5]), do_sample=False)["do_sample"] is False
        assert GREEDY["changed"] == 1, GREEDY
    finally:
        GREEDY.update(on=False, changed=0)

    for text, n, want in [("B", 4, "B"), (" C.", 4, "C"), ("**D**", 4, "D"), ("The answer is A", 4, "A"),
                          ("A or B", 4, "A"), ("", 4, None), ("E", 4, None), ("E", 5, "E"), ("Bee", 4, None)]:
        assert letter(text, n) == want, (text, letter(text, n))

    row = {"id": "x", "question": "Q?", "answerKey": "3",
           "choices": {"label": ["1", "2", "3", "4"], "text": ["a", "b", "c", "d"]}}
    it = arc_item(row)
    assert it["gold"] == "C" and it["n_options"] == 4 and "\nC. c\n" in it["prompt"] and it["prompt"].endswith(INSTRUCTION)

    lo, hi = wilson(50, 100)
    assert 0.40 < lo < 0.41 and 0.59 < hi < 0.60 and math.isnan(wilson(0, 0)[0])

    rows = [{"arm": a, "id": i, "new_ids": [1, 2] if a != "causal" else [3], "parsed": "A" if a != "causal" else None,
             "correct": a != "causal"} for a in ARMS for i in ("q1", "q2")]
    s = summarise(rows)
    assert s["patched_equals_masked"] == 2 and s["masked_minus_causal"] == 1.0 and s["causal"]["unparsed"] == 2
    print("selftest ok")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--tag")
    ap.add_argument("--model", help="checkpoint folder; default: base Mimir v1.5 at the pinned revision")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    if args.selftest:
        selftest()
    elif args.probe:
        if not args.tag:
            ap.error("--probe needs --tag")
        probe(args)
    else:
        ap.error("--selftest or --probe")


if __name__ == "__main__":
    main()
