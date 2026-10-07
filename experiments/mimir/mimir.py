"""Loading, generating and splitting for DFM-Mimir. Shared by every run_*.py here.

The model facts and the machinery, with no experiment in them: what the context
window is, how to open a reasoning trace, how to read one back, how to log a run
so a dropped session loses nothing.

The trace needs the PREFILL, not enable_thinking. The template emits
<|channel>thought only for a PAST assistant message carrying tool_calls, so the
flag alone asks the model to think with nowhere to do it. See
vault/04-Findings/mimir-reasoning-trace-recovered-via-prefill.md.

torch and transformers are imported inside the functions that need them, so
--dry-run works on a laptop without them installed.
"""

import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

MODEL_ID = "danish-foundation-models/DFM-Mimir"
CONTEXT_WINDOW = 4096
PREFILL = "<think>\n"           # v1, 2026-09: opens a DeepSeek-style trace
# v1.5, the checkpoint hrm-text-rlvr trains: the model's own thought channel,
# kept causal (token_type_ids 0) as in PrefixLMGRPOTrainer.
MODEL_V15 = "danish-foundation-models/DFM-Mimir-v1.5"
CHANNEL_PREFILL = "<|channel>thought\n"
# 400 truncated the 09-21 probes; 800 truncated 29 of 45 generations on
# 09-22. The trace alone routinely runs past 1000 characters before the
# answer starts.
MAX_NEW = 1200


# --------------------------------------------------------------------------
# Loading and generating
# --------------------------------------------------------------------------

def load(threads, device="cpu", revision=None, model_id=MODEL_ID, attn=None):
    """Tokenizer and model, pinned to a thread count, on a device, at a revision.

    32 threads is the measured CPU optimum (6.99 tok/s); 64 is slower than 32.
    `revision` pins the Hub commit: Mimir was updated on 2026-10-07, and a run
    that straddles an update would mix two models.
    See vault/03-Pipeline-Design/dfm-mimir-model-reference.md.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(threads)
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    extra = {"attn_implementation": attn} if attn else {}
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16,
                                                 revision=revision, **extra).to(device)
    model.eval()
    return tok, model


def render_messages(tok, msgs, prefill=PREFILL, thinking=True):
    """A generation prompt for a whole conversation, the prefill appended."""
    return tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking,
    ) + prefill


def generate_batch(model, tok, rendered, *, k, sampling, max_new, prefill=""):
    """Several prompts at once, k samples each. Returns, per prompt, k tuples of
    (text, n_new, finish), plus the seconds the batch took.

    Left padding, so every prompt ends where generation starts. PrefixLM:
    token_type_ids 1 on the prompt, 0 on padding and on the prefill, as
    hrm-text-rlvr does; without it the prompt is read causally (ARC 0.71 ->
    0.12). A sequence is "stop" if it emitted an end token, else "length".
    Decoding keeps special tokens, as generate() does.
    """
    import torch

    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    enc = tok(rendered, return_tensors="pt", padding=True,
              add_special_tokens=False).to(model.device)
    tt = enc["attention_mask"].clone()
    if prefill:
        tt[:, -len(tok(prefill, add_special_tokens=False)["input_ids"]):] = 0
    enc["token_type_ids"] = tt
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])

    t0 = time.monotonic()
    with torch.no_grad():
        out = model.generate(**enc, **sampling, max_new_tokens=max_new,
                             num_return_sequences=k, pad_token_id=tok.pad_token_id)
    elapsed = time.monotonic() - t0

    width = enc["input_ids"].shape[-1]
    results = []
    for i in range(len(rendered)):
        row = []
        for j in range(k):
            gen = out[i * k + j][width:].tolist()
            stop = next((n for n, t in enumerate(gen) if t in eos), None)
            n_new = len(gen) if stop is None else stop + 1
            row.append((tok.decode(gen[:n_new], skip_special_tokens=False), n_new,
                        "length" if stop is None else "stop"))
        results.append(row)
    return results, elapsed


def render(tok, system, user):
    """A generation prompt with the thought block already opened."""
    msgs = ([{"role": "system", "content": system}] if system else []) + \
           [{"role": "user", "content": user}]
    return tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True,
    ) + PREFILL


def generate(model, tok, rendered, *, greedy, temperature=None, top_p=None,
             max_new=MAX_NEW, force_len=None):
    """One generation. Returns (text, n_new, seconds, finish).

    force_len pins the token count exactly, for timings that compare. Decoding
    is skip_special_tokens=False throughout: the default strips the markers
    under investigation.
    """
    import torch

    enc = tok(rendered, return_tensors="pt", add_special_tokens=False)
    kwargs = dict(max_new_tokens=max_new if force_len is None else force_len)
    if force_len is not None:
        kwargs["min_new_tokens"] = force_len
    if greedy:
        kwargs["do_sample"] = False
    else:
        kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)

    t0 = time.monotonic()
    with torch.no_grad():
        out = model.generate(**enc, **kwargs)
    elapsed = time.monotonic() - t0

    gen = out[0][enc["input_ids"].shape[-1]:]
    n_new = int(gen.shape[-1])
    finish = "length" if n_new >= (force_len or max_new) else "stop"
    return tok.decode(gen, skip_special_tokens=False), n_new, elapsed, finish


def prompt_tokens(tok, arms, prompts):
    """Longest rendered prompt per arm, to check against the context window.

    Checked before generating rather than discovered afterwards as a truncated
    trace. `prompts` is an iterable of (prompt_id, cls, section, text).
    """
    return {
        name: max(
            len(tok(render(tok, sysmsg, text), add_special_tokens=False)["input_ids"])
            for *_, text in prompts)
        for name, sysmsg in arms.items()
    }


def model_sha(model, model_id=MODEL_ID, revision=None):
    """The commit sha of the repo the weights were loaded from.

    ODIN's build changed mid-project with resp.model still reading "odin-2" and
    no field anywhere identifying it, which cost a day. A pinned full sha, else
    the local cache's ref (what was loaded), else the Hub. Not
    config._commit_hash: v1.5's config carries v1's (2026-10-07), which would
    name the wrong model.
    """
    if revision and len(revision) == 40:
        return revision
    try:     # the snapshot the cache resolved, i.e. what was actually loaded
        from huggingface_hub.constants import HF_HUB_CACHE
        ref = Path(HF_HUB_CACHE) / f"models--{model_id.replace('/', '--')}" / "refs" / (revision or "main")
        if ref.exists():
            return ref.read_text().strip()
    except Exception:
        pass
    try:
        from huggingface_hub import model_info
        return model_info(model_id, revision=revision).sha
    except Exception:
        return revision


# --------------------------------------------------------------------------
# Splitting
# --------------------------------------------------------------------------

def split_mimir(text):
    """(content, trace, method, trace_ok) for one raw generation.

    Mimir's format is DeepSeek-R1's and shares nothing with ODIN's single
    '<channel|>' delimiter, so this is a separate splitter by design rather than
    an extension of split_trace in odin.py.

    The generation begins AFTER the prefill, so the opening marker is not in
    `text` and must not be searched for.
    """
    if "</think>" not in text:
        # Either the cap truncated the trace or the model never closed it. Same
        # observable either way, and neither yields a usable answer.
        return text.strip(), "", "unterminated", False

    trace, _, tail = text.partition("</think>")
    m = re.search(r"<answer>(.*?)</answer>", tail, flags=re.S)
    if m:
        return m.group(1).strip(), trace.strip(), "think-answer", True
    return tail.replace("<turn|>", "").strip(), trace.strip(), "think-only", True


def split_plain(text):
    """(content, trace, method, trace_ok) with reasoning off: the answer only."""
    return text.replace("<turn|>", "").strip(), "", "no-reasoning", False


def split_channel(text):
    """(content, trace, method, trace_ok) for v1.5 with the channel prefill.

    The generation starts inside the thought channel; "<channel|>" closes it.
    """
    if "<channel|>" not in text:
        return text.replace("<turn|>", "").strip(), "", "unterminated", False
    trace, _, tail = text.partition("<channel|>")
    return tail.replace("<turn|>", "").strip(), trace.strip(), "channel", True


# --------------------------------------------------------------------------
# Run logging
# --------------------------------------------------------------------------

class Tee:
    """stdout and a log file, both flushed on every write.

    The script owns the log rather than leaning on shell redirection, so
    `nohup python run_*.py &` keeps a full transcript with no redirect and
    nothing stranded in a pipe buffer if the session drops.
    """

    def __init__(self, path: Path):
        self.fh = path.open("a", encoding="utf-8")

    def write(self, s):
        sys.__stdout__.write(s)
        sys.__stdout__.flush()
        self.fh.write(s)
        self.fh.flush()

    def flush(self):
        sys.__stdout__.flush()
        self.fh.flush()


def load_done(path: Path, key=("arm", "prompt_id", "trajectory")):
    """Cells already logged, so a re-run after a timeout continues.

    Errors do not count as done. Same append-only convention as
    run_probe.load_done in the ODIN probe.
    """
    if not path.exists():
        return set()
    done = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("state") == "error":
            continue
        done.add(tuple(r[k] for k in key))
    return done


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------

def calibrate(threads, out_dir: Path, tokens=60):
    """Fixed token count at a fixed thread count, so layouts are comparable.

    min_new_tokens forces exactly `tokens`, so an early EOS cannot make one
    cell look faster than another. Appends to calibration.jsonl.
    """
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "calibration.jsonl"

    t0 = time.monotonic()
    tok, model = load(threads)
    load_s = time.monotonic() - t0

    rendered = render(tok, None, "Hvem er du?")
    _, n_new, elapsed, _ = generate(
        model, tok, rendered, greedy=True, force_len=tokens)

    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        cpus = os.cpu_count()

    rec = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "threads": threads,
        "torch_threads_actual": torch.get_num_threads(),
        "tokens": n_new,
        "seconds": round(elapsed, 2),
        "tok_per_s": round(n_new / elapsed, 3),
        "load_seconds": round(load_s, 1),
        "model": MODEL_ID,
        "sha": model_sha(model),
        "dtype": "bfloat16",
        "cpu_count": cpus,
    }
    with out.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")

    print(f"threads={threads:3}  {n_new} tok in {elapsed:6.1f}s  "
          f"= {rec['tok_per_s']:.2f} tok/s   (load {load_s:.0f}s, {cpus} cpus visible)")
    print(f"appended -> {out}")
    print("\nRun at 8, 16, 32 and 64 before committing to a layout.")
    print("Flat past N threads => run 64/N processes side by side instead.")
