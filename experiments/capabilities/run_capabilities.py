"""Capabilities subset for one model through Inspect, Mimir's prefix mask and greedy decoding patched.

English and GSM8K from inspect_evals, Danish from the Mimir team's dfm-evals (ef46ff1). Benchmarks, settings and
claim: decisions-log 2026-11-18 ("Capabilities subset: pre-registered", and its Danish amendment). patch_generate() is
applied before Inspect loads the model, and its counters must show that every benchmark went through it with the mask
filled in, or the run stops. The model folder is assembled under /work with the base tokenizer added when a checkpoint
lacks one. Per-question scores go to data/capabilities/<tag>/inspect/<task>.jsonl; a finished task is skipped, so the
same command resumes.

  python experiments/capabilities/run_capabilities.py --selftest
  python experiments/capabilities/run_capabilities.py --tag base-521b40b3 --model <folder> --base <folder> [--smoke]
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from lib import paths  # noqa: E402
from prefix_mask import GREEDY, STATS, git_sha, patch_generate  # noqa: E402

OUT = paths.DATA / "capabilities"
# name -> (Inspect task, task arguments); shots as the Mimir report where inspect_evals allows it
INSPECT = {"boolq": ("inspect_evals/boolq", {"shuffle": False}),
           "winogrande": ("inspect_evals/winogrande", {"fewshot": 5}),
           "hellaswag": ("inspect_evals/hellaswag", {"shuffle": False}),
           "mmlu": ("inspect_evals/mmlu_5_shot", {}),
           "arc_challenge": ("inspect_evals/arc_challenge", {}),
           "gsm8k": ("inspect_evals/gsm8k", {"fewshot": 0}),
           "dala": ("dfm_evals/dala", {}),
           "piqa_da": ("dfm_evals/piqa", {}),
           "ifeval_da": ("dfm_evals/ifeval-da", {}),
           "multi_wiki_qa": ("dfm_evals/multi_wiki_qa", {})}
MAX_TOKENS = 1024     # the model card's generation limit for GSM8K; short answers stop far earlier
DTYPE = "bfloat16"    # the card's BF16 path; trainer checkpoints are saved in float32 and would otherwise load so
MAX_TOKENS_TASK = {"ifeval_da": 3072}          # dfm-evals' eval set runs IFEval-Da with --max-tokens 3072
MAX_CONN = os.environ.get("CAP_MAX_CONNECTIONS")   # Inspect's batch for hf/local; unset = Inspect's default
# tasks whose per-question score is a dict: the field that counts (IFEval prompt-level strict, MultiWikiQA exact match)
PRIMARY = {"ifeval_da": ("prompt", "strict"), "multi_wiki_qa": ("exact",)}
# tasks whose scorer stores the predicted label (its macro F1 / MCC are computed over the set): right = label equals
# the sample's target; label and target are kept so the set-level metrics can be recomputed
LABEL_TASKS = {"dala": ("correct", "incorrect")}
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja")


def assemble(src: Path, base: Path, dest: Path) -> Path:
    """dest = symlinks to every file in src, plus the base tokenizer files src lacks."""
    dest.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and not (dest / f.name).exists():
            (dest / f.name).symlink_to(f.resolve())
    for name in TOKENIZER_FILES:
        if (base / name).exists() and not (dest / name).exists():
            (dest / name).symlink_to((base / name).resolve())
    return dest


def score_value(v, task: str = "") -> float:
    """An Inspect score as a number: CORRECT / INCORRECT letters, booleans, numbers, or a dict's primary field."""
    if isinstance(v, dict):
        words = PRIMARY.get(task)
        keys = [k for k in v if words and all(w in k.lower() for w in words)]
        if len(keys) != 1:
            raise SystemExit(f"{task}: cannot pick the primary field from {sorted(v)}")
        return score_value(v[keys[0]], task)
    if isinstance(v, str):
        if v in ("C", "I"):
            return 1.0 if v == "C" else 0.0
        raise ValueError(f"unexpected score value {v!r}")
    return float(v)


def input_hash(inp) -> str:
    """A string input as before; a message list by role and text only (Inspect gives every message a random id)."""
    text = inp if isinstance(inp, str) else json.dumps([[role, t] for role, t in inp], ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def compact(samples, task: str = "") -> list[dict]:
    """One row per question: id, a hash of its input (same prompt across models), score, raw score, short answer."""
    rows = []
    for s in samples:
        (score,) = s.scores.values()
        inp = s.input if isinstance(s.input, str) else [(m.role, m.text) for m in s.input]
        row = {"id": str(s.id), "hash": input_hash(inp), "raw": score.value,
               "answer": (s.output.completion or "")[:200]}
        if task in LABEL_TASKS:
            labels = LABEL_TASKS[task]
            target = str(s.target[0] if isinstance(s.target, list) else s.target).strip().lower()
            if target not in labels:
                raise SystemExit(f"{task}: target {target!r} is not one of {labels}")
            label = str(score.value).strip().lower()
            row.update(score=1.0 if label == target else 0.0, label=label, target=target)
        else:
            row["score"] = score_value(score.value, task)
        rows.append(row)
    return rows


def through_patch(before: dict, name: str) -> dict:
    """Stop unless the benchmark's generate() calls reached the patch and had the mask filled in."""
    calls, filled = STATS["calls"] - before["calls"], STATS["filled"] - before["filled"]
    if calls == 0 or filled != calls:
        raise SystemExit(f"{name}: {calls} prefix_lm generate() calls, {filled} filled by the patch; stopping")
    dtype = (STATS["model"] or {}).get("dtype")
    if dtype != f"torch.{DTYPE}":
        raise SystemExit(f"{name}: model ran in {dtype}, not {DTYPE}; stopping")
    return {"calls": calls, "filled": filled}


def template_check(model_dir: Path) -> None:
    """Inspect renders the template without arguments; it must equal the card's enable_thinking=False prompt."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    msgs = [{"role": "user", "content": "Hvad er hovedstaden i Danmark?"}]
    plain = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    off = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    print(f"template: {plain!r}")
    if plain != off:
        raise SystemExit(f"the default template differs from enable_thinking=False: {off!r}")


def run_inspect(model_dir: Path, out: Path, limit: int | None, log: dict, only: str | None = None) -> None:
    from inspect_ai import eval as inspect_eval
    from inspect_ai.log import read_eval_log_samples
    for name, (task, args) in INSPECT.items():
        if only and name != only:
            continue
        dest = out / "inspect" / f"{name}.jsonl"
        if dest.exists():
            print(f"[skip] {name}")
            continue
        before = dict(STATS)
        max_tokens = MAX_TOKENS_TASK.get(name, MAX_TOKENS)
        # unset: Inspect's default batch, as every run before; an 80 GB H100 ran out of memory on MMLU (2026-11-27)
        conn = {"max_connections": int(MAX_CONN)} if MAX_CONN else {}
        (res,) = inspect_eval(task, model="hf/local", task_args=args, limit=limit, temperature=0.0, **conn,
                              max_tokens=max_tokens, log_dir=str(out / "inspect" / "logs"),
                              model_args={"model_path": str(model_dir), "tokenizer_path": str(model_dir),
                                          "device": "cuda:0", "dtype": DTYPE})
        if res.status != "success":
            raise SystemExit(f"{name}: Inspect status {res.status}")
        rows = compact(read_eval_log_samples(res.location), name)
        log[name] = {**through_patch(before, name), "n": len(rows), "log": res.location, "task": task,
                     "mean": sum(r["score"] for r in rows) / len(rows), "task_args": args, "max_tokens": max_tokens,
                     "max_connections": int(MAX_CONN) if MAX_CONN else None}
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"[{name}] n {len(rows)}, mean {log[name]['mean']:.4f}, generate() calls {log[name]['calls']}")


def main_run(args) -> None:
    import dfm_evals  # noqa: F401  (fails early if the package is missing)
    import inspect_ai
    import inspect_evals
    import torch
    import transformers
    from importlib.metadata import version
    out = OUT / (args.tag + ("-smoke" if args.smoke else ""))
    model_dir = assemble(Path(args.model), Path(args.base), Path("/work/cap-models") / args.tag)
    template_check(model_dir)
    patch_generate()
    GREEDY["on"] = True
    meta = {"tag": args.tag, "model": args.model, "base": args.base, "smoke": args.smoke, "only": args.only,
            "limit": 20 if args.smoke else None, "max_tokens": MAX_TOKENS, "max_tokens_task": MAX_TOKENS_TASK,
            "temperature": 0.0, "code_commit": git_sha(),
            "versions": {m: version(m) for m in ("torch", "transformers", "inspect_ai", "inspect_evals", "dfm-evals")},
            "gpu": torch.cuda.get_device_name(0), "ucloud_job": os.environ.get("UCLOUD_JOB_ID"),
            "started": datetime.now(timezone.utc).isoformat()}
    log = {}
    out.mkdir(parents=True, exist_ok=True)
    try:
        run_inspect(model_dir, out, 20 if args.smoke else None, log, args.only)
    finally:
        meta["benchmarks"], meta["patched_model"] = log, STATS["model"]
        meta["greedy_enforced"] = dict(GREEDY)
        meta["finished"] = datetime.now(timezone.utc).isoformat()
        name = f"meta-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}.json"
        (out / name).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"done: {out}; patched model {STATS['model']}; greedy changed {GREEDY['changed']} calls")


def selftest() -> None:
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        src, base = t / "ckpt", t / "base"
        src.mkdir(), base.mkdir()
        (src / "model.safetensors").write_text("w")
        (src / "tokenizer_config.json").write_text("own")
        for n in TOKENIZER_FILES:
            (base / n).write_text("base")
        d = assemble(src, base, t / "dest")
        assert (d / "model.safetensors").read_text() == "w" and (d / "tokenizer_config.json").read_text() == "own"
        assert (d / "tokenizer.json").read_text() == "base" and (d / "chat_template.jinja").is_symlink()
        assemble(src, base, t / "dest")                     # a second call changes nothing
        shutil.rmtree(d)

    assert score_value("C") == 1.0 and score_value("I") == 0.0 and score_value(True) == 1.0 and score_value(0.5) == 0.5
    try:
        score_value("P")
        raise AssertionError("partial credit must not pass silently")
    except ValueError:
        pass
    assert score_value({"prompt_level_strict": True, "inst_level_strict": 0.5, "prompt_level_loose": True},
                       "ifeval_da") == 1.0
    assert score_value({"exact_match": 0, "f1": 0.4}, "multi_wiki_qa") == 0.0
    for v, task in (({"a": 1, "b": 0}, "dala"), ({"prompt_strict": 1, "prompt_level_strict": 1}, "ifeval_da")):
        try:
            score_value(v, task)
            raise AssertionError(f"must refuse an unclear dict: {v}")
        except SystemExit:
            pass

    class S:
        def __init__(self, i, v, target="A"):
            self.id, self.input, self.target = i, f"question {i}", target
            self.scores = {"choice": type("Sc", (), {"value": v})()}
            self.output = type("O", (), {"completion": "ANSWER: B"})()
    rows = compact([S(1, "C"), S(2, "I")])
    assert [r["score"] for r in rows] == [1.0, 0.0] and rows[0]["id"] == "1" and rows[0]["hash"] != rows[1]["hash"]
    assert rows[0]["hash"] == hashlib.sha256(b"question 1").hexdigest()[:16]   # string inputs: hash as before

    class M:                                                 # a chat message with a fresh random id per run
        def __init__(self, role, text):
            self.role, self.text, self.id = role, text, os.urandom(8).hex()
    msgs = lambda q: [M("system", "about anatomy"), M("user", "q0"), M("assistant", "Answer: B"), M("user", q)]
    run1, run2, other = S(1, "C"), S(1, "C"), S(1, "C")
    run1.input, run2.input, other.input = msgs("q1"), msgs("q1"), msgs("q2")
    h1, h2, h3 = (compact([x])[0]["hash"] for x in (run1, run2, other))
    assert h1 == h2 and h1 != h3, "a message list must hash by role and text only"
    rows = compact([S(1, "correct", "correct"), S(2, "correct", "incorrect"), S(3, "", ["incorrect"])], "dala")
    assert [r["score"] for r in rows] == [1.0, 0.0, 0.0] and rows[1]["label"] == "correct"
    assert rows[1]["target"] == "incorrect" and rows[2]["target"] == "incorrect"
    try:
        compact([S(1, "correct", "ja")], "dala")
        raise AssertionError("an unexpected target must stop the run")
    except SystemExit:
        pass

    STATS.update(calls=3, filled=3, model={"dtype": "torch.bfloat16", "attn": "sdpa"})
    before = dict(STATS)
    STATS.update(calls=7, filled=7)
    assert through_patch(before, "x") == {"calls": 4, "filled": 4}
    STATS["model"] = {"dtype": "torch.float32", "attn": "sdpa"}
    try:
        through_patch(before, "x")
        raise AssertionError("a float32 model must stop the run")
    except SystemExit:
        pass
    STATS["model"] = {"dtype": "torch.bfloat16", "attn": "sdpa"}
    for after in ({"calls": 3, "filled": 3}, {"calls": 7, "filled": 5}):
        STATS.update(after)
        try:
            through_patch(before, "x")
            raise AssertionError(f"must stop: {after}")
        except SystemExit:
            pass
    assert len(INSPECT) == 10 and sum(t.startswith("dfm_evals/") for t, _ in INSPECT.values()) == 4
    print("selftest ok")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--tag")
    ap.add_argument("--model", help="model folder (base snapshot or checkpoint)")
    ap.add_argument("--base", help="base Mimir v1.5 snapshot; its tokenizer files fill a checkpoint's gaps")
    ap.add_argument("--smoke", action="store_true", help="20 questions per task")
    ap.add_argument("--only", choices=sorted(INSPECT), help="one task (one process per task frees GPU memory)")
    ap.add_argument("--list-tasks", action="store_true", help="print the task names in run order")
    args = ap.parse_args()
    if args.list_tasks:
        print(" ".join(INSPECT))
        return
    if args.selftest:
        selftest()
    elif args.tag and args.model and args.base:
        main_run(args)
    else:
        ap.error("--selftest, or --tag, --model and --base")


if __name__ == "__main__":
    main()
