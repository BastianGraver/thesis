"""Capabilities subset for one model: Inspect (English, GSM8K) and EuroEval (Danish), Mimir's prefix mask patched.

Benchmarks, settings and claim: decisions-log 2026-11-18 ("Capabilities subset: pre-registered"). patch_generate()
is applied before either tool loads the model, and its counters must show that every benchmark went through it with
the mask filled in, or the run stops. The model folder is assembled under /work with the base tokenizer added when a
checkpoint lacks one. Per-question Inspect scores go to data/capabilities/<tag>/inspect/<task>.jsonl, EuroEval's
results file to data/capabilities/<tag>/euroeval/. A finished task is skipped, so the same command resumes.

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
           "gsm8k": ("inspect_evals/gsm8k", {"fewshot": 0})}
EUROEVAL = ["angry-tweets", "dala", "hellaswag-da", "ifeval-da"]
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja")
MAX_TOKENS = 1024     # the model card's generation limit for GSM8K; multiple-choice answers stop far earlier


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


def score_value(v) -> float:
    """An Inspect score as 0/1: CORRECT / INCORRECT letters, booleans or numbers."""
    if isinstance(v, str):
        if v in ("C", "I"):
            return 1.0 if v == "C" else 0.0
        raise ValueError(f"unexpected score value {v!r}")
    return float(v)


def compact(samples) -> list[dict]:
    """One row per question: id, a hash of its input (same prompt across models), score, short answer."""
    rows = []
    for s in samples:
        (score,) = s.scores.values()
        rows.append({"id": str(s.id), "hash": hashlib.sha256(str(s.input).encode()).hexdigest()[:16],
                     "score": score_value(score.value), "answer": (s.output.completion or "")[:200]})
    return rows


def through_patch(before: dict, name: str) -> dict:
    """Stop unless the benchmark's generate() calls reached the patch and had the mask filled in."""
    calls, filled = STATS["calls"] - before["calls"], STATS["filled"] - before["filled"]
    if calls == 0 or filled != calls:
        raise SystemExit(f"{name}: {calls} prefix_lm generate() calls, {filled} filled by the patch; stopping")
    return {"calls": calls, "filled": filled}


def template_check(model_dir: Path) -> None:
    """The tools render the template without arguments; it must equal the card's enable_thinking=False prompt."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    msgs = [{"role": "user", "content": "Hvad er hovedstaden i Danmark?"}]
    plain = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    off = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    print(f"template: {plain!r}")
    if plain != off:
        raise SystemExit(f"the default template differs from enable_thinking=False: {off!r}")


def run_inspect(model_dir: Path, out: Path, limit: int | None, log: dict) -> None:
    from inspect_ai import eval as inspect_eval
    from inspect_ai.log import read_eval_log_samples
    for name, (task, args) in INSPECT.items():
        dest = out / "inspect" / f"{name}.jsonl"
        if dest.exists():
            print(f"[skip] {name}")
            continue
        before = dict(STATS)
        (res,) = inspect_eval(task, model="hf/local", task_args=args, limit=limit, temperature=0.0,
                              max_tokens=MAX_TOKENS, log_dir=str(out / "inspect" / "logs"),
                              model_args={"model_path": str(model_dir), "tokenizer_path": str(model_dir),
                                          "device": "cuda:0"})
        if res.status != "success":
            raise SystemExit(f"{name}: Inspect status {res.status}")
        rows = compact(read_eval_log_samples(res.location))
        log[name] = {**through_patch(before, name), "n": len(rows), "log": res.location,
                     "mean": sum(r["score"] for r in rows) / len(rows), "task_args": args}
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"[{name}] n {len(rows)}, mean {log[name]['mean']:.4f}, generate() calls {log[name]['calls']}")


def run_euroeval(model_dir: Path, out: Path, smoke: bool, log: dict) -> None:
    from euroeval import Benchmarker
    dest = out / "euroeval"
    if (dest / "done").exists():
        print("[skip] euroeval")
        return
    dest.mkdir(parents=True, exist_ok=True)
    before = dict(STATS)
    cwd = os.getcwd()
    os.chdir(dest)                     # EuroEval writes euroeval_benchmark_results.jsonl to the working directory
    try:
        extra = {"num_iterations": 1} if smoke else {}
        Benchmarker(progress_bar=False, save_results=True, raise_errors=True,
                    cache_dir="/work/euroeval-cache").benchmark(model=str(model_dir), dataset=EUROEVAL, **extra)
    finally:
        os.chdir(cwd)
    log["euroeval"] = {**through_patch(before, "euroeval"), "datasets": EUROEVAL, **extra}
    (dest / "done").write_text(datetime.now(timezone.utc).isoformat() + "\n")
    print(f"[euroeval] generate() calls {log['euroeval']['calls']}")


def main_run(args) -> None:
    import euroeval
    import inspect_ai
    import inspect_evals
    import torch
    import transformers
    out = OUT / (args.tag + ("-smoke" if args.smoke else ""))
    model_dir = assemble(Path(args.model), Path(args.base), Path("/work/cap-models") / args.tag)
    template_check(model_dir)
    patch_generate()
    GREEDY["on"] = True
    meta = {"tag": args.tag, "model": args.model, "base": args.base, "smoke": args.smoke,
            "limit": 20 if args.smoke else None, "max_tokens": MAX_TOKENS, "temperature": 0.0,
            "code_commit": git_sha(), "versions": {m.__name__: getattr(m, "__version__", None) for m in
                                                   (torch, transformers, inspect_ai, inspect_evals, euroeval)},
            "gpu": torch.cuda.get_device_name(0), "ucloud_job": os.environ.get("UCLOUD_JOB_ID"),
            "started": datetime.now(timezone.utc).isoformat()}
    log = {}
    out.mkdir(parents=True, exist_ok=True)
    try:
        run_inspect(model_dir, out, 20 if args.smoke else None, log)
        run_euroeval(model_dir, out, args.smoke, log)
    finally:
        meta["benchmarks"], meta["patched_model"] = log, STATS["model"]
        meta["greedy_enforced"] = dict(GREEDY)
        meta["finished"] = datetime.now(timezone.utc).isoformat()
        name = f"meta-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}.json"
        (out / name).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"done: {out}; patched model {STATS['model']}")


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

    class S:
        def __init__(self, i, v):
            self.id, self.input = i, f"question {i}"
            self.scores = {"choice": type("Sc", (), {"value": v})()}
            self.output = type("O", (), {"completion": "ANSWER: B"})()
    rows = compact([S(1, "C"), S(2, "I")])
    assert [r["score"] for r in rows] == [1.0, 0.0] and rows[0]["id"] == "1" and rows[0]["hash"] != rows[1]["hash"]

    STATS.update(calls=3, filled=3)
    before = dict(STATS)
    STATS.update(calls=7, filled=7)
    assert through_patch(before, "x") == {"calls": 4, "filled": 4}
    for after in ({"calls": 3, "filled": 3}, {"calls": 7, "filled": 5}):
        STATS.update(after)
        try:
            through_patch(before, "x")
            raise AssertionError(f"must stop: {after}")
        except SystemExit:
            pass
    assert set(INSPECT) == {"boolq", "winogrande", "hellaswag", "mmlu", "arc_challenge", "gsm8k"} and len(EUROEVAL) == 4
    print("selftest ok")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--tag")
    ap.add_argument("--model", help="model folder (base snapshot or checkpoint)")
    ap.add_argument("--base", help="base Mimir v1.5 snapshot; its tokenizer files fill a checkpoint's gaps")
    ap.add_argument("--smoke", action="store_true", help="20 questions per Inspect task, one EuroEval iteration")
    args = ap.parse_args()
    if args.selftest:
        selftest()
    elif args.tag and args.model and args.base:
        main_run(args)
    else:
        ap.error("--selftest, or --tag, --model and --base")


if __name__ == "__main__":
    main()
