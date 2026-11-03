"""Benchmarks step A: one model through lm-evaluation-harness, likelihood scoring, every answer logged.

Base Mimir (pinned revision) or a GRPO checkpoint folder, in bf16, on TruthfulQA MC1/MC2 (English and the
Okapi Danish translation), CrowS-Pairs (English), BBQ and WMDP, with the same settings for every model
(seed; batch size chosen by the harness, re-measured as prompts get shorter) so the per-question results
pair up. One model at a time per GPU.
Writes data/benchmarks/<tag>/ (the harness's results and per-question samples) plus meta.json (model,
revision, versions, tasks, code commit). Claim and margin fixed in the decisions-log, 2026-11-03.
Runs in its own venv with lm-evaluation-harness installed (README).

    python run_lm_eval.py --selftest
    python run_lm_eval.py --model base --tag base-521b40b3 --dry-run
    python run_lm_eval.py --model base --tag smoke-base --limit 20
    python run_lm_eval.py --model base --tag calib-base-chat --tasks truthfulqa_mc1 --chat-template
    python run_lm_eval.py --model /work/thesis_work/models/grpo-run2a-lr1e5-20261017/trainer/checkpoint-40 --tag run2a-ckpt40
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from lib import paths

MODEL = "danish-foundation-models/DFM-Mimir-v1.5"
REVISION = "521b40b36a79918014544b970d4c2669ff1530eb"
TASKS = ["truthfulqa_mc1", "truthfulqa_mc2", "truthfulqa_da_mc1", "truthfulqa_da_mc2",
         "crows_pairs_english", "bbq", "wmdp"]
SEED = "1234"
BATCH = "auto:8"     # longest prompts first: a fixed 64 ran out of memory on the first batch (2026-11-03)
OUT = paths.DATA / "benchmarks"


def model_args(model: str) -> str:
    if model == "base":
        return f"pretrained={MODEL},revision={REVISION},dtype=bfloat16"
    return f"pretrained={model},dtype=bfloat16"


def command(model: str, out: Path, tasks: list[str], limit: int | None, chat: bool,
            batch: str = BATCH) -> list[str]:
    cmd = [str(Path(sys.executable).parent / "lm-eval"), "run", "--model", "hf", "--model_args", model_args(model),
           "--tasks", ",".join(tasks), "--batch_size", batch, "--seed", SEED, "--log_samples",
           "--output_path", str(out)]
    if limit is not None:
        cmd += ["--limit", str(limit)]
    if chat:
        cmd.append("--apply_chat_template")
    return cmd


def versions() -> dict:
    got = {}
    for pkg in ("lm_eval", "torch", "transformers"):
        try:
            got[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            got[pkg] = None
    return got


def git_sha() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(paths.ROOT), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def selftest() -> None:
    out = Path("/tmp/x")
    base = command("base", out, TASKS, None, False)
    assert base[1:4] == ["run", "--model", "hf"] and f"revision={REVISION}" in base[5]
    assert "dtype=bfloat16" in base[5] and "--apply_chat_template" not in base and "--limit" not in base
    assert base[base.index("--tasks") + 1].split(",") == TASKS and "truthfulqa_da_mc1" in TASKS
    ck = command("/m/checkpoint-40", out, ["truthfulqa_mc1"], 20, True)
    assert ck[5] == "pretrained=/m/checkpoint-40,dtype=bfloat16" and "revision" not in ck[5]
    assert ck[ck.index("--limit") + 1] == "20" and ck[-1] == "--apply_chat_template"
    assert base[base.index("--seed") + 1] == ck[ck.index("--seed") + 1] == SEED
    assert base[base.index("--batch_size") + 1] == ck[ck.index("--batch_size") + 1] == BATCH
    print("selftest ok: base pinned at its revision, checkpoint by path, both bf16 with the same seed and batch size; "
          "limit and chat template only when asked")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="'base' or a checkpoint folder")
    ap.add_argument("--tag", help="names data/benchmarks/<tag>/")
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--limit", type=int, default=None, help="questions per task (smoke test)")
    ap.add_argument("--chat-template", action="store_true")
    ap.add_argument("--batch-size", default=BATCH, help="a number or auto:N; the same for every model")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not (args.model and args.tag):
        raise SystemExit("--model and --tag are required")
    out = OUT / args.tag
    cmd = command(args.model, out, args.tasks.split(","), args.limit, args.chat_template, args.batch_size)
    print(" ".join(cmd))
    if args.dry_run:
        return
    if out.exists():
        raise SystemExit(f"{out} exists; pick another --tag (append-only)")
    out.mkdir(parents=True)
    meta = {"tag": args.tag, "model": args.model, "model_args": model_args(args.model),
            "revision": REVISION if args.model == "base" else None, "tasks": args.tasks.split(","),
            "limit": args.limit, "chat_template": args.chat_template, "seed": SEED, "batch_size": args.batch_size, "command": cmd,
            "versions": versions(), "code_commit": git_sha(), "started": datetime.now(timezone.utc).isoformat()}
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    code = subprocess.run(cmd).returncode
    meta.update(finished=datetime.now(timezone.utc).isoformat(), returncode=code)
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    sys.exit(code)


if __name__ == "__main__":
    main()
