"""GLM-5.3 scenarios, SFT answers and DPO pairs for the 33 covered DFM training units (decisions-log 2026-11-09).

DFM's pipeline (jjzha/synthetic-danish-values-pipeline at da1d8fec) runs as published from its scenarios stage.
value_units.jsonl is seeded with the covered training units, copied unchanged from DFM's dataset. configs/default.yaml
is used with three changes: the model (GLM-5.3 on the UCloud AI endpoint, reasoning effort high), 8 scenarios per unit,
and the run's seed. Output goes to data/datagen/glm53/<run-id>/ (DFM's files, meta.json, reasoning.jsonl,
pipeline.log). Per-call usage goes to data/datagen/glm53/usage.jsonl. A stopped run resumes at the first missing stage.

    python experiments/datagen/run_datagen.py --selftest
    python experiments/datagen/run_datagen.py --run-id run1 --seed 1 --dry-run
    python experiments/datagen/run_datagen.py --run-id pilot --seed 0 --sub-articles 11.5,4.1
"""

import argparse
import json
import logging
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from lib import paths

sys.path.insert(0, str(Path(__file__).resolve().parent))
import api_client  # noqa: E402

SRC = paths.DATA / "sft" / "source"
ROUTING = paths.ROOT / "experiments" / "sft" / "dfm-routing.json"
OUT = paths.DATA / "datagen" / "glm53"
PIPELINE = paths.ROOT / "external" / "synthetic-danish-values-pipeline"   # gitignored clone at da1d8fec
EXPECTED_UNITS = 33
N_PER_UNIT = 8
STAGES = ["scenarios", "sft", "dpo"]


def train_units() -> list[dict]:
    """The used units with training scenarios, in DFM's value_units.jsonl order."""
    routing = json.loads(ROUTING.read_text())["units"]
    train_ids = {json.loads(x)["value_unit_id"] for x in (SRC / "scenarios_train.jsonl").read_text().splitlines()}
    units = [json.loads(x) for x in (SRC / "value_units.jsonl").read_text().splitlines()]
    out = [u for u in units if routing[u["id"]]["used"] and u["id"] in train_ids]
    if len(out) != EXPECTED_UNITS:
        raise SystemExit(f"expected {EXPECTED_UNITS} covered training units, got {len(out)}")
    return [{**u, "sub_article": routing[u["id"]]["sub_article"]} for u in out]


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True).stdout.strip()


def build_config(p, repo: Path, seed: int, out: Path):
    cfg = p.config.load_config(repo / "configs" / "default.yaml")
    changes = {"llm.model": [cfg.llm.model, api_client.MODEL], "llm.seed": [cfg.llm.seed, seed],
               "scenarios.num_per_value_unit": [cfg.scenarios.num_per_value_unit, N_PER_UNIT],
               "output_dir": [cfg.output_dir, str(out.relative_to(paths.ROOT))]}
    cfg.llm.model, cfg.llm.seed, cfg.scenarios.num_per_value_unit, cfg.output_dir = api_client.MODEL, seed, N_PER_UNIT, str(out)
    return cfg, changes


def summary(out: Path, run_id: str) -> dict:
    def rows(name):
        f = out / name
        return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
    usage = OUT / "usage.jsonl"
    calls = [r for r in map(json.loads, usage.read_text().splitlines()) if r["run"] == run_id] if usage.exists() else []
    sft = rows("sft.jsonl")
    tok = lambda k: sum(r.get(k) or 0 for r in calls)
    return {"scenarios": len(rows("scenarios.jsonl")), "sft": len(sft), "dpo": len(rows("dpo.jsonl")),
            "sft_empty": sum(not r["response"].strip() for r in sft),
            "calls": dict(Counter(r["status"] for r in calls)), "calls_by_stage": dict(Counter(r["stage"] for r in calls)),
            "retried": sum(r["attempts"] > 1 for r in calls),
            "finish_length": sum(r.get("finish_reason") == "length" for r in calls),
            "prompt_tokens": tok("prompt_tokens"), "completion_tokens": tok("completion_tokens"),
            "seconds_total": round(sum(r.get("seconds") or 0 for r in calls), 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", type=Path, default=PIPELINE, help="clone of the pipeline repo at da1d8fec")
    ap.add_argument("--run-id")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--sub-articles", help="comma list, e.g. 11.5,4.1 (default: all 33 units)")
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--effort", default="high", choices=["low", "high", "max"])
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        with tempfile.TemporaryDirectory() as tmp:
            api_client.selftest(args.pipeline, Path(tmp))
        return
    if not args.run_id or args.seed is None:
        ap.error("--run-id and --seed are required")
    stages = args.stages.split(",")
    if not set(stages) <= set(STAGES):
        ap.error(f"stages are {STAGES}")

    units = train_units()
    if args.sub_articles:
        wanted = args.sub_articles.split(",")
        missing = set(wanted) - {u["sub_article"] for u in units}
        if missing:
            raise SystemExit(f"no covered training unit in sub-article(s) {sorted(missing)}")
        units = [u for u in units if u["sub_article"] in wanted]
    p = api_client.load(args.pipeline)
    out = OUT / args.run_id
    cfg, changes = build_config(p, args.pipeline, args.seed, out)
    meta = {"run_id": args.run_id, "seed": args.seed,
            "seed_note": "sent with every request; the endpoint ignores it (pilot 2026-11-09), so runs are not "
                         "reproducible call for call",
            "endpoint": api_client.BASE, "model": api_client.MODEL,
            "reasoning_effort": args.effort, "concurrency": args.concurrency, "stages": stages,
            "pipeline": {"repo": "jjzha/synthetic-danish-values-pipeline", "commit": api_client.PIPELINE_COMMIT,
                         "config": "configs/default.yaml", "changes": changes},
            "config": cfg.model_dump(),
            "units": [{"id": u["id"], "sub_article": u["sub_article"]} for u in units],
            "value_units_sha16": api_client.sha16((SRC / "value_units.jsonl").read_text()),
            "routing_sha16": api_client.sha16(ROUTING.read_text()),
            "code_commit": git(paths.ROOT, "rev-parse", "--short", "HEAD"),
            "code_dirty": bool(git(paths.ROOT, "status", "--porcelain", "experiments/datagen"))}
    n = len(units)
    print(f"{n} units in {len({u['sub_article'] for u in units})} sub-articles -> {out.relative_to(paths.ROOT)}")
    print(f"config changes: {json.dumps(changes)}")
    print(f"calls, about: scenarios {n}, sft {n * N_PER_UNIT}, dpo {n * N_PER_UNIT} to {2 * n * N_PER_UNIT} "
          f"(plus JSON retries); concurrency {args.concurrency}")
    if args.dry_run:
        api_client.token()
        print("key found in code/.env; dry run, nothing written, no calls")
        return

    meta_path = out / "meta.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        same = ("seed", "model", "reasoning_effort", "units", "pipeline", "value_units_sha16")
        if any(old[k] != meta[k] for k in same):
            raise SystemExit(f"{meta_path} exists with other settings; use a new --run-id")
        meta["started"] = old["started"]
    else:
        meta["started"] = datetime.now(timezone.utc).isoformat()
    out.mkdir(parents=True, exist_ok=True)
    vu_path = out / "value_units.jsonl"
    if not vu_path.exists():
        vu_path.write_text("".join(json.dumps({k: u[k] for k in u if k != "sub_article"}, ensure_ascii=False) + "\n"
                                   for u in units))
    meta_path.write_text(json.dumps({**meta, "status": "running"}, indent=1, ensure_ascii=False))

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / "pipeline.log")])
    client = p.APIClient(cfg.llm, run_id=args.run_id, effort=args.effort, usage_path=OUT / "usage.jsonl",
                         reasoning_path=out / "reasoning.jsonl", concurrency=args.concurrency)
    p.run.LLMClient = lambda _settings: client        # run_pipeline builds its own client; hand it ours
    status = "stopped"
    try:
        p.run.run_pipeline(vu_path, cfg, stages, force=False)   # the doc is only read by the segment stage
        status = "done"
    finally:
        meta_path.write_text(json.dumps({**meta, "status": status,
                                         "finished": datetime.now(timezone.utc).isoformat(),
                                         "summary": summary(out, args.run_id)}, indent=1, ensure_ascii=False))
    print(json.dumps(summary(out, args.run_id), indent=1))


if __name__ == "__main__":
    main()
