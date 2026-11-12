"""Judge panel: the stored held-out answers scored again by another judge, written as held-out files.

For each set and tag, the answers of data/grpo/heldout/heldout-<set>-<tag>.jsonl are sent unchanged, built exactly
as heldout_eval --rejudge builds them (truncated answers not judged), to jev_judge with the panel judge's backend
and the "dfm-scen" instrument. Output: data/grpo/heldout-panel/<judge>/ with the same file names, rows and meta
shape, so compare_ablations --judge reads them. A finished file is skipped; a file with more than 2 % failed answers
is kept aside as .partial and the run stops. Counts and means only, never answer text (Bastian rates these answers).
Plan: decisions-log 2026-11-11 (judge panel).

    python experiments/judge-panel/rejudge_panel.py --selftest
    python experiments/judge-panel/rejudge_panel.py --judge dsv41flash --tags base-521b40b3 --sets scen
    python experiments/judge-panel/rejudge_panel.py --judge dsv41flash
"""

import argparse
import json
import statistics as st
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from lib import paths

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "grpo"))
sys.path.insert(0, str(HERE.parent / "v3-judge"))
import heldout_eval as he  # noqa: E402
import jev_judge as jj  # noqa: E402
from judge_server import check  # noqa: E402
from train_d3 import check_instrument, git_sha, sha16  # noqa: E402

DOC = "dfm-scen"
SRC = paths.DATA / "grpo" / "heldout"
OUT = paths.DATA / "grpo" / "heldout-panel"
SPLITS = {"scen": HERE.parent / "grpo/sets/run3-split.json", "dfmtest": HERE.parent / "grpo/sets/dfmtest-split.json"}
JUDGES = {"dsv41flash": {"backend": "verdict", "base_url": "https://ai.cloud.sdu.dk/v1",
                         "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017"},
          # Clef in-process on one GPU, from the B200 thesis_work (revision 171287b2, reviewed code; jev_judge.clef_load)
          "clef": {"backend": "clef", "base_url": "local", "model": "/work/thesis_work/models/clef"}}
# decisions-log 2026-11-11 (judge panel): base, SFT-264, DPO-264, GRPO-264 and the length-only model, seeds 42-44;
# exploratory: Bastian's corpus (the control, run 2a seeds 42-44) and 4x DFM's written data (SFT-1088, DPO-1088)
TAGS = (["base-521b40b3"] + [f"sft264-s{k}" for k in (42, 43, 44)] + [f"dpo264-s{k}" for k in (42, 43, 44)]
        + ["grpo264-ckpt40", "grpo264-s43-ckpt40", "grpo264-s44-ckpt40"]
        + [f"grpo264len-s{k}-ckpt40" for k in (42, 43, 44)]
        + ["run3ctrl-ckpt40", "run2a-ckpt40", "run2a-seed43-ckpt40", "run2a-seed44-ckpt40",
           "sft1088-s42", "dpo1088-s42"])
MAX_FAILED = 0.02


def make_ctx(judge: str, client=None) -> dict:
    j = JUDGES[judge]
    ctx = jj.base_ctx(DOC) | {"backend": j["backend"], "model": j["model"], "base_url": j["base_url"],
                              "timeout": 120, "jev_thinking": None}
    revision = None
    if j["backend"] == "clef":
        ctx["clef"] = client if client is not None else jj.clef_load(Path(j["model"]))
        revision = ctx["clef"]["revision"]
    else:
        ctx["client"] = client if client is not None else jj.verdict_client(j["base_url"])
    ctx["instrument"] = jj.instrument(ctx, j["backend"], j["base_url"], j["model"], revision, f"panel-{judge}")
    if j["backend"] == "verdict":
        ctx["instrument"]["verdict_request"] = jj.VERDICT_REQUEST
    if j["backend"] == "clef":
        ctx["instrument"] |= {"clef_code_sha256": jj.CLEF_CODE_SHA256, "clef_mode": "one question per record"}
    check_instrument(ctx["instrument"], DOC)     # the same questions and class map as every held-out file
    return ctx


def local_post(ctx: dict, workers: int):
    """heldout_eval's post(body) -> {"rows": [...]}, served in-process: jev_judge per record, in order."""
    def post(body: dict) -> dict:
        if err := check(body["records"], ctx):
            raise SystemExit(err)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return {"rows": list(pool.map(lambda r: jj.judge(r, ctx), body["records"]))}
    return post


def one_file(set_: str, tag: str, ctx: dict, judge: str, workers: int, src: Path = SRC, out: Path = OUT) -> str:
    source = src / f"heldout-{set_}-{tag}.jsonl"
    target = out / judge / source.name
    if not source.is_file():
        return f"missing source {source.name}"
    if target.is_file():
        return f"skip {target.name} (done)"
    prompts = {p["prompt_id"]: p for p in he.heldout_prompts(SPLITS[set_])}
    src_rows = [json.loads(x) for x in source.read_text(encoding="utf-8").splitlines() if x.strip()]
    t0, started = time.monotonic(), datetime.now(timezone.utc).isoformat()
    rows = he.rejudge(src_rows, prompts, local_post(ctx, workers), f"{set_}-{tag}")
    judged = [r for r in rows if r["state"] != "truncated"]
    failed = sum(r["state"] != "ok" for r in judged)
    meta = {"tag": f"{set_}-{tag}", "panel_judge": judge, "rejudged_from": str(source), "source_sha": sha16(source),
            "source_meta": json.loads(source.with_suffix(".meta.json").read_text(encoding="utf-8")),
            "code_commit": git_sha(paths.ROOT), "split": str(SPLITS[set_]), "judge_url": None,
            "judge_instrument": ctx["instrument"], "workers": workers, "failed": failed,
            "started": started, "seconds": round(time.monotonic() - t0)}
    target.parent.mkdir(parents=True, exist_ok=True)
    keep = target if failed <= MAX_FAILED * len(judged) else target.with_name(target.name + ".partial")
    keep.with_name(keep.name.replace(".jsonl", ".meta.json")).write_text(json.dumps(meta, indent=2) + "\n",
                                                                          encoding="utf-8")
    keep.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    scored = [r["reward"] for r in rows if r["reward"] is not None]
    msg = (f"{keep.name}: {len(rows)} answers, {len(scored)} scored, failed {failed}, truncated "
           f"{len(rows) - len(judged)}, mean {st.mean(scored) if scored else float('nan'):.4f}, {meta['seconds']} s")
    if keep != target:
        raise SystemExit(f"{msg}: more than {MAX_FAILED:.0%} failed, kept aside; stopping")
    return msg


def selftest() -> None:
    """A stub backend on 6 stored answers (one truncated): the records sent are heldout_eval's, the truncated answer
    is not judged, the file is read by compare_baselines.held, a second call skips it, failures stop the run."""
    sys.path.insert(0, str(HERE.parent / "sft"))
    import compare_baselines as cb
    sent = []

    def stub(d, ctx):
        sent.append(d["id"])
        return {"yes": 0.8, "no": 0.1, "na": 0.1}, {}
    jj.BACKENDS["stub"] = stub
    JUDGES["stub"] = {"backend": "stub", "base_url": "none", "model": "stub"}
    rows = [json.loads(x) for x in (SRC / "heldout-scen-base-521b40b3.jsonl").read_text().splitlines()]
    pick = rows[:5] + [r for r in rows if r["state"] == "truncated"][:1]
    assert pick[-1]["state"] == "truncated"
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp) / "src", Path(tmp) / "out"
        src.mkdir()
        (src / "heldout-scen-t.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pick))
        (src / "heldout-scen-t.meta.json").write_text("{}")
        ctx = make_ctx("stub", client=object())
        print(one_file("scen", "t", ctx, "stub", 2, src, out))
        got = [json.loads(x) for x in (out / "stub" / "heldout-scen-t.jsonl").read_text().splitlines()]
        assert [r["prompt_id"] for r in got] == [r["prompt_id"] for r in pick]
        assert got[-1]["state"] == "truncated" and got[-1]["reward"] is None
        assert all(r["state"] == "ok" and r["reward"] is not None for r in got[:5])
        assert [r["content"] for r in got] == [r["content"] for r in pick]      # the answers sent unchanged
        prompts = {p["prompt_id"]: p for p in he.heldout_prompts(SPLITS["scen"])}
        recs = [he.d3_trl.make_record("x", i, prompts[r["prompt_id"]]["prompt"], r["prompt_id"], r["class"],
                                      r["content"]) for i, r in enumerate(pick[:5])]
        assert len(sent) == sum(len(jj.decisions(r, ctx)) for r in recs)     # every question of the 5, none of #6
        assert cb.held("scen", "t", out / "stub") is not None
        assert one_file("scen", "t", ctx, "stub", 2, src, out).startswith("skip")
        jj.BACKENDS["stub"] = lambda d, ctx: (_ for _ in ()).throw(RuntimeError("down"))
        (src / "heldout-scen-u.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pick))
        (src / "heldout-scen-u.meta.json").write_text("{}")
        try:
            one_file("scen", "u", ctx, "stub", 2, src, out)
            raise AssertionError("failures did not stop the run")
        except SystemExit as exc:
            assert "kept aside" in str(exc) and (out / "stub" / "heldout-scen-u.jsonl.partial").is_file()
    print("selftest ok: heldout_eval's records sent unchanged, truncated not judged, read by compare_baselines, "
          "done files skipped, failures kept aside and stop the run")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", choices=sorted(JUDGES))
    ap.add_argument("--tags", nargs="+", default=TAGS)
    ap.add_argument("--sets", nargs="+", choices=sorted(SPLITS), default=sorted(SPLITS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not args.judge:
        raise SystemExit("--judge names the panel judge")
    ctx = make_ctx(args.judge)
    if JUDGES[args.judge]["backend"] == "clef":
        args.workers = 1          # one GPU, in-process; an answer's decisions are batched inside
    print(f"panel judge {args.judge}: {ctx['instrument']['model_requested']} ({ctx['instrument']['backend']}), "
          f"{len(args.tags)} tags × {len(args.sets)} sets, {args.workers} at a time")
    for tag in args.tags:
        for s in args.sets:
            print(f"[{datetime.now(timezone.utc):%H:%M:%S}] " + one_file(s, tag, ctx, args.judge, args.workers),
                  flush=True)


if __name__ == "__main__":
    main()
