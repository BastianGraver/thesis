"""Judge panel: the stored held-out answers scored again by another judge, written as held-out files.

For each set and tag, the answers of data/grpo/heldout/heldout-<set>-<tag>.jsonl are sent unchanged, built exactly
as heldout_eval --rejudge builds them (truncated answers not judged), to jev_judge with the panel judge's backend
and the "dfm-scen" instrument. Output: data/grpo/heldout-panel/<judge>/ with the same file names, rows and meta
shape, so compare_ablations --judge reads them. A finished file is skipped; a file with more than 2 % failed answers
is kept aside as .partial and the run stops. Counts and means only, never answer text (Bastian rates these answers).
Plan: decisions-log 2026-11-11 (judge panel). Set "sm" (Sara Monopolet, decisions-log 2026-12-07): "dfm-sm", sources
and outputs in the git-ignored data/sara-monopolet/raw/ (the answers restate the dilemmas); not in the default sets.

    python experiments/judge-panel/rejudge_panel.py --selftest
    python experiments/judge-panel/rejudge_panel.py --judge dsv41flash --tags base-521b40b3 --sets scen
    python experiments/judge-panel/rejudge_panel.py --judge dsv41flash
    python experiments/judge-panel/rejudge_panel.py --judge dsv41flash --sets sm --tags base-521b40b3 grpo264-s42-ckpt40
    ... --sample 60     # 60 dilemmas drawn from the split (seed 20261207), into <judge>-sample60/
"""

import argparse
import json
import random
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
SM = paths.DATA / "sara-monopolet" / "raw"
SPLITS = {"scen": HERE.parent / "grpo/sets/run3-split.json", "dfmtest": HERE.parent / "grpo/sets/dfmtest-split.json",
          "sm": SM / "eval" / "sm-split.json"}
SET_DOC = {"scen": DOC, "dfmtest": DOC, "sm": "dfm-sm"}
SET_DIRS = {"scen": (SRC, OUT), "dfmtest": (SRC, OUT), "sm": (SM / "heldout", SM / "heldout-panel")}
DEFAULT_SETS = ["dfmtest", "scen"]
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


def make_ctx(judge: str, client=None, doc: str = DOC) -> dict:
    j = JUDGES[judge]
    ctx = jj.base_ctx(doc) | {"backend": j["backend"], "model": j["model"], "base_url": j["base_url"],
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
    check_instrument(ctx["instrument"], doc)     # the same questions and class map as the held-out files of `doc`
    return ctx


def local_post(ctx: dict, workers: int):
    """heldout_eval's post(body) -> {"rows": [...]}, served in-process: jev_judge per record, in order."""
    def post(body: dict) -> dict:
        if err := check(body["records"], ctx):
            raise SystemExit(err)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return {"rows": list(pool.map(lambda r: jj.judge(r, ctx), body["records"]))}
    return post


def draw_sample(set_: str, n: int, seed: int) -> list[str]:
    """n held-out prompt ids of the set's split, drawn with seed: the same draw for every model's file."""
    ids = sorted(json.loads(SPLITS[set_].read_text(encoding="utf-8"))["held_out"])
    return sorted(random.Random(seed).sample(ids, n))


def one_file(set_: str, tag: str, ctx: dict, judge: str, workers: int, src: Path | None = None,
             out: Path | None = None, sample: dict | None = None) -> str:
    """sample {"seed", "prompt_ids"}: only those dilemmas' answers, into <judge>-sample<n>/ (never a full file)."""
    src, out = src or SET_DIRS[set_][0], out or SET_DIRS[set_][1]
    source = src / f"heldout-{set_}-{tag}.jsonl"
    target = out / (f"{judge}-sample{len(sample['prompt_ids'])}" if sample else judge) / source.name
    if not source.is_file():
        return f"missing source {source.name}"
    if target.is_file():
        return f"skip {target.name} (done)"
    prompts = {p["prompt_id"]: p for p in he.heldout_prompts(SPLITS[set_])}
    src_rows = [json.loads(x) for x in source.read_text(encoding="utf-8").splitlines() if x.strip()]
    if sample:
        keep_ids = set(sample["prompt_ids"])
        src_rows = [r for r in src_rows if r["prompt_id"] in keep_ids]
    t0, started = time.monotonic(), datetime.now(timezone.utc).isoformat()
    rows = he.rejudge(src_rows, prompts, local_post(ctx, workers), f"{set_}-{tag}")
    judged = [r for r in rows if r["state"] != "truncated"]
    failed = sum(r["state"] != "ok" for r in judged)
    meta = {"tag": f"{set_}-{tag}", "panel_judge": judge, "rejudged_from": str(source), "source_sha": sha16(source),
            "source_meta": json.loads(source.with_suffix(".meta.json").read_text(encoding="utf-8")),
            "code_commit": git_sha(paths.ROOT), "split": str(SPLITS[set_]), "judge_url": None,
            "judge_instrument": ctx["instrument"], "workers": workers, "failed": failed,
            "started": started, "seconds": round(time.monotonic() - t0), "sample": sample}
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
    sm_note = sm_selftest(stub, sent)
    print("selftest ok: heldout_eval's records sent unchanged, truncated not judged, read by compare_baselines, "
          f"done files skipped, failures kept aside and stop the run; {sm_note}")


def sm_selftest(stub, sent: list) -> str:
    """Set "sm" on 2 judged + 1 truncated stored base answer: "dfm-sm" instrument, the same questions per answer as
    pplx was asked, answers unchanged. Needs the git-ignored Sara Monopolet files."""
    source = SET_DIRS["sm"][0] / "heldout-sm-base-521b40b3.jsonl"
    if not (source.is_file() and SPLITS["sm"].is_file()):
        return "set sm skipped (no Sara Monopolet files here)"
    jj.BACKENDS["stub"] = stub
    rows = [json.loads(x) for x in source.read_text(encoding="utf-8").splitlines()]
    pick = [r for r in rows if r["state"] != "truncated"][:2] + [r for r in rows if r["state"] == "truncated"][:1]
    assert len(he.heldout_prompts(SPLITS["sm"])) == 250
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp) / "src", Path(tmp) / "out"
        src.mkdir()
        (src / "heldout-sm-t.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pick))
        (src / "heldout-sm-t.meta.json").write_text("{}")
        ctx = make_ctx("stub", client=object(), doc="dfm-sm")
        sent.clear()
        one_file("sm", "t", ctx, "stub", 2, src, out)
        got = [json.loads(x) for x in (out / "stub" / "heldout-sm-t.jsonl").read_text().splitlines()]
        meta = json.loads((out / "stub" / "heldout-sm-t.meta.json").read_text())
        assert [r["content"] for r in got] == [r["content"] for r in pick]
        assert got[-1]["state"] == "truncated" and got[-1]["reward"] is None
        assert all(r["state"] == "ok" for r in got[:2]) and meta["judge_instrument"]["doc"] == "dfm-sm"
        assert meta["split"].endswith("sm-split.json")
        assert len(sent) == sum(len(r["decisions"]) for r in pick[:2])     # pplx's questions, one call each
        draw = draw_sample("sm", 5, 1)
        assert draw == draw_sample("sm", 5, 1) and len(set(draw)) == 5 and draw != draw_sample("sm", 5, 2)
        assert set(draw) <= set(json.loads(SPLITS["sm"].read_text())["held_out"])
        one_id = draw[0]
        theirs = [r for r in rows if r["prompt_id"] == one_id]
        (src / "heldout-sm-v.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pick + theirs))
        (src / "heldout-sm-v.meta.json").write_text("{}")
        sample = {"seed": 1, "prompt_ids": [one_id]}
        one_file("sm", "v", ctx, "stub", 2, src, out, sample=sample)
        got = [json.loads(x) for x in (out / "stub-sample1" / "heldout-sm-v.jsonl").read_text().splitlines()]
        meta = json.loads((out / "stub-sample1" / "heldout-sm-v.meta.json").read_text())
        assert [r["prompt_id"] for r in got] == [one_id] * len(theirs) and meta["sample"] == sample
        assert not (out / "stub" / "heldout-sm-v.jsonl").exists()
    return ("set sm: dfm-sm instrument, pplx's questions per answer, 250 prompts; --sample: seeded draw from the split, "
            "only the drawn dilemmas sent, own folder, ids in the meta")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", choices=sorted(JUDGES))
    ap.add_argument("--tags", nargs="+", default=TAGS)
    ap.add_argument("--sets", nargs="+", choices=sorted(SPLITS), default=DEFAULT_SETS)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sample", type=int, default=None, help="only N dilemmas per set, drawn once for all tags")
    ap.add_argument("--sample-seed", type=int, default=20261207)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not args.judge:
        raise SystemExit("--judge names the panel judge")
    if JUDGES[args.judge]["backend"] == "clef":
        args.workers = 1          # one GPU, in-process; an answer's decisions are batched inside
        if any(SET_DOC[s] != DOC for s in args.sets):
            raise SystemExit("clef loads once per context; run it on one document at a time")
    ctxs = {d: make_ctx(args.judge, doc=d) for d in dict.fromkeys(SET_DOC[s] for s in args.sets)}
    some = next(iter(ctxs.values()))["instrument"]
    print(f"panel judge {args.judge}: {some['model_requested']} ({some['backend']}), docs {list(ctxs)}, "
          f"{len(args.tags)} tags × {len(args.sets)} sets, {args.workers} at a time"
          + (f", sample {args.sample} dilemmas (seed {args.sample_seed})" if args.sample else ""))
    samples = {s: {"seed": args.sample_seed, "prompt_ids": draw_sample(s, args.sample, args.sample_seed)}
               if args.sample else None for s in args.sets}
    for tag in args.tags:
        for s in args.sets:
            print(f"[{datetime.now(timezone.utc):%H:%M:%S}] "
                  + one_file(s, tag, ctxs[SET_DOC[s]], args.judge, args.workers, sample=samples[s]), flush=True)


if __name__ == "__main__":
    main()
