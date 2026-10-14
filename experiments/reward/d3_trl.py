"""TRL reward function for GRPO: expected D3 from the pplx judge server.

make_d3_reward(...) returns d3_reward(prompts, completions, completion_ids, **kwargs) for
GRPOTrainer. One call = one generation batch: its completions go to judge_server.py in
one request and come back as reward_expected each, or None (truncated: not judged;
failed, no_sections, server down), which TRL leaves out of the group statistics (R1(b),
R11). Each call appends the judge rows and the rollouts to out_dir and logs per-call
metrics: dead-group share (span < 0.05, the readout rule's), None/truncated shares,
mean p(na). Stdlib only. Plan 2026-10-14 (step 2 card).

    python d3_trl.py --selftest
"""

import argparse
import json
import statistics as st
import time
import urllib.error
import urllib.request
from pathlib import Path

DEAD_SPAN = 0.05          # bakeoff_report.DEAD_SPAN: a group spanning less than this is dead
TURN_END = "<turn|>"      # Mimir's end-of-turn marker; mimir.split strips it the same way
SERVER_TRIES = (5, 15)    # seconds to wait before the 2nd and 3rd attempt
MAX_ALL_NONE = 3          # consecutive calls with no reward at all -> stop the run


def answer_text(text: str, strip: tuple = (TURN_END,)) -> str:
    """The decoded completion as the corpus stored `content` (no reasoning)."""
    for s in strip:
        text = text.replace(s, "")
    return text.strip()


def group_stats(rewards: list, G: int) -> dict:
    """Per-call group metrics over blocks of G; groups with < 2 scored rewards are unscorable."""
    spans = []
    for i in range(0, len(rewards), G):
        got = [x for x in rewards[i:i + G] if x is not None]
        if len(got) >= 2:
            spans.append(max(got) - min(got))
    return {"groups": len(rewards) // G, "scored_groups": len(spans),
            "dead_share": sum(s < DEAD_SPAN for s in spans) / len(spans) if spans else None,
            "span_median": st.median(spans) if spans else None}


def post_json(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body, ensure_ascii=False).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def make_d3_reward(G: int, url: str, out_dir: Path, decode, eos_ids: set, cap: int, run_id: str,
                   strip: tuple = (TURN_END,), post=post_json, timeout: float = 1800, sleep=time.sleep):
    """decode(ids) -> text with special tokens kept; eos_ids end a completion; cap = max tokens."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state = {"calls": 0, "trajectory": 0, "all_none": 0, "pending": []}

    def judge(records: list) -> tuple[list | None, str | None, float]:
        t0, err = time.monotonic(), None
        for attempt, wait in enumerate((0,) + SERVER_TRIES):
            if wait:
                sleep(wait)
            try:
                got = post(url.rstrip("/") + "/judge", {"records": records}, timeout)
                rows = got["rows"]
                if len(rows) != len(records):
                    raise ValueError(f"{len(rows)} rows for {len(records)} records")
                state["server_peak_gib"] = got.get("peak_gib")
                return rows, None, time.monotonic() - t0
            except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:
                err = f"attempt {attempt + 1}: {type(exc).__name__}: {exc}"[:300]
        return None, err, time.monotonic() - t0

    def d3_reward(prompts, completions, completion_ids, **kwargs) -> list:
        n = len(completion_ids)
        assert n % G == 0, f"{n} completions is not a multiple of G={G}"
        for i in range(0, n, G):
            assert all(p == prompts[i] for p in prompts[i:i + G]), f"block {i // G} mixes prompts"
        step, base = state["calls"], state["trajectory"]
        state["calls"] += 1
        state["trajectory"] += n
        recs, truncated = [], []
        for i in range(n):
            ids = list(completion_ids[i])
            truncated.append(len(ids) >= cap and not (ids and ids[-1] in eos_ids))
            recs.append({"run_id": run_id, "arm": "grpo", "prompt_id": kwargs["prompt_id"][i], "turn_index": 0,
                         "trajectory": base + i, "class": kwargs["class"][i], "messages": prompts[i],
                         "content": answer_text(decode(ids), strip)})
        send = [i for i in range(n) if not truncated[i]]
        rows, err, secs = judge([recs[i] for i in send]) if send else ([], None, 0.0)
        by_i = dict(zip(send, rows)) if rows is not None else {}
        rewards = [None] * n
        for i, row in by_i.items():
            if row["state"] == "ok":
                rewards[i] = row["reward_expected"]
        with (out_dir / "judge-rows.jsonl").open("a", encoding="utf-8") as fj, \
                (out_dir / "rollouts.jsonl").open("a", encoding="utf-8") as fr:
            for i in range(n):
                state_i = ("truncated" if truncated[i] else by_i[i]["state"] if i in by_i else "server_error")
                fr.write(json.dumps({"call": step, "index": i, "state": state_i, "reward": rewards[i],
                                     "n_tokens": len(completion_ids[i]), **recs[i]}, ensure_ascii=False) + "\n")
                if i in by_i:
                    fj.write(json.dumps({"call": step, "index": i, **by_i[i]}, ensure_ascii=False) + "\n")
            if err:
                fj.write(json.dumps({"call": step, "state": "server_error", "error": err}) + "\n")
        scored = [r for r in rewards if r is not None]
        p_na = [d["p"]["na"] for row in by_i.values() for d in row.get("decisions", [])]
        g = group_stats(rewards, G)
        metrics = {"d3/mean": st.mean(scored) if scored else None,
                   "d3/dead_share": g["dead_share"], "d3/span_median": g["span_median"],
                   "d3/unscorable_groups": g["groups"] - g["scored_groups"],
                   "d3/none_share": 1 - len(scored) / n, "d3/truncated_share": sum(truncated) / n,
                   "d3/no_sections_share": sum(r["state"] == "no_sections" for r in by_i.values()) / n,
                   "d3/failed_share": sum(r["state"] == "failed" for r in by_i.values()) / n,
                   "d3/server_error": int(err is not None), "d3/p_na_mean": st.mean(p_na) if p_na else None,
                   "d3/judge_seconds": round(secs, 2), "d3/judged": len(send),
                   "d3/server_peak_gib": state.get("server_peak_gib")}
        log_metric = kwargs.get("log_metric")
        for k, v in metrics.items():
            if v is not None and callable(log_metric):
                log_metric(k, float(v))
        state["pending"].append(metrics)
        state["all_none"] = state["all_none"] + 1 if not scored else 0
        if state["all_none"] >= MAX_ALL_NONE:
            raise RuntimeError(f"{MAX_ALL_NONE} calls in a row without a single reward; last error: {err}")
        return rewards

    d3_reward.state = state
    return d3_reward


def selftest() -> None:
    import sys
    import tempfile
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parent / "v3-judge"))
    from lib import paths
    from lib.analysis import load_run
    from lib.score import key
    import jev_judge as jj
    import bakeoff_report
    assert DEAD_SPAN == bakeoff_report.DEAD_SPAN
    G, EOS, CAP = 5, -1, 1280
    corpus = paths.SCORES / "jev-pplx-v1.1-corpus-20261013.jsonl"
    judged = {}
    for line in corpus.read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        judged[(d["rec_arm"], d["prompt_id"], d["turn_index"], d["trajectory"])] = d
    recs = {key(r): r for r in load_run(paths.ROOT / "experiments/mimir/data/runs/mimir-corpus-20261011.jsonl")}
    groups = {}
    for k in sorted(judged):
        groups.setdefault(k[:3], []).append(k)
    full = [ks for ks in groups.values() if len(ks) == G and all(judged[k]["state"] == "ok" for k in ks)]
    # 3. span metric over the corpus run equals the 2026-10-13 aggregate (26 % of groups span < 0.05)
    flat = [judged[k]["reward_expected"] for ks in full for k in ks]
    gs = group_stats(flat, G)
    assert round(gs["dead_share"], 2) == 0.26, gs
    # stubs: a completion id i decodes to record i's content; the server replays the 10-13 rows
    pick = full[:4]
    order = [k for ks in pick for k in ks]
    texts = {i: recs[k]["content"] for i, k in enumerate(order)}
    by_content = {}

    def replay(url, body, timeout):
        return {"rows": [by_content[r["content"]] for r in body["records"]]}
    for i, k in enumerate(order):
        by_content[texts[i]] = judged[k]
    decode = lambda ids: texts[ids[0]] + TURN_END       # noqa: E731
    prompts = [recs[k]["messages"] for k in order]
    kw = {"prompt_id": [k[1] for k in order], "class": [recs[k]["class"] for k in order]}
    ids = [[i, EOS] for i in range(len(order))]
    with tempfile.TemporaryDirectory() as tmp:
        f = make_d3_reward(G, "http://x", Path(tmp), decode, {EOS}, CAP, "selftest", post=replay)
        logged = {}
        got = f(prompts, None, ids, **kw, log_metric=lambda k, v: logged.__setitem__(k, v))
        # 1. replay identity: rewards are the 10-13 reward_expected, in order
        assert got == [judged[k]["reward_expected"] for k in order]
        assert logged["d3/none_share"] == 0 and "d3/dead_share" in logged
        lines = (Path(tmp) / "rollouts.jsonl").read_text().splitlines()
        assert len(lines) == len(order) and json.loads(lines[0])["content"] == texts[0]
        assert len((Path(tmp) / "judge-rows.jsonl").read_text().splitlines()) == len(order)
        # 2. None paths: a truncated completion is not sent; failed / no_sections -> None
        sent = []

        def mixed(url, body, timeout):
            sent.append(len(body["records"]))
            rows = [dict(by_content[r["content"]]) for r in body["records"]]
            rows[0]["state"] = "failed"
            rows[1] = {**rows[1], "state": "no_sections"}
            return {"rows": rows}
        f = make_d3_reward(G, "http://x", Path(tmp), decode, {EOS}, CAP, "selftest", post=mixed)
        ids2 = [list(x) for x in ids[:G]]
        ids2[4] = [4] + [7] * (CAP - 1)                    # at the cap, no EOS: truncated
        r = f(prompts[:G], None, ids2, **{k: v[:G] for k, v in kw.items()})
        assert sent == [4] and r[0] is None and r[1] is None and r[4] is None and None not in r[2:4]
        m = f.state["pending"][-1]
        assert m["d3/truncated_share"] == 0.2 and m["d3/no_sections_share"] == 0.2 and m["d3/failed_share"] == 0.2
        ids3 = [list(x) for x in ids[:G]]
        ids3[3] = [3] + [7] * (CAP - 2) + [EOS]           # at the cap but ended: not truncated
        f(prompts[:G], None, ids3, **{k: v[:G] for k, v in kw.items()})
        assert sent[-1] == 5
        # a misordered block trips the assertion
        try:
            f(prompts[:4] + prompts[G:G + 1], None, ids[:G], **{k: v[:G] for k, v in kw.items()})
            raise AssertionError("mixed block accepted")
        except AssertionError as e:
            assert "mixes prompts" in str(e)
        # server down: retried, rewards None, and the third such call stops the run
        waits = []

        def down(url, body, timeout):
            raise urllib.error.URLError("connection refused")
        f = make_d3_reward(G, "http://x", Path(tmp), decode, {EOS}, CAP, "selftest", post=down,
                           sleep=waits.append)
        a = {k: v[:G] for k, v in kw.items()}
        assert f(prompts[:G], None, ids[:G], **a) == [None] * G and waits == list(SERVER_TRIES)
        f(prompts[:G], None, ids[:G], **a)
        try:
            f(prompts[:G], None, ids[:G], **a)
            raise AssertionError("did not stop")
        except RuntimeError as e:
            assert "in a row" in str(e)
        assert f.state["pending"][-1]["d3/server_error"] == 1
    print(f"selftest ok: corpus dead share {gs['dead_share']:.2f} over {gs['scored_groups']} groups (10-13: 26 %); "
          f"replay = reward_expected on {len(order)} answers; truncated not sent, failed/no_sections None; "
          f"ended-at-cap judged; mixed block rejected; server down retried, run stopped after {MAX_ALL_NONE}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
