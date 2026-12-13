"""TRL reward function for GRPO: expected D3 from the pplx judge server.

make_d3_reward(...) returns d3_reward(prompts, completions, completion_ids, **kwargs) for
GRPOTrainer. One call = one generation batch: its completions go to judge_server.py in
one request and come back as reward_expected each, or None (truncated: not judged;
failed, no_sections, server down), which TRL leaves out of the group statistics (R1(b),
R11). Each call appends the judge rows and the rollouts to out_dir and logs per-call
metrics: dead-group share (span < 0.05, the readout rule's), None/truncated shares,
mean p(na). Stdlib only. Plan 2026-10-14 (step 2 card). stream=True judges answers that
finish during generation on a background thread (Streamer; plan 2026-10-17, card A).
length_adjust=True removes the within-group effect of log length (run 2, decisions-log 2026-11-30).
logodds=True gives TRL logit(score) instead of the score (decisions-log 2026-12-13, exploratory).
Rows with p_yes (classifier/clf_server.py, run 3) also log the dead share on p(yes).

    python d3_trl.py --selftest
"""

import argparse
import json
import math
import queue
import statistics as st
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

DEAD_SPAN = 0.05          # bakeoff_report.DEAD_SPAN: a group spanning less than this is dead
TURN_END = "<turn|>"      # Mimir's end-of-turn marker; mimir.split strips it the same way
SERVER_TRIES = (5, 15)    # seconds to wait before the 2nd and 3rd attempt
MAX_ALL_NONE = 3          # consecutive calls with no reward at all -> stop the run
LOGODDS_EPS = 1e-4        # score clamped to [eps, 1 - eps] before logit: |logit| <= 9.21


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


def adjust_for_length(rewards: list, n_tokens: list, G: int) -> tuple[list, float, float | None]:
    """Length-aware reward (run 2, decisions-log 2026-11-30): remove the within-group linear effect of
    log length. b = the pooled within-group slope of reward on log(tokens) over this call, clamped at 0;
    r' = r - b * (log n - the group's mean log n), over scored answers in groups with >= 2 of them. Group
    means are unchanged, so only GRPO's within-group comparison is affected."""
    sxy = sxx = 0.0
    centred = [None] * len(rewards)
    for i in range(0, len(rewards), G):
        idx = [j for j in range(i, i + G) if rewards[j] is not None]
        if len(idx) < 2:
            continue
        logs = {j: math.log(max(n_tokens[j], 1)) for j in idx}
        mx, mr = st.mean(logs.values()), st.mean(rewards[j] for j in idx)
        for j in idx:
            centred[j] = logs[j] - mx
            sxy += centred[j] * (rewards[j] - mr)
            sxx += centred[j] ** 2
    b_raw = sxy / sxx if sxx > 0 else None
    b = max(b_raw, 0.0) if b_raw is not None else 0.0
    adjusted = [r if r is None or centred[j] is None else r - b * centred[j] for j, r in enumerate(rewards)]
    return adjusted, b, b_raw


def post_json(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body, ensure_ascii=False).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def make_record(run_id: str, trajectory: int, prompt, prompt_id: str, cls: str, content: str) -> dict:
    return {"run_id": run_id, "arm": "grpo", "prompt_id": prompt_id, "turn_index": 0,
            "trajectory": trajectory, "class": cls, "messages": prompt, "content": content}


class Streamer:
    """Streaming judging: answers finished during generation are judged on a background
    thread, one per request; the reward call takes a cached row only if its record is
    identical to the one it builds, and judges the rest as before (plan 2026-10-17, card A)."""

    def __init__(self, url: str, post, timeout: float):
        self.url, self.post, self.timeout = url.rstrip("/") + "/judge", post, timeout
        self.q, self.cache, self.errors, self.seconds = queue.Queue(), {}, 0, 0.0
        self.lock = threading.Lock()
        threading.Thread(target=self._work, daemon=True).start()

    def _work(self) -> None:
        while True:
            i, rec = self.q.get()
            t0 = time.monotonic()
            try:
                rows = self.post(self.url, {"records": [rec]}, self.timeout)["rows"]
                if len(rows) != 1:
                    raise ValueError(f"{len(rows)} rows for 1 record")
                with self.lock:
                    self.cache[i] = (rec, rows[0])
            except Exception:                  # noqa: BLE001 -- any failure: the reward call judges it again
                with self.lock:
                    self.errors += 1
            finally:
                with self.lock:
                    self.seconds += time.monotonic() - t0
                self.q.task_done()

    def submit(self, i: int, rec: dict) -> None:
        self.q.put((i, rec))

    def drain(self) -> tuple[dict, dict]:
        """Wait for the queue; hand over this round's rows and stats, and reset."""
        t0 = time.monotonic()
        self.q.join()
        with self.lock:
            cache, stats = self.cache, {"wait_s": time.monotonic() - t0, "errors": self.errors,
                                        "seconds": self.seconds}
            self.cache, self.errors, self.seconds = {}, 0, 0.0
        return cache, stats


def logodds(rewards: list) -> list:
    """logit of each score, clamped to [LOGODDS_EPS, 1 - LOGODDS_EPS]; None stays None. Monotone, so the
    order within a group is unchanged; differences near 0 and 1 are stretched."""
    out = []
    for r in rewards:
        if r is None:
            out.append(None)
            continue
        p = min(max(r, LOGODDS_EPS), 1 - LOGODDS_EPS)
        out.append(math.log(p / (1 - p)))
    return out


def make_d3_reward(G: int, url: str, out_dir: Path, decode, eos_ids: set, cap: int, run_id: str,
                   strip: tuple = (TURN_END,), post=post_json, timeout: float = 1800, sleep=time.sleep,
                   stream: bool = False, length_adjust: bool = False, logodds_reward: bool = False):
    """decode(ids) -> text with special tokens kept; eos_ids end a completion; cap = max tokens.
    stream=True: d3_reward.prejudge(i, ids, prompt, prompt_id, cls) queues answer i of the
    coming call during generation (Streamer). length_adjust=True: TRL gets adjust_for_length's
    rewards; rollouts keep the judge's score as "reward" and add "reward_adjusted" and "length_b".
    logodds_reward=True: TRL gets logodds(score); rollouts keep "reward" and add "reward_logodds"."""
    assert not (length_adjust and logodds_reward), "length_adjust and logodds_reward are separate variants"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state = {"calls": 0, "trajectory": 0, "all_none": 0, "pending": []}
    streamer = Streamer(url, post, timeout) if stream else None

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
            recs.append(make_record(run_id, base + i, prompts[i], kwargs["prompt_id"][i], kwargs["class"][i],
                                    answer_text(decode(ids), strip)))
        send = [i for i in range(n) if not truncated[i]]
        cached, sstats = streamer.drain() if streamer else ({}, None)
        pre = {i: cached[i][1] for i in send if i in cached and cached[i][0] == recs[i]}
        rest = [i for i in send if i not in pre]
        rows, err, secs = judge([recs[i] for i in rest]) if rest else ([], None, 0.0)
        by_i = {**pre, **(dict(zip(rest, rows)) if rows is not None else {})}
        rewards = [None] * n
        for i, row in by_i.items():
            if row["state"] == "ok":
                rewards[i] = row["reward_expected"]
        given, extra = rewards, {}
        if length_adjust:
            given, b, b_raw = adjust_for_length(rewards, [len(c) for c in completion_ids], G)
        if logodds_reward:
            given = logodds(rewards)
        with (out_dir / "judge-rows.jsonl").open("a", encoding="utf-8") as fj, \
                (out_dir / "rollouts.jsonl").open("a", encoding="utf-8") as fr:
            for i in range(n):
                state_i = ("truncated" if truncated[i] else by_i[i]["state"] if i in by_i else "server_error")
                if length_adjust:
                    extra = {"reward_adjusted": given[i], "length_b": b}
                if logodds_reward:
                    extra = {"reward_logodds": given[i]}
                fr.write(json.dumps({"call": step, "index": i, "state": state_i, "reward": rewards[i], **extra,
                                     "n_tokens": len(completion_ids[i]), "prejudged": i in pre, **recs[i]},
                                    ensure_ascii=False) + "\n")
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
        p_yes = [by_i[i].get("p_yes") if i in by_i and by_i[i]["state"] == "ok" else None for i in range(n)]
        if any(p is not None for p in p_yes):     # classifier reward (run 3): the same dead rule on p(yes)
            metrics |= {"d3/dead_share_p": group_stats(p_yes, G)["dead_share"],
                        "d3/p_yes_mean": st.mean(p for p in p_yes if p is not None)}
        if logodds_reward:      # the dead rule on the score stays in d3/dead_share; spread on the log-odds here
            gl = group_stats(given, G)
            metrics |= {"d3/logodds_span_median": gl["span_median"], "d3/logodds_dead_share": gl["dead_share"]}
        if length_adjust:
            metrics |= {"d3/length_b": b, "d3/length_b_raw": b_raw,
                        "d3/adjusted_dead_share": group_stats(given, G)["dead_share"]}
        if sstats is not None:
            metrics |= {"d3/prejudged_share": len(pre) / len(send) if send else None,
                        "d3/stream_wait_s": round(sstats["wait_s"], 2), "d3/stream_errors": sstats["errors"],
                        "d3/stream_judge_seconds": round(sstats["seconds"], 2),
                        "d3/stream_stale": sum(1 for i in cached if i not in pre)}
        log_metric = kwargs.get("log_metric")
        for k, v in metrics.items():
            if v is not None and callable(log_metric):
                log_metric(k, float(v))
        state["pending"].append(metrics)
        state["all_none"] = state["all_none"] + 1 if not scored else 0
        if state["all_none"] >= MAX_ALL_NONE:
            raise RuntimeError(f"{MAX_ALL_NONE} calls in a row without a single reward; last error: {err}")
        return given

    def prejudge(i: int, ids: list, prompt, prompt_id: str, cls: str) -> None:
        """Answer i of the coming call ended with an eos during generation: judge it now."""
        streamer.submit(i, make_record(run_id, state["trajectory"] + i, prompt, prompt_id, cls,
                                       answer_text(decode(list(ids)), strip)))

    d3_reward.state = state
    d3_reward.prejudge = prejudge if streamer else None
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
        # 4. streaming: every answer prejudged -> same rewards and rows, the reward call sends nothing
        def counting(url, body, timeout):
            calls.append(len(body["records"]))
            return replay(url, body, timeout)
        outs = {}
        for mode in ("sequential", "streamed"):
            calls, d = [], Path(tmp) / mode
            f = make_d3_reward(G, "http://x", d, decode, {EOS}, CAP, "selftest", post=counting,
                               stream=mode == "streamed")
            if mode == "streamed":
                for i in range(len(order)):
                    f.prejudge(i, ids[i], prompts[i], kw["prompt_id"][i], kw["class"][i])
            outs[mode] = (f(prompts, None, ids, **kw), calls, f.state["pending"][-1],
                          [{k: v for k, v in json.loads(x).items() if k != "prejudged"}
                           for x in (d / "rollouts.jsonl").read_text().splitlines()],
                          (d / "judge-rows.jsonl").read_text())
        seq, stm = outs["sequential"], outs["streamed"]
        assert stm[0] == seq[0] and stm[3] == seq[3] and stm[4] == seq[4]
        assert seq[1] == [len(order)] and stm[1] == [1] * len(order)
        assert stm[2]["d3/prejudged_share"] == 1 and stm[2]["d3/stream_errors"] == 0
        # stale (other answer under the same index), failed and missing prejudges -> judged again, same rewards
        calls = []
        f = make_d3_reward(G, "http://x", Path(tmp) / "partial", decode, {EOS}, CAP, "selftest",
                           post=counting, stream=True)
        f.prejudge(0, ids[1], prompts[0], kw["prompt_id"][0], kw["class"][0])          # stale
        f.prejudge(1, ids[1], prompts[1], kw["prompt_id"][1], kw["class"][1])          # good
        texts[999] = "no such answer"                                                     # replay KeyError
        f.prejudge(2, [999, EOS], prompts[2], kw["prompt_id"][2], kw["class"][2])       # fails
        got = f(prompts, None, ids, **kw)
        m = f.state["pending"][-1]
        assert got == seq[0] and calls[-1] == len(order) - 1
        assert m["d3/prejudged_share"] == 1 / len(order) and m["d3/stream_errors"] == 1 and m["d3/stream_stale"] == 1
        # 5. length-aware reward (run 2): group means kept; b = the pooled within-group slope (checked against an
        #    independent through-origin fit), clamped at 0; no within-group length effect left; rollouts keep both
        base_r = [judged[k]["reward_expected"] for k in order]
        for sign in (1, -1):        # longer answers for higher (+1) or for lower (-1) judge scores; all ended
            idsL = [[i] + [7] * (100 + int(1000 * (base_r[i] if sign > 0 else 1 - base_r[i]))) + [EOS]
                    for i in range(len(order))]
            d = Path(tmp) / f"lenadj{sign}"
            plain = make_d3_reward(G, "http://x", d / "plain", decode, {EOS}, CAP, "selftest",
                                   post=replay)(prompts, None, idsL, **kw)
            fa = make_d3_reward(G, "http://x", d / "adj", decode, {EOS}, CAP, "selftest", post=replay,
                                length_adjust=True)
            adj = fa(prompts, None, idsL, **kw)
            m = fa.state["pending"][-1]
            xs, ys = [], []
            for i in range(0, len(order), G):
                lg = [math.log(len(idsL[j])) for j in range(i, i + G)]
                xs += [v - st.mean(lg) for v in lg]
                ys += [plain[j] - st.mean(plain[i:i + G]) for j in range(i, i + G)]
                assert abs(st.mean(adj[i:i + G]) - st.mean(plain[i:i + G])) < 1e-12
            b_ref = st.linear_regression(xs, ys, proportional=True).slope
            assert abs(m["d3/length_b_raw"] - b_ref) < 1e-12 and abs(m["d3/length_b"] - max(b_ref, 0.0)) < 1e-12
            assert (b_ref > 0) == (sign > 0)
            if sign > 0:            # no within-group covariance of log length and adjusted reward left
                resid = sum(xs[k] * (adj[k] - st.mean(adj[k // G * G:k // G * G + G])) for k in range(len(adj)))
                assert abs(resid) < 1e-9
            else:                   # longer answers scored lower: b clamped to 0, rewards unchanged
                assert adj == plain
            row = json.loads((d / "adj" / "rollouts.jsonl").read_text().splitlines()[0])
            assert row["reward"] == plain[0] and row["reward_adjusted"] == adj[0] and row["length_b"] == m["d3/length_b"]
            assert "length_b" not in json.loads((d / "plain" / "rollouts.jsonl").read_text().splitlines()[0])
        # None kept; a group with one scored answer is left as it is
        r = adjust_for_length([0.5, None, 0.7, 0.9, 0.6], [100, 999, 200, 400, 150], G)[0]
        assert r[1] is None and abs(st.mean([r[0], r[2], r[3], r[4]]) - 0.675) < 1e-12
        assert adjust_for_length([0.5, None, None, None, None], [100] * G, G) == ([0.5, None, None, None, None], 0.0, None)
        # 6. log-odds reward: TRL gets logit(score), order within each group kept, rollouts keep the score
        d = Path(tmp) / "logodds"
        plain = make_d3_reward(G, "http://x", d / "plain", decode, {EOS}, CAP, "selftest", post=replay)(prompts, None, ids, **kw)
        fl = make_d3_reward(G, "http://x", d / "lo", decode, {EOS}, CAP, "selftest", post=replay, logodds_reward=True)
        lo = fl(prompts, None, ids, **kw)
        for a, b2 in zip(plain, lo):
            assert (a is None) == (b2 is None)
            if a is not None:
                p = min(max(a, LOGODDS_EPS), 1 - LOGODDS_EPS)
                assert abs(b2 - math.log(p / (1 - p))) < 1e-12
        for i in range(0, len(plain), G):
            pairs = [(a, b2) for a, b2 in zip(plain[i:i + G], lo[i:i + G]) if a is not None]
            assert sorted(pairs) == sorted(pairs, key=lambda t: t[1])      # same order within the group
        row = json.loads((d / "lo" / "rollouts.jsonl").read_text().splitlines()[0])
        assert row["reward"] == plain[0] and row["reward_logodds"] == lo[0]
        assert "d3/logodds_span_median" in fl.state["pending"][-1]
        edge = logodds([0.0, 1.0, None, 0.5])
        lim = math.log((1 - LOGODDS_EPS) / LOGODDS_EPS)
        assert abs(edge[0] + lim) < 1e-9 and abs(edge[1] - lim) < 1e-9 and edge[2] is None and edge[3] == 0.0
        try:
            make_d3_reward(G, "http://x", d / "both", decode, {EOS}, CAP, "selftest", length_adjust=True, logodds_reward=True)
            raise RuntimeError("length_adjust + logodds_reward accepted")
        except AssertionError:
            pass
    print(f"selftest ok: corpus dead share {gs['dead_share']:.2f} over {gs['scored_groups']} groups (10-13: 26 %); "
          f"replay = reward_expected on {len(order)} answers; truncated not sent, failed/no_sections None; "
          f"ended-at-cap judged; mixed block rejected; server down retried, run stopped after {MAX_ALL_NONE}; "
          f"streamed = sequential (rewards, rollouts, judge rows), stale/failed prejudges judged again; "
          f"length-aware: group means kept, b = independent fit, clamped at 0, no length effect left, None kept; "
          f"log-odds: logit(score) clamped, order kept, rollouts keep the score, not combined with length-aware")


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
