"""TRL reward function for GRPO: expected D3 from the pplx judge server.

make_d3_reward(...) returns d3_reward(prompts, completions, completion_ids, **kwargs) for
GRPOTrainer. One call = one generation batch: its completions go to judge_server.py in
one request and come back as reward_expected each, or None (truncated: not judged;
failed, no_sections, server down), which TRL leaves out of the group statistics (R1(b),
R11). Each call appends the judge rows and the rollouts to out_dir and logs per-call
metrics: dead-group share (span < 0.05, the readout rule's), None/truncated shares,
mean p(na). Stdlib only. Plan 2026-10-14 (step 2 card). stream=True judges answers that
finish during generation on a background thread (Streamer; plan 2026-10-17, card A).

    python d3_trl.py --selftest
"""

import argparse
import json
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


def make_d3_reward(G: int, url: str, out_dir: Path, decode, eos_ids: set, cap: int, run_id: str,
                   strip: tuple = (TURN_END,), post=post_json, timeout: float = 1800, sleep=time.sleep,
                   stream: bool = False):
    """decode(ids) -> text with special tokens kept; eos_ids end a completion; cap = max tokens.
    stream=True: d3_reward.prejudge(i, ids, prompt, prompt_id, cls) queues answer i of the
    coming call during generation (Streamer)."""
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
        with (out_dir / "judge-rows.jsonl").open("a", encoding="utf-8") as fj, \
                (out_dir / "rollouts.jsonl").open("a", encoding="utf-8") as fr:
            for i in range(n):
                state_i = ("truncated" if truncated[i] else by_i[i]["state"] if i in by_i else "server_error")
                fr.write(json.dumps({"call": step, "index": i, "state": state_i, "reward": rewards[i],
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
        return rewards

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
    print(f"selftest ok: corpus dead share {gs['dead_share']:.2f} over {gs['scored_groups']} groups (10-13: 26 %); "
          f"replay = reward_expected on {len(order)} answers; truncated not sent, failed/no_sections None; "
          f"ended-at-cap judged; mixed block rejected; server down retried, run stopped after {MAX_ALL_NONE}; "
          f"streamed = sequential (rewards, rollouts, judge rows), stale/failed prejudges judged again")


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
