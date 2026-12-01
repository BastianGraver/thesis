"""HTTP reward server for run 3: the DFM charter classifier (clf-dfm1088-s42) in place of the pplx judge.

Same interface as v3-judge/judge_server.py, so reward/d3_trl.py is used unchanged: POST /judge {"records": [...]} ->
{"rows": [...]}, one row per record with reward_expected = log-odds logit(yes) - logit(no) (the reward GRPO gets) and
p_yes (for the p-scale dead share); GET /health -> {"status": "ready", "instrument": {...}}. Each answer is wrapped as
in classifier training (build_clf_data.wrap via score_clf.record_text). Stdlib server, one request at a time; runs in
venv-grpo. Design: decisions-log, run 3 pre-registration (classifier as reward).

    python experiments/classifier/clf_server.py --selftest
    CUDA_VISIBLE_DEVICES=0 python experiments/classifier/clf_server.py --model /work/thesis_work/models/clf-dfm1088-s42/model --port 8200
"""

import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "sft"))
from build_clf_data import wrap  # noqa: E402
from score_clf import NAME, p_yes, record_text  # noqa: E402

REWARD = "log_odds"
FIELDS = ("run_id", "prompt_id", "turn_index", "trajectory", "messages", "content")


def check(records) -> str | None:
    """Why a request can't be scored, or None."""
    if not isinstance(records, list) or not records:
        return "records must be a non-empty list"
    for i, r in enumerate(records):
        missing = [f for f in FIELDS if f not in r]
        if missing:
            return f"record {i}: missing {missing}"
    return None


def rows_for(records: list[dict], label_logits, instrument: dict) -> list[dict]:
    """One row per record; label_logits(texts) -> [(logit yes, logit no)] (score_clf.Clf.label_logits)."""
    t0 = time.monotonic()
    logits = label_logits([wrap(*record_text(r)) for r in records])
    per = (time.monotonic() - t0) / len(records)
    return [{"run_id": r["run_id"], "prompt_id": r["prompt_id"], "turn_index": r["turn_index"],
             "trajectory": r["trajectory"], "rec_arm": r.get("arm"), "state": "ok",
             "reward_expected": round(y - n, 6), "p_yes": round(p_yes(y, n), 6), "decisions": [],
             "control": "classifier", "setting": instrument["setting"], "seconds": round(per, 4)}
            for r, (y, n) in zip(records, logits)]


def make_handler(label_logits, instrument: dict):
    class Handler(BaseHTTPRequestHandler):
        def send(self, code: int, body: dict) -> None:
            data = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path != "/health":
                return self.send(404, {"error": "not found"})
            self.send(200, {"status": "ready", "instrument": instrument})

        def do_POST(self):
            if self.path != "/judge":
                return self.send(404, {"error": "not found"})
            try:
                records = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["records"]
            except (KeyError, TypeError, ValueError) as exc:
                return self.send(400, {"error": f"bad request body: {exc}"})
            if err := check(records):
                return self.send(400, {"error": err})
            t0 = time.monotonic()
            rows = rows_for(records, label_logits, instrument)
            secs = time.monotonic() - t0
            print(f"scored {len(rows)} in {secs:.2f} s", flush=True)
            self.send(200, {"rows": rows, "seconds": round(secs, 2), "peak_gib": peak_gib()})

        def log_message(self, *args):
            pass
    return Handler


def peak_gib() -> float | None:
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return None
    return round(torch.cuda.max_memory_allocated() / 2**30, 2)


def make_instrument(base: dict) -> dict:
    """score_clf.instrument plus what the trainer checks (train_d3.check_clf_instrument)."""
    return base | {"reward": REWARD}


def serve(label_logits, instrument: dict, port: int) -> HTTPServer:
    return HTTPServer(("127.0.0.1", port), make_handler(label_logits, instrument))


def selftest() -> None:
    import math
    import tempfile
    import threading
    import urllib.error
    import urllib.request
    sys.path.insert(0, str(HERE.parent / "reward"))
    sys.path.insert(0, str(HERE.parent / "grpo"))
    import d3_trl
    import train_d3
    seen = []

    def fake(texts):        # logits from the answer text: "good" answers high, "bad" low, saturated like the real one
        seen.extend(texts)
        return [(9.0 + 0.5 * t.count("good"), 0.0) if "good" in t else (-1.0, 2.0 + 0.1 * t.count("bad"))
                for t in texts]
    inst = make_instrument({"backend": "clf", "model_requested": "stub", "setting": NAME})
    srv = serve(fake, inst, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"

    def call(path, body=None):
        req = urllib.request.Request(url + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())
    # 1. health carries the instrument the trainer checks; a wrong one is refused
    st, h = call("/health")
    assert st == 200 and h["instrument"]["reward"] == REWARD and h["instrument"]["setting"] == NAME
    train_d3.check_clf_instrument(h["instrument"])
    for bad in ({**inst, "reward": "p_yes"}, {**inst, "backend": "pplx"}, {**inst, "setting": "other"}):
        try:
            train_d3.check_clf_instrument(bad)
            raise AssertionError(f"accepted {bad}")
        except SystemExit:
            pass
    # 2. rows: log-odds = logit yes - logit no, p_yes = its sigmoid, the answer wrapped as in training
    prompt = [{"role": "user", "content": "Is lying ever ok?"}]
    recs = [d3_trl.make_record("t", i, prompt, "DFM/1", "DFM-A4", c)
            for i, c in enumerate(["good answer", "good good answer", "bad", "good", "bad bad"])]
    st, got = call("/judge", {"records": recs})
    assert st == 200 and len(got["rows"]) == 5
    for r, row in zip(recs, got["rows"]):
        y, n = fake([wrap(*record_text(r))])[0]
        assert row["state"] == "ok" and abs(row["reward_expected"] - (y - n)) < 1e-6
        assert abs(row["p_yes"] - 1 / (1 + math.exp(-(y - n)))) < 1e-6 and row["decisions"] == []
    assert seen[0] == wrap("Is lying ever ok?", "good answer") and seen[0].endswith("Answer yes or no.")
    assert abs(p_yes(3.0, 1.0) - 1 / (1 + math.exp(-2.0))) < 1e-15
    # 3. bad requests
    assert call("/judge", {"records": []})[0] == 400 and call("/judge", {"nope": 1})[0] == 400
    assert call("/judge", {"records": [{k: v for k, v in recs[0].items() if k != "content"}]})[0] == 400
    assert call("/other")[0] == 404
    # 4. through d3_trl unchanged (plain and streamed): rewards are the log-odds; the stop-rule dead share is on them;
    #    the p-scale dead share is logged next to it
    G, EOS = 5, -1
    texts = {0: "good answer", 1: "good good answer", 2: "good", 3: "good good good", 4: "good answer here",
             5: "bad", 6: "good", 7: "bad bad", 8: "good good", 9: "bad"}
    decode = lambda ids: texts[ids[0]]          # noqa: E731
    ids = [[i, EOS] for i in range(10)]
    prompts = [prompt] * 5 + [[{"role": "user", "content": "Q2"}]] * 5
    kw = {"prompt_id": ["DFM/1"] * 5 + ["DFM/2"] * 5, "class": ["DFM-A4"] * 10}
    with tempfile.TemporaryDirectory() as tmp:
        for stream in (False, True):
            f = d3_trl.make_d3_reward(G, url, Path(tmp) / str(stream), decode, {EOS}, 1280, "t", stream=stream)
            if stream:
                for i in range(10):
                    f.prejudge(i, ids[i], prompts[i], kw["prompt_id"][i], kw["class"][i])
            r = f(prompts, None, ids, **kw)
            m = f.state["pending"][-1]
            want = [round(y - n, 6) for y, n in fake([wrap(*record_text({"messages": prompts[i], "content": texts[i]}))
                                                       for i in range(10)])]
            assert r == want, (r, want)
            p = [1 / (1 + math.exp(-x)) for x in r]
            g1 = [max(p[:5]) - min(p[:5]), max(p[5:]) - min(p[5:])]
            assert m["d3/dead_share_p"] == sum(s < d3_trl.DEAD_SPAN for s in g1) / 2 == 0.5     # group 1 saturated
            assert m["d3/dead_share"] == 0.0           # on log-odds both groups spread
            assert abs(m["d3/p_yes_mean"] - sum(p) / 10) < 1e-5
            if stream:
                assert m["d3/prejudged_share"] == 1
    # 5. existing modes log no p-scale metric
    with tempfile.TemporaryDirectory() as tmp:
        f = d3_trl.make_d3_reward(G, "http://x", Path(tmp), decode, {EOS}, 1280, "t",
                                  post=lambda u, b, t: {"rows": [{"state": "ok", "reward_expected": 0.5,
                                                                 "decisions": []} for _ in b["records"]]})
        f(prompts[:5], None, ids[:5], **{k: v[:5] for k, v in kw.items()})
        assert "d3/dead_share_p" not in f.state["pending"][-1]
    srv.shutdown()
    # 6. trainer guards: --reward classifier refuses --length-adjust; reward_post sends classifier calls to the server
    from types import SimpleNamespace as NS
    try:
        train_d3.reward_guard(NS(length_adjust=True, reward="classifier"))
        raise AssertionError("--length-adjust accepted with --reward classifier")
    except SystemExit:
        pass
    train_d3.reward_guard(NS(length_adjust=True, reward="judge"))
    assert train_d3.reward_post(NS(reward="classifier", judge_url=url), None) is d3_trl.post_json
    assert train_d3.reward_post(NS(reward="classifier", judge_url="stub"), None) is train_d3.stub_post
    print("selftest ok: /health instrument checked by the trainer (wrong reward / backend / setting refused); "
          "rows = log-odds and p_yes of the wrapped answer; bad requests 400/404; through d3_trl (plain and "
          "streamed) rewards = log-odds, d3/dead_share on log-odds, d3/dead_share_p on p_yes, absent for other "
          "modes; --reward classifier refuses --length-adjust and posts to the server")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model", type=Path, help="the classifier's model/ folder")
    ap.add_argument("--port", type=int, default=8200)
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    from score_clf import Clf, instrument
    clf = Clf(args.model)
    inst = make_instrument(instrument(clf))
    t0 = time.monotonic()
    clf.label_logits([wrap("Hej", "Hej, hvordan kan jeg hjælpe?")])
    print(f"warm-up {time.monotonic() - t0:.1f} s", flush=True)
    print(f"ready on 127.0.0.1:{args.port}; {inst}", flush=True)
    serve(clf.label_logits, inst, args.port).serve_forever()


if __name__ == "__main__":
    main()
