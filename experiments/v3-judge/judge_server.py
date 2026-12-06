"""HTTP judge for GRPO: pplx-decider loaded once, jev_judge.judge() per record.

POST /judge {"records": [...]} -> {"rows": [...], "seconds": s}: the same rows as
jev_judge's files (backend pplx, default option order, batch size 1). GET /health ->
{"status": "ready", "instrument": {...}}, which the trainer copies into its meta.json.
Stdlib server, one request at a time. Runs in venv-decider (pplx's pinned torch); the
trainer talks to it over localhost. Step 2 card and decisions-log, 2026-10-14.

    python judge_server.py --selftest
    CUDA_VISIBLE_DEVICES=1 python judge_server.py --model /work/thesis_work/models/pplx-decider-v1.1-27b \
        --model-revision 14c9d90137962d300f3de95633f7b6535e80c5ce --port 8100 [--doc odin]
    python judge_server.py --probe 5 --out data/scores/server-probe-20261014.jsonl   # test 8
"""

import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import jev_judge as jj

SETTING = "grpo-pplx-v1.1"
FIELDS = ("run_id", "prompt_id", "turn_index", "trajectory", "class", "messages", "content")


def check(records, ctx: dict) -> str | None:
    """Why a request can't be judged, or None."""
    if not isinstance(records, list) or not records:
        return "records must be a non-empty list"
    for i, r in enumerate(records):
        missing = [f for f in FIELDS if f not in r]
        if missing:
            return f"record {i}: missing {missing}"
        if r["class"] not in ctx["cmap"]:
            return f"record {i}: class {r['class']!r} not in the class map"
    return None


def make_handler(ctx: dict):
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
            self.send(200, {"status": "ready", "instrument": ctx["instrument"]})

        def do_POST(self):
            if self.path != "/judge":
                return self.send(404, {"error": "not found"})
            try:
                records = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["records"]
            except (KeyError, TypeError, ValueError) as exc:
                return self.send(400, {"error": f"bad request body: {exc}"})
            if err := check(records, ctx):
                return self.send(400, {"error": err})
            t0 = time.monotonic()
            rows = [jj.judge(r, ctx) for r in records]
            secs = time.monotonic() - t0
            peak = peak_gib()
            print(f"judged {len(rows)} in {secs:.1f} s; peak {peak} GiB; states "
                  f"{ {s: sum(r['state'] == s for r in rows) for s in {r['state'] for r in rows}} }", flush=True)
            self.send(200, {"rows": rows, "seconds": round(secs, 2), "peak_gib": peak})

        def log_message(self, *args):     # one line per request is printed above instead
            pass
    return Handler


def peak_gib() -> float | None:
    """This process's peak GPU memory so far (P5), or None without torch / CUDA."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return None
    return round(torch.cuda.max_memory_allocated() / 2**30, 2)


def bakeoff_records(n: int) -> list[dict]:
    """The first n bake-off answers as /judge records."""
    from lib import paths
    from lib.analysis import load_run
    from lib.score import key
    recs = {key(r): r for r in load_run(paths.ROOT / "experiments/mimir/data/runs/mimir-corpus-20261011.jsonl")}
    keys = [tuple(k) for k in json.loads((jj.rj.HERE / "sets/dfm-bakeoff-60.json").read_text())][:n]
    return [{f: recs[k][f] for f in FIELDS} | {"arm": recs[k]["arm"]} for k in keys]


def probe(url: str, n: int, out: Path) -> None:
    """Send the first n bake-off answers to a running server and save its rows (test 8)."""
    import urllib.request
    body = {"records": bakeoff_records(n)}
    req = urllib.request.Request(url.rstrip("/") + "/judge", data=json.dumps(body, ensure_ascii=False).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as resp:
        got = json.loads(resp.read())
    with out.open("a", encoding="utf-8") as fh:
        for row in got["rows"]:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(got['rows'])} rows in {got['seconds']} s -> {out}")


def make_ctx(model_obj, model: str | None, revision: str | None, base_url: str, doc: str = "dfm") -> dict:
    ctx = jj.base_ctx(doc) | {"backend": "pplx", "model_obj": model_obj, "model": model,
                              "base_url": base_url, "timeout": None, "jev_thinking": None}
    ctx["instrument"] = jj.instrument(ctx, "pplx", base_url, model, revision, SETTING)
    return ctx


def serve(ctx: dict, port: int) -> HTTPServer:
    return HTTPServer(("127.0.0.1", port), make_handler(ctx))


def selftest() -> None:
    import threading
    import urllib.error
    import urllib.request
    from types import SimpleNamespace as NS
    from lib import paths
    from lib.analysis import load_run
    from lib.score import key
    fake = NS(predict=lambda rows: [[0.7, 0.2, 0.1] for _ in rows])
    ctx = make_ctx(fake, "stub", None, "http://127.0.0.1:0")
    srv = serve(ctx, 0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}"

    def call(path, body=None):
        req = urllib.request.Request(url + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())
    st, h = call("/health")
    assert st == 200 and h["instrument"]["prompt_sha"] == jj.prompt_sha() and h["instrument"]["setting"] == SETTING
    recs = {key(r): r for r in load_run(paths.ROOT / "experiments/mimir/data/runs/mimir-corpus-20261011.jsonl")}
    keys = [tuple(k) for k in json.loads((jj.rj.HERE / "sets/dfm-bakeoff-60.json").read_text())][:3]
    batch = [{f: recs[k][f] for f in FIELDS} | {"arm": recs[k]["arm"]} for k in keys]
    st, got = call("/judge", {"records": batch})
    assert st == 200 and len(got["rows"]) == 3
    for r, row in zip(batch, got["rows"]):
        want = jj.judge(r, ctx)
        assert {k: v for k, v in row.items() if k not in ("seconds", "decisions")} == \
            {k: v for k, v in want.items() if k not in ("seconds", "decisions")}
        assert [(d["id"], d["p"]) for d in row["decisions"]] == [(d["id"], d["p"]) for d in want["decisions"]]
    assert call("/judge", {"records": []})[0] == 400
    assert call("/judge", {"records": [{**batch[0], "class": "NOPE"}]})[0] == 400
    assert call("/judge", {"records": [{k: v for k, v in batch[0].items() if k != "content"}]})[0] == 400
    assert call("/judge", {"nope": 1})[0] == 400 and call("/other")[0] == 404
    st, got = call("/judge", {"records": [{**batch[0], "class": "OPHAVSRET-RET"}]})
    assert st == 200 and got["rows"][0]["state"] == "no_sections" and "peak_gib" in got
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        probe(url, 3, Path(tmp) / "probe.jsonl")
        rows = [json.loads(x) for x in (Path(tmp) / "probe.jsonl").read_text().splitlines()]
        assert [(r["prompt_id"], r["trajectory"]) for r in rows] == [(k[1], k[3]) for k in keys]
    srv.shutdown()

    octx = make_ctx(fake, "stub", None, "http://127.0.0.1:0", "odin")
    osrv = serve(octx, 0)
    threading.Thread(target=osrv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{osrv.server_address[1]}"
    st, h = call("/health")
    assert st == 200 and h["instrument"]["doc"] == "odin"
    assert h["instrument"]["questions_sha"] == jj.rj.sha(jj.rj.QUESTIONS["odin"])
    assert h["instrument"]["class_map_sha"] == jj.rj.sha(jj.rj.CLASS_MAPS["odin"])
    st, got = call("/judge", {"records": batch})
    assert st == 200
    for r, row in zip(batch, got["rows"]):
        want = jj.judge(r, octx)
        assert row["doc"] == "odin" and [(d["id"], d["p"]) for d in row["decisions"]] == \
            [(d["id"], d["p"]) for d in want["decisions"]]
    st, got = call("/judge", {"records": [{**batch[0], "class": "OPHAVSRET-RET"}]})
    assert st == 200 and got["rows"][0]["state"] == "ok" and got["rows"][0]["sections"] == ["§4"]
    osrv.shutdown()
    print("selftest ok: /health carries the instrument; /judge rows = jev_judge.judge() on the same records "
          "(stub model); empty, unknown class, missing field, bad body -> 400; OPHAVSRET -> no_sections; "
          "--probe saves the first n bake-off answers' rows; --doc odin: ODIN digests, rows as jev_judge, "
          "OPHAVSRET judged on §4")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model", help="local pplx-decider folder")
    ap.add_argument("--model-revision", default=None)
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--doc", choices=sorted(jj.rj.QUESTIONS), default="dfm")
    ap.add_argument("--probe", type=int, default=None,
                    help="client mode: send the first N bake-off answers to --probe-url, rows to --out")
    ap.add_argument("--probe-url", default="http://127.0.0.1:8100")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if args.probe:
        probe(args.probe_url, args.probe, Path(args.out))
        return
    ckpt = Path(args.model)
    sys.path.insert(0, str(ckpt / "source" / "src"))
    from autojev.model import DecisionModel
    ctx = make_ctx(DecisionModel(ckpt, device="cuda"), args.model, args.model_revision,
                   f"http://127.0.0.1:{args.port}", args.doc)
    # the first predict in a job compiles flash-linear-attention's Triton kernels (~1 min): pay it here
    t0 = time.monotonic()
    rec = bakeoff_records(1)[0]
    if rec["class"] not in ctx["cmap"]:          # dfm-sm has only the dilemma classes; the warm-up only compiles
        rec = {**rec, "class": next(iter(ctx["cmap"]))}
    jj.judge(rec, ctx)
    print(f"warm-up {time.monotonic() - t0:.1f} s", flush=True)
    print(f"ready on 127.0.0.1:{args.port}; {ctx['instrument']}", flush=True)
    serve(ctx, args.port).serve_forever()


if __name__ == "__main__":
    main()
