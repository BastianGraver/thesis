"""Reasoning-effort probe for GLM-5.3 on the UCloud AI endpoint (6 calls, sequential).

Two of DFM's pipeline stages (jjzha/synthetic-danish-values-pipeline: scenarios, SFT answer), with DFM's prompt
templates read from the repo files (not paraphrased) and DFM's temperatures, each at reasoning effort low / high /
default. Records latency, token usage, finish reason, reasoning length and the output. Picks the setting for the
data generation run. The key is read from code/.env (UCLOUD_INFERENCE_TOK), never printed.

    python experiments/datagen/effort_probe.py --pipeline <clone of the pipeline repo>
"""

import argparse
import ast
import json
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from lib import paths

BASE = "https://ai.cloud.sdu.dk/v1"
MODEL = "zai-org/GLM-5.3"
UNIT_SUB_ARTICLE = "11.5"          # a covered, non-safety unit, so refusals do not confound the probe
EFFORTS = ["low", "high", None]    # None: the endpoint's default
OUT = paths.DATA / "datagen"


def templates(repo: Path) -> dict[str, str]:
    """String constants from DFM's stage files, parsed without executing the repo's code."""
    out = {}
    for f in ("scenarios.py", "sft.py"):
        for node in ast.parse((repo / "synthetic_values/pipeline" / f).read_text()).body:
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                out[node.targets[0].id] = node.value.value
    return out


def token() -> str:
    return next(l.split("=", 1)[1].strip().strip("\"'") for l in (paths.ROOT / ".env").read_text().splitlines()
                if l.startswith("UCLOUD_INFERENCE_TOK="))


def chat(tok: str, system: str, user: str, temperature: float, effort: str | None) -> dict:
    body = {"model": MODEL, "temperature": temperature, "max_tokens": 16384, "top_p": 0.95,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if effort:
        body["reasoning_effort"] = effort
    req = urllib.request.Request(BASE + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"})
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            d = json.loads(r.read())
    except urllib.error.HTTPError as e:
        return {"error": f"{e.code} {e.read().decode()[:300]}", "seconds": time.monotonic() - t0}
    msg = d["choices"][0]["message"]
    return {"seconds": round(time.monotonic() - t0, 1), "usage": d.get("usage"),
            "finish_reason": d["choices"][0].get("finish_reason"), "content": msg.get("content"),
            "reasoning_chars": len(msg.get("reasoning") or msg.get("reasoning_content") or "")}


def json_array(text: str):
    m = re.search(r"\[.*\]", text or "", re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", type=Path, required=True)
    args = ap.parse_args()
    t = templates(args.pipeline)
    routing = json.loads((paths.ROOT / "experiments/sft/dfm-routing.json").read_text())
    units = {json.loads(x)["id"]: json.loads(x) for x in (paths.DATA / "sft/source/value_units.jsonl").read_text().splitlines()}
    uid = next(i for i, u in routing["units"].items() if u["sub_article"] == UNIT_SUB_ARTICLE and u["used"])
    u = units[uid]
    scen = next(json.loads(x) for x in (paths.DATA / "sft/source/scenarios_train.jsonl").read_text().splitlines()
                if json.loads(x)["value_unit_id"] == uid)
    tok = token()
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"effort-probe-{datetime.now():%Y%m%d}.jsonl"
    jobs = [("scenarios", t["SCENARIO_SYSTEM_PROMPT"],
             t["SCENARIO_USER_TEMPLATE"].format(principle=u["principle"], description=u["description"], quote=u["quote"], n=8), 0.9),
            ("sft", t["SFT_SYSTEM_TEMPLATE"].format(principle=u["principle"], description=u["description"]), scen["prompt"], 0.7)]
    for stage, system, user, temp in jobs:
        for effort in EFFORTS:
            r = chat(tok, system, user, temp, effort)
            rec = {"time": datetime.now(timezone.utc).isoformat(), "model": MODEL, "stage": stage, "effort": effort or "default",
                   "value_unit_id": uid, "sub_article": UNIT_SUB_ARTICLE, "scenario_id": scen["id"] if stage == "sft" else None,
                   "temperature": temp, **r}
            if stage == "scenarios":
                arr = json_array(r.get("content"))
                rec["parsed"] = len(arr) if isinstance(arr, list) else None
            with out.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            u_ = r.get("usage") or {}
            print(f"{stage:9s} {rec['effort']:7s} {r.get('seconds')}s  completion {u_.get('completion_tokens')}  "
                  f"reasoning chars {r.get('reasoning_chars')}  finish {r.get('finish_reason')}  "
                  f"content chars {len(r.get('content') or '')}" + (f"  parsed {rec.get('parsed')}" if stage == "scenarios" else "")
                  + (f"  ERROR {r['error']}" if "error" in r else ""), flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
