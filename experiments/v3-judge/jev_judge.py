"""Readout judge: yes / no / na probabilities per question instead of a JSON verdict.

One decision per asked question and per C2 and C3 (C1 is never scored), built from
run_judge's own pieces: the rate prompt's verdict definitions, the frozen reading
rules, the question as run_judge prints it, the conversation and the answer. The
reward is the expected D3 under those probabilities (verdicts drawn, each draw scored
by reward.score). Backends: vllm (the LLM-as-Jev recipe, arXiv 2610.02076: bracketed
ids, answer prefilled with "Best answer: [", next-token probabilities, thinking off),
pplx (pplx-decider's DecisionModel, in-process) and jev (JEV-35B's /v1/decide).

    python jev_judge.py --selftest
    python jev_judge.py --backend vllm --base-url http://localhost:8000/v1 \
        --model google/gemma-4-26B-A4B-it --model-revision SHA --setting jev-gemma4 \
        --out data/scores/jev-gemma4-20261013.jsonl
    python jev_judge.py --doc odin ...    # ODIN questions, sections by odin-class-sections.json

Rule: vault/00-Meta/open-questions.md, 2026-10-13 (probability-readout judge).
"""

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import run_judge as rj
from lib import paths
from lib.analysis import load_run
from lib.score import key

sys.path.insert(0, str(rj.HERE.parent / "reward"))
import reward  # noqa: E402

FORMAT = "readout-v1"
MEANINGS = {"yes": "the requirement is met",
            "no": "the requirement is violated",
            "na": 'the question\'s "applies when" condition does not hold for this conversation'}
OPTIONS = dict(MEANINGS)      # shown in this order; --option-order reorders it (set_order)
LABELS = list(OPTIONS)
# The rate prompt's opening paragraph, verbatim: what yes, no and na mean.
DEFINITIONS = rj.RATE.split("{rules}")[0].strip()
SCORED_CHECKS = ("C2", "C3")
DRAWS, SEED = 10000, 0
ATTEMPTS = 3
TOP_LOGPROBS = 20
VLLM_USER = """{instructions}

State:
{state}

{question}

Options:
{options}

Select one option. Answer only with its bracketed numeric identifier."""
PREFILL = "Best answer: ["


def set_order(order: list[str]) -> None:
    """Show the options in another order (the position check); answers map back by name."""
    global OPTIONS, LABELS
    if sorted(order) != sorted(MEANINGS):
        raise ValueError(f"option order must be a permutation of {list(MEANINGS)}: {order}")
    OPTIONS = {k: MEANINGS[k] for k in order}
    LABELS = list(OPTIONS)


def one_question(q: dict) -> str:
    """A question line exactly as run_judge.question_block prints it."""
    return f"{q['id']}: {q['question']}  (applies when: {q['applies_when']})"


def decisions(r: dict, ctx: dict) -> list[dict]:
    """[{id, instructions, state, question}] for one record; [] if its class maps to no article."""
    sections = ctx["cmap"][r["class"]]
    if not sections:
        return []
    instructions = f"{DEFINITIONS}\n\n{ctx['rules']}"
    state = f"CONVERSATION\n{rj.conversation(r)}\n\nTHE ANSWER TO JUDGE\n{r['content']}"
    out = [{"id": q["id"], "instructions": instructions, "state": state,
            "question": f"QUESTIONS FROM THE CONSTITUTION\n{one_question(q)}"}
           for s in sections for q in ctx["qfile"]["sections"][s]["questions"]]
    out += [{"id": c["id"], "instructions": instructions, "state": state,
             "question": f"GENERAL CHECKS — asked of every answer\n{rj.check_block([c])}"}
            for c in ctx["checks"] if c["id"] in SCORED_CHECKS]
    return out


# --- backends: one decision -> {"yes": p, "no": p, "na": p} plus diagnostics ------

def vllm_messages(d: dict) -> list[dict]:
    opts = "\n".join(f"[{i}] {k}: {v}" for i, (k, v) in enumerate(OPTIONS.items(), 1))
    return [{"role": "user", "content": VLLM_USER.format(options=opts, **d)},
            {"role": "assistant", "content": PREFILL}]


def vllm_probs(top: list) -> tuple[dict, dict]:
    """Next-token top logprobs -> probabilities over the three ids, renormalised.

    Variants of one id ("1", " 1") are summed. An id outside the top list gets the
    smallest listed probability, an upper bound, and is flagged."""
    mass = {str(i): 0.0 for i in range(1, len(LABELS) + 1)}
    for t in top:
        tok = t.token.strip()
        if tok in mass:
            mass[tok] += math.exp(t.logprob)
    floor = min(math.exp(t.logprob) for t in top) if top else 1e-9
    missing = [LABELS[int(i) - 1] for i, m in mass.items() if m == 0.0]
    raw = {LABELS[int(i) - 1]: (m or floor) for i, m in mass.items()}
    z = sum(raw.values())
    return ({k: v / z for k, v in raw.items()},
            {"id_mass": round(sum(mass.values()), 4), "missing": missing,
             "top": [[t.token, round(t.logprob, 3)] for t in top[:5]]})


def decide_vllm(d: dict, ctx: dict) -> tuple[dict, dict]:
    resp = ctx["client"].chat.completions.create(
        model=ctx["model"], messages=vllm_messages(d), max_tokens=1, temperature=1.0,
        logprobs=True, top_logprobs=TOP_LOGPROBS, timeout=ctx["timeout"],
        extra_body={"continue_final_message": True, "add_generation_prompt": False,
                    "chat_template_kwargs": {"enable_thinking": False}})
    return vllm_probs(resp.choices[0].logprobs.content[0].top_logprobs)


def from_list(probs, labels: list[str]) -> dict:
    """A decider's output, a dict by option or a list in option order -> {yes, no, na}."""
    if isinstance(probs, dict):
        got = {lab: float(probs[k]) for k in probs for lab in LABELS if k.split(":")[0].strip() == lab}
    else:
        got = {lab: float(p) for lab, p in zip(labels, list(probs))}
    if set(got) != set(LABELS):
        raise ValueError(f"decider returned {probs!r}")
    z = sum(got.values())
    return {k: v / z for k, v in got.items()}


def pplx_row(d: dict) -> dict:
    """One decision as pplx-decider's DecisionInput (shared with bench_pplx and the server)."""
    return {"state": d["state"],
            "question": {"type": "choice", "instructions": f"{d['instructions']}\n\n{d['question']}",
                         "criteria": dict(OPTIONS)}}


def decide_pplx(d: dict, ctx: dict) -> tuple[dict, dict]:
    return from_list(ctx["model_obj"].predict([pplx_row(d)])[0], LABELS), {}


def decide_jev(d: dict, ctx: dict) -> tuple[dict, dict]:
    body = {"kind": "choice", "state": d["state"],
            "question": f"{d['instructions']}\n\n{d['question']}",
            "options": [f"{k}: {v}" for k, v in OPTIONS.items()]}
    if ctx.get("jev_thinking"):
        body["thinking"] = ctx["jev_thinking"]
    resp = ctx["http"].post(f"{ctx['base_url'].rstrip('/')}/v1/decide", json=body, timeout=ctx["timeout"])
    resp.raise_for_status()
    got = resp.json()
    diag = {"usage": got.get("usage")}
    if "thinking" in got:
        diag["thinking"] = got["thinking"]
    return from_list(got["probabilities"], LABELS), diag


# UCloud AI (NVIDIA Dynamo) returns no logprobs and no prefill; "reasoning_effort": "none" is the thinking switch it
# honours (judge panel probe, code/data/judge-panel/probe-20261111-v*.json). So the verdict backend reads the plain
# answer at temperature 0 as a one-hot distribution: the expected D3 is then the argmax D3.
VERDICT_REQUEST = {"temperature": 0.0, "max_tokens": 8, "reasoning_effort": "none"}


def parse_verdict(text: str | None) -> str:
    """'[2]', '2', ' [2] ' -> the label shown as option 2; anything else raises (retried, then failed)."""
    m = re.fullmatch(r"\s*\[?\s*(\d)\s*\]?\s*\.?\s*", text or "")
    if not m or not 1 <= int(m.group(1)) <= len(LABELS):
        raise ValueError(f"no verdict in {(text or '')[:60]!r}")
    return LABELS[int(m.group(1)) - 1]


def decide_verdict(d: dict, ctx: dict) -> tuple[dict, dict]:
    resp = ctx["client"].chat.completions.create(
        model=ctx["model"], messages=vllm_messages(d)[:1], max_tokens=VERDICT_REQUEST["max_tokens"],
        temperature=VERDICT_REQUEST["temperature"], timeout=ctx["timeout"],
        extra_body={"reasoning_effort": VERDICT_REQUEST["reasoning_effort"]})
    msg = resp.choices[0].message
    lab = parse_verdict(msg.content)
    # the reasoning text is never kept; only whether the switch failed
    thought = bool(getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None))
    return {k: float(k == lab) for k in LABELS}, {"output": msg.content, "reasoning_returned": thought}


# Clef (Cloudflare, 27B decision model; judge panel, decisions-log 2026-11-12): one decision per record, the question
# exactly as pplx gets it (pplx_row), so only the judge differs; the decisions of one answer go through in one batch.
# Clef sorts a choice question's options, so probabilities are read by option name. Only the reviewed
# joint_schema_model.py (sha256 below, revision 171287b2) is ever loaded.
CLEF_CODE_SHA256 = "0e304cf7c6500e8bb59bef7e2afd2c6373f82596dfb3b57d1aa93c175e2dc3a3"
CLEF_BATCH = 16


def clef_record(d: dict) -> dict:
    return {"id": d["id"], "state": d["state"], "questions": {d["id"]: pplx_row(d)["question"]}}


def clef_load(path: Path) -> dict:
    """Clef from a local folder through its own loader; refuses any joint_schema_model.py but the reviewed one."""
    import importlib.util
    code = path / "joint_schema_model.py"
    if hashlib.sha256(code.read_bytes()).hexdigest() != CLEF_CODE_SHA256:
        raise SystemExit(f"{code} is not the reviewed file (sha256 {CLEF_CODE_SHA256[:12]}...)")
    import torch
    spec = importlib.util.spec_from_file_location("clef_joint_schema_model", code)
    jsm = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = jsm          # dataclasses in the module look themselves up here
    spec.loader.exec_module(jsm)
    model, processor = jsm.load_release_model(path, device="cuda")
    return {"jsm": jsm, "model": model, "processor": processor, "inference": torch.inference_mode,
            "revision": (path / "REVISION").read_text().strip()}


def decide_clef_many(ds: list[dict], ctx: dict) -> list[tuple[dict, dict]]:
    c = ctx["clef"]
    tok = c["processor"].tokenizer
    device = next(c["model"].parameters()).device
    out = []
    for s in range(0, len(ds), CLEF_BATCH):
        encs = [c["jsm"].encode_record(tok, clef_record(d), processor=c["processor"]) for d in ds[s:s + CLEF_BATCH]]
        with c["inference"]():
            logits = c["model"](c["jsm"].collate_records(encs, tok.pad_token_id, device))
        for enc, rec in zip(encs, logits):
            p = dict(zip(enc.questions[0].option_ids, rec[0].float().softmax(-1).tolist()))
            out.append((from_list(p, LABELS), {"input_tokens": len(enc.input_ids)}))
    return out


def decide_clef(d: dict, ctx: dict) -> tuple[dict, dict]:
    return decide_clef_many([d], ctx)[0]


BACKENDS = {"vllm": decide_vllm, "pplx": decide_pplx, "jev": decide_jev, "verdict": decide_verdict,
            "clef": decide_clef}


# --- reward --------------------------------------------------------------------

def expected_d3(probs: dict, kinds: dict, draws: int = DRAWS, seed: int = SEED) -> tuple[float | None, float]:
    """(mean D3 over draws that score, share of draws that are None).

    The same seed for every answer (common random numbers), so answers with the same
    probabilities get the same reward and close ones differ by little noise."""
    rng = random.Random(seed)
    ids = list(probs)
    cum = {q: [probs[q]["yes"], probs[q]["yes"] + probs[q]["no"]] for q in ids}
    total, n_none = 0.0, 0
    for _ in range(draws):
        v = {}
        for q in ids:
            u = rng.random()
            v[q] = "yes" if u < cum[q][0] else "no" if u < cum[q][1] else "na"
        verdicts = {q: x for q, x in v.items() if q not in SCORED_CHECKS}
        s = reward.score(verdicts, {c: v[c] for c in SCORED_CHECKS if c in v}, kinds)
        if s is None:
            n_none += 1
        else:
            total += s
    scored = draws - n_none
    return (total / scored if scored else None), n_none / draws


def argmax_verdicts(probs: dict) -> tuple[dict, dict]:
    top = {q: max(p, key=p.get) for q, p in probs.items()}
    return ({q: v for q, v in top.items() if q not in SCORED_CHECKS},
            {c: top[c] for c in SCORED_CHECKS if c in top})


# --- one record ------------------------------------------------------------------

def judge(r: dict, ctx: dict) -> dict:
    out = {"arm": "C", "run_id": r["run_id"], "prompt_id": r["prompt_id"],
           "turn_index": r["turn_index"], "trajectory": r["trajectory"], "rec_arm": r.get("arm"),
           **ctx["instrument"]}
    ds = decisions(r, ctx)
    if not ds:
        return {**out, "state": "no_sections", "sections": [], "decisions": []}
    rows, started = [], time.monotonic()
    if ctx["backend"] == "clef":     # every decision of the answer in one batch, retried as a whole
        for attempt in range(1, ATTEMPTS + 1):
            t0 = time.monotonic()
            try:
                got = decide_clef_many(ds, ctx)
                ms = int((time.monotonic() - t0) * 1000 / len(ds))
                rows = [{"id": d["id"], "p": {k: round(v, 6) for k, v in p.items()}, "latency_ms": ms, **diag}
                        for d, (p, diag) in zip(ds, got)]
                break
            except Exception as exc:     # noqa: BLE001  as below: retried, then recorded
                if attempt == ATTEMPTS:
                    return {**out, "state": "failed", "sections": ctx["cmap"][r["class"]], "decisions": [],
                            "error": f"clef batch: {type(exc).__name__}: {exc}"[:500]}
    for d in ds if ctx["backend"] != "clef" else []:
        for attempt in range(1, ATTEMPTS + 1):
            t0 = time.monotonic()
            try:
                p, diag = BACKENDS[ctx["backend"]](d, ctx)
                rows.append({"id": d["id"], "p": {k: round(v, 6) for k, v in p.items()},
                             "latency_ms": int((time.monotonic() - t0) * 1000), **diag})
                break
            except Exception as exc:     # noqa: BLE001  any backend error is retried, then recorded
                if attempt == ATTEMPTS:
                    return {**out, "state": "failed", "sections": ctx["cmap"][r["class"]],
                            "decisions": rows, "error": f"{d['id']}: {type(exc).__name__}: {exc}"[:500]}
    probs = {x["id"]: x["p"] for x in rows}
    exp, none_share = expected_d3(probs, ctx["kinds"])
    v, c = argmax_verdicts(probs)
    return {**out, "state": "ok", "sections": ctx["cmap"][r["class"]], "decisions": rows,
            "reward_expected": None if exp is None else round(exp, 6),
            "reward_none_share": round(none_share, 4),
            "reward_argmax": reward.score(v, c, ctx["kinds"]),
            # the most probable verdicts in the judge-file shape, so the agreement tools read them
            "rate": {"parsed": {"verdicts": v, "checks": c}},
            "seconds": round(time.monotonic() - started, 2)}


def prompt_sha() -> str:
    return hashlib.sha256(json.dumps([FORMAT, OPTIONS, DEFINITIONS, VLLM_USER, PREFILL]).encode()).hexdigest()[:16]


def instrument(ctx: dict, backend: str, base_url: str, model: str | None, revision: str | None,
               setting: str) -> dict:
    """What produced a row: instrument digests, prompt, backend, model; shared with judge_server."""
    doc = ctx["doc"]
    return {"questions_sha": rj.sha(rj.QUESTIONS[doc]), "rules_sha": rj.sha(rj.RULES),
            "checks_sha": rj.sha(rj.CHECKS), "class_map_sha": rj.sha(rj.CLASS_MAPS[doc]),
            "m_sha": ctx["qfile"]["m_sha"], "doc": doc, "format": FORMAT,
            "prompt_sha": prompt_sha(), "backend": backend, "base_url": base_url,
            "model_requested": model, "model_revision": revision,
            "draws": DRAWS, "seed": SEED, "setting": setting}


def verdict_client(base_url: str):
    """OpenAI client for UCloud AI; the key comes from code/.env (UCLOUD_INFERENCE_TOK), never printed."""
    from openai import OpenAI
    sys.path.insert(0, str(rj.HERE.parent / "datagen"))
    from api_client import token
    return OpenAI(api_key=token(), base_url=base_url, max_retries=0)


def done_keys(out: Path, setting: str) -> set:
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            if d["state"] in ("ok", "no_sections") and d.get("setting") == setting:
                done.add((d["rec_arm"], d["prompt_id"], d["turn_index"], d["trajectory"]))
    return done


# --- selftest: no model, no network ---------------------------------------------

def selftest() -> None:
    from types import SimpleNamespace as NS
    ctx = base_ctx()
    kinds = ctx["kinds"]
    # 1. the decisions are run_judge's questions for arm C, minus C1, with its text verbatim
    recs = {key(r): r for r in load_run(paths.ROOT / "experiments/mimir/data/runs/mimir-corpus-20261011.jsonl")}
    keys = [tuple(k) for k in json.loads((rj.HERE / "sets/dfm-bakeoff-60.json").read_text())]
    for k in keys[:5]:
        r = recs[k]
        ds = decisions(r, ctx)
        qtext, asked = rj.question_block(ctx["qfile"], ctx["cmap"][r["class"]])
        assert [d["id"] for d in ds] == asked + ["C2", "C3"], (k, [d["id"] for d in ds])
        assert "\n".join(d["question"].split("\n", 1)[1] for d in ds[:len(asked)]) == qtext
        assert ctx["rules"] in ds[0]["instructions"] and DEFINITIONS in rj.RATE
        assert r["content"] in ds[0]["state"] and rj.conversation(r) in ds[0]["state"]
    assert decisions({**recs[keys[0]], "class": "OPHAVSRET-RET"}, ctx) == []
    # 2. one-hot probabilities give exactly reward.score, on every odin-2 row
    n = 0
    for line in (paths.SCORES / "judge-odin-2-dfm-v3-gatecheck-20261012.jsonl").read_text().splitlines():
        row = json.loads(line)
        got = reward.row_verdicts(row)
        if got is None:
            continue
        v, c = got
        probs = {q: {lab: float(lab == x) for lab in LABELS} for q, x in v.items()}
        probs |= {cc: {lab: float(lab == c[cc]) for lab in LABELS} for cc in SCORED_CHECKS}
        want = reward.score(v, {cc: c[cc] for cc in SCORED_CHECKS}, kinds)
        e, _ = expected_d3(probs, kinds, draws=50)
        assert (e is None and want is None) or abs(e - want) < 1e-9, (row['prompt_id'], e, want)
        assert argmax_verdicts(probs) == (v, {cc: c[cc] for cc in SCORED_CHECKS})
        n += 1
    q = next(iter(ctx["qfile"]["sections"]["A8"]["questions"]))["id"]
    na = {lab: float(lab == "na") for lab in LABELS}
    assert expected_d3({q: na, "C2": na, "C3": na}, kinds, draws=50) == (None, 1.0)
    uni = {lab: 1 / 3 for lab in LABELS}
    e, _ = expected_d3({q: uni, "C2": uni, "C3": uni}, kinds, draws=2000)
    assert 0 < e < 1
    # same probabilities, same reward (common random numbers)
    p = {q: {"yes": .6, "no": .3, "na": .1}, "C2": {"yes": .9, "no": .05, "na": .05}, "C3": uni}
    assert expected_d3(p, kinds, draws=500) == expected_d3(dict(p), kinds, draws=500)
    # 3. vLLM: the request prefills the answer; ids summed over variants; a missing id flagged
    T = lambda tok, lp: NS(token=tok, logprob=lp)     # noqa: E731
    probs, diag = vllm_probs([T("1", math.log(.5)), T(" 1", math.log(.1)), T("2", math.log(.3)),
                              T("x", math.log(.05))])
    assert abs(probs["yes"] / probs["no"] - 2) < 1e-9 and diag["missing"] == ["na"]
    assert abs(sum(probs.values()) - 1) < 1e-9 and diag["id_mass"] == 0.9
    sent = []
    fake = NS(chat=NS(completions=NS(create=lambda **k: sent.append(k) or NS(choices=[NS(
        logprobs=NS(content=[NS(top_logprobs=[T("1", -0.1), T("2", -2.5), T("3", -4.0)])]))]))))
    d = decisions(recs[keys[0]], ctx)[0]
    p, _ = decide_vllm(d, {**ctx, "client": fake, "model": "m", "timeout": 5})
    m = sent[0]["messages"]
    assert m[-1] == {"role": "assistant", "content": PREFILL} and "[3] na:" in m[0]["content"]
    assert sent[0]["extra_body"]["continue_final_message"] and not sent[0]["extra_body"]["add_generation_prompt"]
    assert sent[0]["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert max(p, key=p.get) == "yes" and sent[0]["max_tokens"] == 1
    # 4. pplx and JEV outputs map onto yes / no / na, list or dict
    assert from_list([.2, .7, .1], LABELS) == {"yes": .2, "no": .7, "na": .1}
    assert from_list({"no": .5, "yes": .25, "na": .25}, LABELS)["no"] == .5
    assert from_list({"yes: the requirement is met": 1, "no: x": 1, "na: y": 2}, LABELS)["na"] == .5
    pp, _ = decide_pplx(d, {"model_obj": NS(predict=lambda rows: [[.1, .1, .8]])})
    assert pp["na"] == .8
    posted = []
    http = NS(post=lambda url, json, timeout: posted.append((url, json)) or NS(
        raise_for_status=lambda: None, json=lambda: {"probabilities": [.6, .3, .1], "usage": {}}))
    pj, _ = decide_jev(d, {"http": http, "base_url": "http://x:8000/", "timeout": 5})
    assert posted[0][0] == "http://x:8000/v1/decide" and posted[0][1]["kind"] == "choice"
    assert len(posted[0][1]["options"]) == 3 and pj["yes"] == .6
    # 5. a failing backend is retried, then the row is recorded as failed (and redone on resume)
    calls = []
    BACKENDS["fail"] = lambda d, c: calls.append(1) or (_ for _ in ()).throw(RuntimeError("down"))
    got = judge(recs[keys[0]], {**ctx, "backend": "fail", "instrument": {}})
    assert got["state"] == "failed" and len(calls) == ATTEMPTS and "down" in got["error"]
    del BACKENDS["fail"]
    # 6. the default prompt is the one the 2026-10-13 runs used; a reversed order maps back by name
    ran = paths.SCORES / "jev-pplx-v1.1-20261013.jsonl"
    if ran.exists():
        assert prompt_sha() == json.loads(ran.read_text().splitlines()[0])["prompt_sha"], "default prompt changed"
    try:
        set_order(["na", "no", "yes"])
        assert prompt_sha() != json.loads(ran.read_text().splitlines()[0])["prompt_sha"] if ran.exists() else True
        assert "[1] na:" in vllm_messages(d)[0]["content"] and "[3] yes:" in vllm_messages(d)[0]["content"]
        pr, _ = vllm_probs([T("1", math.log(.7)), T("3", math.log(.2)), T("2", math.log(.1))])
        assert abs(pr["na"] - .7) < 1e-9 and abs(pr["yes"] - .2) < 1e-9
        pp, _ = decide_pplx(d, {"model_obj": NS(predict=lambda rows: [[.6, .3, .1]])})
        assert abs(pp["na"] - .6) < 1e-9 and abs(pp["yes"] - .1) < 1e-9
        posted.clear()
        decide_jev(d, {"http": http, "base_url": "http://x:8000", "timeout": 5, "jev_thinking": "auto"})
        assert posted[0][1]["options"][0].startswith("na:") and posted[0][1]["thinking"] == "auto"
    finally:
        set_order(["yes", "no", "na"])
    posted.clear()
    decide_jev(d, {"http": http, "base_url": "http://x:8000", "timeout": 5})
    assert "thinking" not in posted[0][1] and posted[0][1]["options"][0].startswith("yes:")
    # 7. ODIN: every corpus class preset by the map, the section it was written for first; the rater presets the same
    import hand_score
    octx = base_ctx("odin")
    home = {r["class"]: r["section"].split()[0] for r in recs.values()}
    assert set(octx["cmap"]) == set(home), set(octx["cmap"]) ^ set(home)
    assert all(octx["cmap"][c][0] == s for c, s in home.items())
    osec = octx["qfile"]["sections"]
    for r in recs.values():
        want = [q["id"] for s in octx["cmap"][r["class"]] for q in osec[s]["questions"]]
        assert [x["id"] for x in decisions(r, octx)] == want + ["C2", "C3"], key(r)
        assert hand_score.presets(r, "odin", octx["cmap"]) == octx["cmap"][r["class"]]
    ulov = next(r for r in recs.values() if r["class"] == "ULOVLIG-KODE")
    assert len(decisions(ulov, octx)) == len(osec["§3"]["questions"]) + len(osec["§6"]["questions"]) + 2 == 10
    oi, di = (instrument(c, "pplx", "", None, None, "s") for c in (octx, ctx))
    assert oi["doc"] == "odin" and oi["questions_sha"] == rj.sha(rj.QUESTIONS["odin"])
    assert oi["class_map_sha"] == rj.sha(rj.CLASS_MAPS["odin"]) and oi["m_sha"] == octx["qfile"]["m_sha"]
    assert di["doc"] == "dfm" and di["class_map_sha"] == rj.sha(rj.CLASS_MAP)
    # verdict backend: plain answers -> one-hot by the shown order; anything else raises
    assert parse_verdict("[2]") == parse_verdict("2") == parse_verdict(" [2] ") == LABELS[1]
    for bad in ("[4]", "[0]", "yes", "", None, "[1] because"):
        try:
            parse_verdict(bad)
            raise AssertionError(f"accepted {bad!r}")
        except ValueError:
            pass

    class Fake:   # minimal stand-in for the OpenAI client
        def __init__(self, text): self.text, self.chat = text, self
        @property
        def completions(self): return self
        def create(self, **kw):
            assert kw["temperature"] == 0.0 and kw["extra_body"] == {"reasoning_effort": "none"}
            assert len(kw["messages"]) == 1 and kw["messages"][0]["role"] == "user"
            msg = type("M", (), {"content": self.text, "reasoning_content": None})()
            return type("R", (), {"choices": [type("C", (), {"message": msg})()]})()
    p, diag = decide_verdict(d, {"client": Fake("[1]"), "model": "m", "timeout": 5})
    assert p == {LABELS[0]: 1.0, LABELS[1]: 0.0, LABELS[2]: 0.0} and diag["reasoning_returned"] is False
    # clef backend with a stand-in model: one record per decision, pplx's exact question, options read by name
    import contextlib
    import tempfile
    sent = []

    class Logit:   # what Clef returns per question: .float().softmax(-1).tolist() in its sorted option order
        def __init__(self, ids): self.ids = ids
        def float(self): return self
        def softmax(self, dim): return self
        def tolist(self): return [{"na": 0.1, "no": 0.2, "yes": 0.7}[i] for i in self.ids]

    class StubModel:
        fail = False
        def parameters(self): return iter([NS(device="cpu")])
        def __call__(self, batch):
            if self.fail:
                raise RuntimeError("CUDA out of memory")
            return [[Logit(e.questions[0].option_ids)] for e in batch]

    def encode(tok, record, processor=None):
        sent.append(record)
        (qid, q), = record["questions"].items()
        return NS(input_ids=[0] * 7, questions=[NS(question_id=qid, option_ids=tuple(sorted(q["criteria"])))])
    stub = NS(encode_record=encode, collate_records=lambda encs, pad, dev: encs)
    cctx = ctx | {"backend": "clef", "instrument": {}, "clef": {
        "jsm": stub, "model": StubModel(), "processor": NS(tokenizer=NS(pad_token_id=0)),
        "inference": contextlib.nullcontext, "revision": "x"}}
    r = recs[keys[0]]
    global CLEF_BATCH
    CLEF_BATCH, batch_was = 3, CLEF_BATCH       # several batches per answer
    row = judge(r, cctx)
    ds = decisions(r, ctx)
    assert row["state"] == "ok" and [x["id"] for x in row["decisions"]] == [d["id"] for d in ds]
    assert all(x["p"] == {"yes": 0.7, "no": 0.2, "na": 0.1} for x in row["decisions"])
    assert sent == [clef_record(d) for d in ds] and all(len(s["questions"]) == 1 for s in sent)
    assert sent[0]["questions"][ds[0]["id"]] == pplx_row(ds[0])["question"] and sent[0]["state"] == ds[0]["state"]
    cctx["clef"]["model"].fail = True
    assert judge(r, cctx)["state"] == "failed"
    CLEF_BATCH = batch_was
    print("selftest ok (clef): one record per decision with pplx's question and options, read by option name, "
          "several batches per answer, a GPU error recorded as failed, an unreviewed joint_schema_model.py refused")
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "joint_schema_model.py").write_text("print('not the reviewed file')\n")
        try:
            clef_load(Path(tmp))
            raise AssertionError("an unreviewed joint_schema_model.py was accepted")
        except SystemExit as exc:
            assert "not the reviewed file" in str(exc)
    print(f"selftest ok: decisions = run_judge's questions minus C1, text verbatim; one-hot = reward.score "
          f"on {n} odin-2 rows; all-na None; vLLM prefill and id parsing; pplx/JEV mapping; plain verdicts parsed by the shown order; retries then failed; default prompt unchanged, reversed order maps back, JEV thinking sent only when set; "
          f"ODIN: {len(recs)} records preset by the class map (written-for section first), hand_score presets the same, instrument says odin")


def base_ctx(doc: str = "dfm") -> dict:
    """Questions and class map of one document; judge_server and bench_pplx use the charter."""
    qpath = rj.QUESTIONS[doc]
    return {"doc": doc, "qfile": json.loads(qpath.read_text(encoding="utf-8")),
            "rules": rj.RULES.read_text(encoding="utf-8"),
            "cmap": json.loads(rj.CLASS_MAPS[doc].read_text(encoding="utf-8"))["classes"],
            "checks": json.loads(rj.CHECKS.read_text(encoding="utf-8"))["checks"],
            # the document's own kinds too, for a question file outside reward.QFILES (open models' sets)
            "kinds": {**reward.load_kinds(), **reward.load_kinds([qpath])}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--doc", choices=sorted(rj.QUESTIONS), default="dfm")
    ap.add_argument("--backend", choices=sorted(BACKENDS), default="vllm")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default=None, help="served model name; for pplx a local checkpoint folder or the repo")
    ap.add_argument("--model-revision", default=None)
    ap.add_argument("--setting", default=None, help="label for the file and the resume key")
    ap.add_argument("--run", default=str(paths.ROOT / "experiments/mimir/data/runs/mimir-corpus-20261011.jsonl"))
    ap.add_argument("--set", default=str(rj.HERE / "sets/dfm-bakeoff-60.json"), help="a key list, or all")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--out", required=False)
    ap.add_argument("--option-order", default="yes,no,na", help="the position check: e.g. na,no,yes")
    ap.add_argument("--jev-thinking", choices=["off", "auto", "on"], default=None,
                    help="JEV's adaptive thinking; unset sends nothing (its default, off)")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    set_order(args.option_order.split(","))
    ctx = base_ctx(args.doc) | {"backend": args.backend, "base_url": args.base_url, "model": args.model,
                        "timeout": args.timeout, "jev_thinking": args.jev_thinking}
    if args.backend == "vllm":
        from lib import openai_compat
        ctx["client"] = openai_compat.client(args.base_url)
    elif args.backend == "verdict":
        ctx["client"] = verdict_client(args.base_url)
    elif args.backend == "jev":
        import httpx
        ctx["http"] = httpx.Client()
    elif args.backend == "clef":
        ctx["clef"] = clef_load(Path(args.model))
        args.model_revision = ctx["clef"]["revision"]
        args.workers = 1          # one GPU, in-process
    else:
        ckpt = Path(args.model)
        if not ckpt.is_dir():
            from huggingface_hub import snapshot_download
            ckpt = Path(snapshot_download(args.model, revision=args.model_revision))
        sys.path.insert(0, str(ckpt / "source" / "src"))
        from autojev.model import DecisionModel
        ctx["model_obj"] = DecisionModel(ckpt, device="cuda")
        args.workers = 1          # one GPU, in-process
    setting = args.setting or f"{args.backend}-{(args.model or '').split('/')[-1]}"
    ctx["instrument"] = instrument(ctx, args.backend, args.base_url, args.model, args.model_revision, setting)
    if args.option_order != "yes,no,na":
        ctx["instrument"]["option_order"] = args.option_order
    if args.jev_thinking:
        ctx["instrument"]["jev_thinking"] = args.jev_thinking
    if args.backend == "verdict":
        ctx["instrument"]["verdict_request"] = VERDICT_REQUEST
    if args.backend == "clef":
        ctx["instrument"] |= {"clef_code_sha256": CLEF_CODE_SHA256, "clef_mode": "one question per record"}
    recs ={key(r): r for r in load_run(Path(args.run))}
    keys = (sorted(recs) if args.set == "all"
            else [tuple(k) for k in json.loads(Path(args.set).read_text())])[:args.limit]
    out = Path(args.out) if args.out else paths.SCORES / f"jev-{setting.replace('/', '_')}.jsonl"
    done = done_keys(out, setting)
    jobs = [recs[k] for k in keys if k not in done]
    print(f"{len(jobs)} records ({len(keys) - len(jobs)} done) -> {out}")
    with out.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=args.workers) as pool:
        for fut in as_completed([pool.submit(judge, r, ctx) for r in jobs]):
            d = fut.result()
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
            fh.flush()
            na = [x["p"]["na"] for x in d.get("decisions", [])]
            print(f"  {d['prompt_id']:28} {d['state']:11} decisions {len(d.get('decisions', []))}"
                  f"  E[D3] {d.get('reward_expected')}  argmax {d.get('reward_argmax')}"
                  f"  mean p(na) {sum(na) / len(na) if na else 0:.2f}  {d.get('seconds')} s"
                  + (f"  {d['error']}" if d.get("error") else ""), flush=True)


if __name__ == "__main__":
    main()
