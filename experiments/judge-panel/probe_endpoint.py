"""Judge panel, step 1: can the UCloud AI endpoint serve a judge the way jev_judge's vllm backend reads one?

One decision (the first question of the first answer in sets/dfm-bakeoff-60.json, already rated by Bastian), sent
exactly as jev_judge.decide_vllm sends it: the answer prefilled with "Best answer: [", one token, top logprobs.
Thinking is switched off in the request; a reasoning field, if the endpoint still returns one, is noted as present
or absent and never stored. Writes only diagnostics (no answer text). The key comes from code/.env, never printed.

    python experiments/judge-panel/probe_endpoint.py --list            # model ids (no generation)
    python experiments/judge-panel/probe_endpoint.py --model MODEL_ID  # the one call
    python experiments/judge-panel/probe_endpoint.py --model MODEL_ID --variant 2   # see VARIANTS
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from openai import OpenAI

from lib import paths

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v3-judge"))
sys.path.insert(0, str(HERE.parent / "datagen"))
import jev_judge as jj  # noqa: E402
from api_client import BASE, token  # noqa: E402
from lib.analysis import load_run  # noqa: E402
from lib.score import key  # noqa: E402

RUN = paths.ROOT / "experiments/mimir/data/runs/mimir-corpus-20261011.jsonl"
SET = HERE.parent / "v3-judge/sets/dfm-bakeoff-60.json"
VLLM_EXTRA = {"continue_final_message": True, "add_generation_prompt": False,
              "chat_template_kwargs": {"enable_thinking": False, "thinking": False}}
# 0 as decide_vllm; 1 without vLLM's extras; 2 no prefill (the digit is read where it appears, up to 4 tokens);
# 3 as 2 with 5 top logprobs; 4 as 2 without logprobs. Each changes one thing, to find what the endpoint refuses.
# 5 / 6: as 4 at temperature 0 with thinking switched off (DeepSeek's two documented switches; the endpoint gives no
# logprobs, so a plain verdict is the fallback reading).
VARIANTS = {0: dict(prefill=True, extra=True, top=jj.TOP_LOGPROBS),
            1: dict(prefill=True, extra=False, top=jj.TOP_LOGPROBS),
            2: dict(prefill=False, extra=False, top=jj.TOP_LOGPROBS),
            3: dict(prefill=False, extra=False, top=5),
            4: dict(prefill=False, extra=False, top=None),
            5: dict(prefill=False, extra={"thinking": {"type": "disabled"}}, top=None, temperature=0.0),
            6: dict(prefill=False, extra={"reasoning_effort": "none"}, top=None, temperature=0.0)}
DIGITS = {str(i) for i in range(1, len(jj.LABELS) + 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--model")
    ap.add_argument("--variant", type=int, choices=sorted(VARIANTS), default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    client = OpenAI(api_key=token(), base_url=BASE, max_retries=0)
    if args.list:
        for m in sorted(m.id for m in client.models.list().data):
            print(m)
        return
    first = tuple(json.loads(SET.read_text())[0])
    rec = {key(r): r for r in load_run(RUN)}[first]
    d = jj.decisions(rec, jj.base_ctx("dfm"))[0]
    v = VARIANTS[args.variant]
    diag = {"model": args.model, "base_url": BASE, "record": list(first), "decision": d["id"],
            "variant": args.variant, **v, "time": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    msgs = jj.vllm_messages(d) if v["prefill"] else jj.vllm_messages(d)[:1]
    kw = {"logprobs": True, "top_logprobs": v["top"]} if v["top"] else {}
    try:
        resp = client.chat.completions.create(
            model=args.model, messages=msgs, max_tokens=1 if v["prefill"] else 4,
            temperature=v.get("temperature", 1.0), timeout=120,
            **kw, **({"extra_body": v["extra"] if isinstance(v["extra"], dict) else VLLM_EXTRA} if v["extra"] else {}))
    except Exception as exc:  # noqa: BLE001  the error is the result of the probe
        diag["error"] = f"{type(exc).__name__}: {exc}"[:800]
    else:
        ch = resp.choices[0]
        msg = ch.message.model_dump()
        diag |= {"finish_reason": ch.finish_reason, "output_token": msg.get("content"),
                 "reasoning_field_present": any(msg.get(k) for k in ("reasoning", "reasoning_content")),
                 "usage": resp.usage.model_dump() if resp.usage else None,
                 "logprobs_returned": bool(ch.logprobs and ch.logprobs.content)}
        if diag["logprobs_returned"]:
            toks = ch.logprobs.content
            diag["sampled_tokens"] = [t.token for t in toks]
            at = next((i for i, t in enumerate(toks) if t.token.strip() in DIGITS), None)
            diag["digit_position"] = at
            if at is not None:
                p, extra = jj.vllm_probs(toks[at].top_logprobs)
                diag |= {"p": {k: round(x, 4) for k, x in p.items()}, **extra}
    print(json.dumps(diag, indent=1, ensure_ascii=False))
    args.out = args.out or paths.DATA / "judge-panel" / f"probe-20261111-v{args.variant}.json"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(diag, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
