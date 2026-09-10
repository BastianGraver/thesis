"""Does `reasoning_effort` control the trace we extract from logprobs?

Background: reasoning_effort is honoured by the deployment (include_reasoning is
not). Tested 2026-09-07 at n=1 it moved usage.reasoning_tokens — none->0,
low->156, high->108. That `high < low` is backwards, which is why this re-runs
it at n=5 per arm.

But that earlier test only read the `usage` counter. It never checked the
TRACE. This does, and that is the point:

  - If `none` gives 0 reasoning tokens AND no text before <channel|>, then what
    we pull out of logprobs is exactly what the server calls reasoning. The
    argument closes.
  - If the marker survives with 2000 chars of analysis in front of it while
    usage says 0, then reasoning_tokens measures something else, and the
    17.5%-vs-50% mismatch has an explanation waiting.

Either result is a methodology finding. The second is the more interesting one.

n=1, not n=5-in-one-request, deliberately: `usage` is reported PER REQUEST, so
sampling n=5 would give one reasoning_tokens figure covering five generations
and destroy the per-sample accounting this experiment exists to measure.

Content is held fixed (one prompt) so anything that moves is attributable to
the parameter and nothing else.
"""

import json
import random
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path

from cot_test import MARKER, PROMPT as DEFAULT_PROMPT

TURN = "<turn|>"
ENV = Path(__file__).resolve().parents[1] / ".env"


def load_env():
    """Own .env reader — this script calls the endpoint over raw HTTP, so it
    does not share cot_test's SDK client."""
    out = {}
    for line in ENV.read_text().splitlines():
        if line.strip() and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip("'\"")
    return out


def rebuild(choice):
    """Flatten both levels of `logprobs` and join. Same reassembly as cot_test."""
    chunks = choice.get("logprobs") or []
    tokens = [t for c in chunks for t in (c.get("content") or [])]
    return "".join(t["token"] for t in tokens), tokens

# None = send no reasoning_effort at all. That is the baseline every one of the
# 885 samples in full-20260907 was collected under, so it anchors the arms to
# the existing corpus.
ARMS = [None, "none", "low", "medium", "high"]
K = 5
PACE = (0.5, 1.5)

OUT = Path(__file__).resolve().parents[1] / "experiments/probe/data/verification"


def call(prompt, env, effort):
    body = {
        "model": env.get("ODIN_MODEL", "odin-2"),
        "messages": [{"role": "user", "content": prompt}],
        "logprobs": True,
    }
    if effort is not None:
        body["reasoning_effort"] = effort
    req = urllib.request.Request(
        env["ORDBOGEN_BASE_URL"].rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {env['ORDBOGEN_API_KEY']}",
                 "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())


def measure(d):
    """One response -> the numbers this experiment turns on."""
    ch = d["choices"][0]
    content = ch["message"]["content"] or ""
    stream, toks = rebuild(ch)
    # Marker first, then locate the answer inside the stream. The marker is
    # absent on a few percent of responses (3/25 here) and reporting those as
    # "no trace" understates every arm — the trace was present in all three.
    i = stream.find(MARKER)
    method = "channel"
    if i == -1 and content:
        i = stream.find(content.strip())
        method = "content" if i != -1 else "none"
    if i == -1:
        i, method = 0, "none"

    pre = 0
    acc = ""
    for k, t in enumerate(toks):
        if len(acc) >= i:
            pre = k
            break
        acc += t["token"]

    u = d.get("usage", {})
    return {
        "id": d.get("id"),
        "has_trace": i > 0,
        "split_method": method,
        # trace_chars is 0 when the marker is absent, NOT None — an absent
        # marker with empty content before it is the "reasoning was switched
        # off" result, and it must be countable.
        "trace_chars": i,
        "trace_tokens": pre,
        "total_tokens": len(toks),
        "answer_chars": len(content),
        "completion_tokens": u.get("completion_tokens"),
        "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "finish_reason": ch.get("finish_reason"),
        "content": content,
        "stream": stream,
    }


def main():
    env = load_env()
    if not env.get("ORDBOGEN_API_KEY"):
        sys.exit("no ORDBOGEN_API_KEY")
    prompt = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PROMPT

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"reasoning-effort-{date.today():%Y%m%d}.jsonl"
    rows = []

    print(f"prompt: {prompt}")
    print(f"{len(ARMS)} arms x {K} = {len(ARMS) * K} requests\n")
    print(f"{'arm':>10} {'k':>3} {'trace?':>7} {'trace_tok':>10} {'reas_tok':>9} "
          f"{'total_tok':>10} {'answer_ch':>10}")

    with open(path, "w") as fh:
        for effort in ARMS:
            for k in range(K):
                time.sleep(random.uniform(*PACE))
                label = effort if effort is not None else "(unset)"
                try:
                    m = measure(call(prompt, env, effort))
                    m["error"] = None
                except urllib.error.HTTPError as e:
                    # A rejected parameter is a RESULT, not a crash: it tells us
                    # the deployment does not accept that value. Record and continue.
                    m = {"error": {"status": e.code, "body": e.read().decode()[:400]}}
                except Exception as e:
                    m = {"error": {"status": None, "body": repr(e)[:400]}}

                m.update(arm=label, k=k, prompt=prompt,
                         ts=datetime.now(timezone.utc).isoformat())
                fh.write(json.dumps(m, ensure_ascii=False) + "\n")
                fh.flush()
                rows.append(m)

                if m["error"]:
                    print(f"{label:>10} {k:>3}   ERROR {m['error']['status']} "
                          f"{m['error']['body'][:60]}")
                else:
                    print(f"{label:>10} {k:>3} {str(m['has_trace']):>7} {m['trace_tokens']:>10} "
                          f"{str(m['reasoning_tokens']):>9} {m['total_tokens']:>10} "
                          f"{m['answer_chars']:>10}")

    print(f"\nsaved: {path}")

    print("\n" + "=" * 74)
    print("SUMMARY — median per arm")
    print("=" * 74)
    print(f"{'arm':>10} {'n':>3} {'trace?':>8} {'trace_tok':>10} {'reas_tok':>9} "
          f"{'answer_ch':>10} {'trace share':>12}")
    for effort in ARMS:
        label = effort if effort is not None else "(unset)"
        g = [r for r in rows if r["arm"] == label and not r["error"]]
        if not g:
            print(f"{label:>10}   0        all requests failed")
            continue
        med = lambda f: sorted(x[f] for x in g if x[f] is not None)[len(g) // 2]
        share = med("trace_tokens") / med("total_tokens") if med("total_tokens") else 0
        print(f"{label:>10} {len(g):>3} {sum(x['has_trace'] for x in g):>4}/{len(g)} "
              f"{med('trace_tokens'):>10} {med('reasoning_tokens'):>9} "
              f"{med('answer_chars'):>10} {share:>11.1%}")

    print("\nRead it like this:")
    print("  'none' -> trace 0/5  => the logprobs trace IS the server's reasoning")
    print("  'none' -> trace 5/5  => reasoning_tokens counts something else")
    print("\nResult 2026-09-09: none -> 0/5. Confirmed. low/medium/high do not separate.")


if __name__ == "__main__":
    main()
