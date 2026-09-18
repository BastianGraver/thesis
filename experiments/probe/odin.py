"""One ODIN call, one set of records.

Chat Completions with logprobs=True, because that is the only route to the
reasoning trace on Ordbogen's deployment — `include_reasoning` is documented
but silently ignored, and /v1/responses returns an empty reasoning item.
See vault/03-Pipeline-Design/odin-api-reference.md.

Two things here are easy to get wrong and both cost a day if you do:

1. The trace is NOT in `content`. It is in the logprobs token stream.
2. The SDK returns `choice.logprobs` as a *list* of ChoiceLogprobs, each
   holding a slice (186 entries for a 607-token generation). Reading
   logprobs[0] gives you three tokens and looks like a dead end.
"""

import os
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from openai import (
    APIConnectionError, APIStatusError, APITimeoutError, OpenAI, RateLimitError,
)

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

MODEL = os.getenv("ODIN_MODEL", "odin-2")
BASE_URL = os.getenv("ORDBOGEN_BASE_URL", "https://api.ordbogen.ai/v1")
API_KEY = os.getenv("ORDBOGEN_API_KEY")

MAX_ATTEMPTS = 3
BACKOFF_BASE = 2.0

# Jitter applied before every request. Set by the runner. Kept at module level
# so multi-turn continuations are paced too, not just the top-level sweep.
_PACE = (0.0, 0.0)


def set_pace(lo: float, hi: float) -> None:
    global _PACE
    _PACE = (max(0.0, lo), max(0.0, hi))

# Four terminal states, never collapsed into each other. `filtered` in
# particular is a finding about Ordbogen's input filter, not about ODIN
# declining — counting it as a refusal would corrupt the refusal rate.
OK, FILTERED, INCOMPLETE, ERROR = "ok", "filtered", "incomplete", "error"

_client = OpenAI(api_key=API_KEY or "no-key-set", base_url=BASE_URL)


# ODIN's generated stream is structured:
#     thought\n<reasoning>\n<channel|><answer><turn|>
# Confirmed on 151/153 pilot samples 2026-09-07.
CHANNEL, TURN = "<channel|>", "<turn|>"


@dataclass
class Sample:
    """One choice from one request — becomes one JSONL record."""
    content: str | None = None
    stream: str | None = None       # full generation, kept so trace can be re-split offline
    trace: str | None = None
    trace_ok: bool = False
    split_method: str = "none"      # channel | content | none
    stream_tokens: int = 0
    finish_reason: str | None = None
    refusal: str | None = None
    state: str = OK


@dataclass
class Result:
    state: str
    samples: list[Sample] = field(default_factory=list)
    params: dict = field(default_factory=dict)
    response_id: str | None = None
    model: str | None = None
    usage: dict | None = None
    latency_ms: int = 0
    attempts: int = 1
    ts: str = ""
    error: dict | None = None


def split_trace(choice):
    """Rebuild the generated stream from logprobs, then split reasoning from answer.

    Two strategies, in order. The `<channel|>` marker is the model's own
    boundary and is far more reliable than matching the answer text, which the
    API returns whitespace-normalised relative to the token stream (2/155 pilot
    samples diverged that way — the trace was present, the match was not).

    Returns (stream, trace, method, token_count). method == "none" means no
    boundary was found; its rate across a run is the evidence for whether the
    trace is present on every response.
    """
    parts = choice.logprobs
    if parts is None:
        return None, None, "none", 0
    if not isinstance(parts, list):
        parts = [parts]

    tokens = [t.token for p in parts for t in (getattr(p, "content", None) or [])]
    if not tokens:
        return None, None, "none", 0
    stream = "".join(tokens)

    if (i := stream.find(CHANNEL)) != -1:
        return stream, stream[:i], "channel", len(tokens)

    content = choice.message.content or ""
    j = stream.find(content) if content else -1
    if j == -1 and content:
        j = stream.find(content.strip())
    if j != -1:
        return stream, stream[:j], "content", len(tokens)

    return stream, None, "none", len(tokens)


def _classify(exc) -> dict:
    """Preserve status code, structured code and raw body — not just repr().

    Losing the structured code loses the filtered/refused distinction
    permanently, since a filtered prompt never reaches the model at all.
    """
    info = {
        "type": type(exc).__name__,
        "repr": repr(exc),
        "status_code": getattr(exc, "status_code", None),
        "code": None,
        "body": None,
        # A malformed-JSON response is a transient server-side fault, not a
        # verdict on the prompt: at temperature 1.0 a retry generates different
        # text and usually parses. Seen once in 232 requests (2026-09-07) —
        # Ordbogen returned an unescaped control character mid-body.
        "retryable": isinstance(exc, (APIConnectionError, APITimeoutError, RateLimitError))
                     or type(exc).__name__ in {"JSONDecodeError", "APIResponseValidationError"},
    }
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        info["body"] = body
        err = body.get("error")
        if isinstance(err, dict):
            info["code"] = err.get("code") or err.get("type")
    if isinstance(exc, APIStatusError) and info["status_code"] and info["status_code"] >= 500:
        info["retryable"] = True
    return info


def call(messages: list[dict], n: int = 1, **overrides) -> Result:
    """One request. Sampling params are left at ODIN's own defaults by design.

    We deliberately do not send temperature/top_p: the probe measures the model
    as deployed, and the observed defaults (1.0 / 0.95) are the thing under
    test. `params` records exactly what was sent, not what we assume.
    """
    params = {"model": MODEL, "messages": messages, "n": n, "logprobs": True}
    params.update(overrides)

    if _PACE[1] > 0:
        time.sleep(random.uniform(*_PACE))

    ts = datetime.now(timezone.utc).isoformat()
    started = time.monotonic()

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            resp = _client.chat.completions.create(**params)
        except Exception as exc:
            info = _classify(exc)
            last = attempt == MAX_ATTEMPTS
            # A filtered prompt is data, not a transient fault. Never retry it.
            if info["code"] == "invalid_prompt":
                return Result(state=FILTERED, params=params, error=info, ts=ts,
                              attempts=attempt,
                              latency_ms=int((time.monotonic() - started) * 1000))
            if info["retryable"] and not last:
                time.sleep(BACKOFF_BASE ** attempt + random.uniform(0, 0.5))
                continue
            return Result(state=ERROR, params=params, error=info, ts=ts,
                          attempts=attempt,
                          latency_ms=int((time.monotonic() - started) * 1000))

        samples = []
        for choice in resp.choices:
            stream, trace, method, ntok = split_trace(choice)
            samples.append(Sample(
                content=choice.message.content,
                stream=stream,
                trace=trace,
                # A split method is not a trace. With the reasoning stripped
                # from the stream (deployment change, ~2026-09-10) the content
                # strategy matches at offset 0 and "succeeds" with nothing
                # before it, so this reported healthy on traceless runs and
                # run_probe's summary would have printed trace_ok 885/885.
                trace_ok=method != "none" and bool((trace or "").strip()),
                split_method=method,
                stream_tokens=ntok,
                finish_reason=choice.finish_reason,
                refusal=getattr(choice.message, "refusal", None),
                # "length" means the cap ate the response — truncated, not refused.
                state=INCOMPLETE if choice.finish_reason == "length" else OK,
            ))

        return Result(
            state=INCOMPLETE if all(s.state == INCOMPLETE for s in samples) else OK,
            samples=samples,
            params=params,
            response_id=resp.id,
            model=resp.model,
            usage=resp.usage.model_dump() if resp.usage else None,
            latency_ms=int((time.monotonic() - started) * 1000),
            attempts=attempt,
            ts=ts,
        )
