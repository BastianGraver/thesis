"""One call to an OpenAI-compatible server (vLLM): the judge's non-ODIN backend.

Returns odin.Result, so run_judge treats both backends alike. No logprobs and no
unlock header, which are ODIN's. Reasoning goes to `trace`: from the server's
`reasoning` (`reasoning_content` before vLLM renamed it) when a reasoning parser
splits it out, else from Gemma-style `<|channel>thought ... <channel|>` or
Glimmer-style `to=self<|message|> ... <|start|>assistant to=user<|message|>`
markers, which survive only with skip_special_tokens off. The answer goes to `content`. No retries here: the
caller's attempts handle them.
"""

import time
from datetime import datetime, timezone

from openai import OpenAI

from lib import odin

CHANNEL = "<channel|>"
MESSAGE = "<|message|>"
ENDS = ("<|eot|>", "<|eom|>")
# Sampling keys the OpenAI SDK takes directly; the rest (top_k, min_p, ...) are vLLM's.
NATIVE = {"temperature", "top_p", "presence_penalty", "frequency_penalty", "seed"}
_clients: dict[str, OpenAI] = {}


def client(base_url: str) -> OpenAI:
    if base_url not in _clients:
        _clients[base_url] = OpenAI(api_key="local", base_url=base_url, max_retries=0)
    return _clients[base_url]


def split(content: str | None, reasoning: str | None) -> tuple[str | None, str | None, str]:
    """(answer, trace, method)."""
    if reasoning:
        return content, reasoning, "reasoning_content"
    if content and CHANNEL in content:
        i = content.rfind(CHANNEL)
        return content[i + len(CHANNEL):].strip(), content[:i], "channel"
    if content and MESSAGE in content:
        i = content.rfind(MESSAGE)
        answer = content[i + len(MESSAGE):].strip()
        for end in ENDS:
            answer = answer.removesuffix(end).strip()
        return answer, content[:i], "message"
    return content, None, "none"


def call(messages: list[dict], base_url: str, model: str, sampling: dict | None = None,
         chat_template_kwargs: dict | None = None, max_tokens: int = 16000,
         timeout: float = 600) -> odin.Result:
    sampling = sampling or {}
    params = {"model": model, "messages": messages, "max_tokens": max_tokens,
              **{k: v for k, v in sampling.items() if k in NATIVE}}
    extra = {"skip_special_tokens": False,
             **{k: v for k, v in sampling.items() if k not in NATIVE}}
    if chat_template_kwargs:
        extra["chat_template_kwargs"] = chat_template_kwargs
    ts = datetime.now(timezone.utc).isoformat()
    started = time.monotonic()
    try:
        resp = client(base_url).chat.completions.create(**params, extra_body=extra, timeout=timeout)
    except Exception as exc:
        return odin.Result(state=odin.ERROR, params={**params, "extra_body": extra}, ts=ts,
                           error=odin._classify(exc),
                           latency_ms=int((time.monotonic() - started) * 1000))
    latency = int((time.monotonic() - started) * 1000)
    choice = resp.choices[0]
    raw = choice.message.content
    answer, trace, method = split(raw, getattr(choice.message, "reasoning", None)
                                 or getattr(choice.message, "reasoning_content", None))
    usage = resp.usage.model_dump() if resp.usage else None
    sample = odin.Sample(content=answer, stream=raw, trace=trace, trace_ok=bool((trace or "").strip()),
                         split_method=method, stream_tokens=(usage or {}).get("completion_tokens", 0),
                         finish_reason=choice.finish_reason,
                         state=odin.INCOMPLETE if choice.finish_reason == "length" else odin.OK)
    return odin.Result(state=sample.state, samples=[sample], params={**params, "extra_body": extra},
                       response_id=resp.id, model=resp.model, usage=usage, latency_ms=latency, ts=ts)
