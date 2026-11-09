"""DFM's pipeline client on the UCloud AI endpoint (OpenAI-compatible; GLM-5.3).

`load(repo)` imports jjzha/synthetic-danish-values-pipeline from a clone at commit da1d8fec, with a stub in place of
vllm, and returns its modules plus `APIClient`, a subclass of the pipeline's `LLMClient`. Only the engine is
replaced: `_chat` sends the requests of a batch in parallel and returns the texts in order, so the published
`complete_batch` / `complete_json_batch` (JSON repair, retries) run unchanged. Transient HTTP errors are retried with
back-off. Every call goes to a usage file (no text); the model's reasoning goes to a separate file, linked to the
output by hashes. The key comes from code/.env (UCLOUD_INFERENCE_TOK) and is never printed or logged.
"""

import hashlib
import json
import random
import subprocess
import sys
import threading
import time
import types
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from lib import paths

BASE = "https://ai.cloud.sdu.dk/v1"
MODEL = "zai-org/GLM-5.3"
PIPELINE_COMMIT = "da1d8fec86d25585cc2606cb25fffb12b4041b8c"
RETRY_CODES = {408, 409, 429, 500, 502, 503, 504}
MAX_ATTEMPTS = 6
MAX_FAILS_IN_ROW = 5


def sha16(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def token() -> str:
    for line in paths.ENV.read_text().splitlines():
        if line.startswith("UCLOUD_INFERENCE_TOK="):
            return line.split("=", 1)[1].strip().strip("\"'")
    raise SystemExit("UCLOUD_INFERENCE_TOK not found in code/.env")


class Transient(Exception):
    pass


def http_post(tok: str, base: str = BASE, timeout: int = 900):
    def post(body: dict) -> dict:
        req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code in RETRY_CODES:
                raise Transient(f"HTTP {e.code}") from None
            raise RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
            raise Transient(type(e).__name__) from None
    return post


def load(repo: Path) -> types.SimpleNamespace:
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if commit != PIPELINE_COMMIT:
        raise SystemExit(f"pipeline clone is at {commit or '?'}, expected {PIPELINE_COMMIT}")
    stub = types.ModuleType("vllm")               # LLMClient imports vllm at module level; the engine is never built
    stub.LLM = stub.SamplingParams = None
    sys.modules["vllm"] = stub
    sys.path.insert(0, str(repo))
    from synthetic_values import config, io_utils, llm_client, schemas
    from synthetic_values.pipeline import dpo, run, scenarios

    def stage_of(system: str) -> str:
        if system == scenarios.SCENARIO_SYSTEM_PROMPT:
            return "scenarios"
        return "dpo-rejected" if system == dpo.REJECTED_SYSTEM_PROMPT else "sft"

    class APIClient(llm_client.LLMClient):
        def __init__(self, cfg, *, run_id: str, effort: str, usage_path: Path, reasoning_path: Path,
                     concurrency: int = 4, post=None, backoff: float = 5.0):
            if cfg.guided_json:
                raise SystemExit("guided_json is a vLLM feature; keep it off")
            self.config, self.run_id, self.effort, self.concurrency, self.backoff = cfg, run_id, effort, concurrency, backoff
            self.usage_path, self.reasoning_path = usage_path, reasoning_path
            self.post = post or http_post(token())
            self.lock = threading.Lock()
            self.fails_in_row = 0

        def _sampling_params(self, temperature=None, max_tokens=None, top_p=None, schema=None) -> dict:
            c = self.config
            return {"temperature": c.temperature if temperature is None else temperature,
                    "top_p": c.top_p if top_p is None else top_p,
                    "max_tokens": c.max_tokens if max_tokens is None else max_tokens}

        def _chat(self, message_batches, sampling_params) -> list[str]:
            with ThreadPoolExecutor(self.concurrency) as ex:
                return list(ex.map(lambda m: self._one(m, sampling_params), message_batches))

        def _append(self, path: Path, rec: dict) -> None:
            with self.lock, path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

        def _one(self, messages: list[dict], sp: dict) -> str:
            system = next((m["content"] for m in messages if m["role"] == "system"), "")
            user = messages[-1]["content"]
            body = {"model": self.config.model, "messages": messages, **sp, "reasoning_effort": self.effort}
            if self.config.seed is not None:
                body["seed"] = self.config.seed
            rec = {"time": datetime.now(timezone.utc).isoformat(), "run": self.run_id, "stage": stage_of(system),
                   "user_sha16": sha16(user)}
            t0, err = time.monotonic(), None
            for attempt in range(1, MAX_ATTEMPTS + 1):
                try:
                    d = self.post(body)
                    break
                except Transient as e:
                    err = str(e)
                    if attempt < MAX_ATTEMPTS:
                        time.sleep(self.backoff * 2 ** (attempt - 1) * (1 + random.random() / 2))
                except RuntimeError as e:          # not transient (bad request, key): stop the run
                    self._append(self.usage_path, {**rec, "attempts": attempt, "status": "error", "error": str(e)[:80]})
                    raise
            else:
                self._append(self.usage_path, {**rec, "attempts": MAX_ATTEMPTS, "status": "failed", "error": err,
                                               "seconds": round(time.monotonic() - t0, 1)})
                with self.lock:
                    self.fails_in_row += 1
                    if self.fails_in_row >= MAX_FAILS_IN_ROW:
                        raise RuntimeError(f"{MAX_FAILS_IN_ROW} calls in a row failed after {MAX_ATTEMPTS} attempts ({err})")
                return ""
            with self.lock:
                self.fails_in_row = 0
            choice = d["choices"][0]
            msg = choice.get("message") or {}
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
            u = d.get("usage") or {}
            self._append(self.usage_path, {
                **rec, "attempts": attempt, "status": "ok", "seconds": round(time.monotonic() - t0, 1),
                "finish_reason": choice.get("finish_reason"), "prompt_tokens": u.get("prompt_tokens"),
                "completion_tokens": u.get("completion_tokens"),
                "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                "content_chars": len(content), "reasoning_chars": len(reasoning)})
            self._append(self.reasoning_path, {
                "run": self.run_id, "stage": rec["stage"], "user_sha16": rec["user_sha16"],
                "content_sha16": sha16(content.strip()), "finish_reason": choice.get("finish_reason"),
                "reasoning": reasoning})
            return content

    return types.SimpleNamespace(APIClient=APIClient, config=config, io_utils=io_utils, schemas=schemas,
                                 run=run, scenarios=scenarios, dpo=dpo, stage_of=stage_of)


def selftest(repo: Path, tmp: Path) -> None:
    """Fake endpoint: order under concurrency, DFM's JSON repair, retry, hard errors, no key in the logs."""
    p = load(repo)
    secret = "sk-selftest-not-a-real-key"
    usage, reasoning = tmp / "usage.jsonl", tmp / "reasoning.jsonl"
    for f in (usage, reasoning):
        f.unlink(missing_ok=True)
    cfg = p.config.LLMSettings(model=MODEL, seed=7, max_retries=4)
    seen, flaky = [], {"n": 0}

    def reply(content, reasoning_text="thinking", finish="stop"):
        return {"choices": [{"message": {"content": content, "reasoning": reasoning_text}, "finish_reason": finish}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 20}}

    def fake(body):
        seen.append(body)
        assert secret not in json.dumps(body)
        user = body["messages"][-1]["content"]
        time.sleep(random.random() / 50)
        if user.startswith("flaky"):
            flaky["n"] += 1
            if flaky["n"] <= 2:
                raise Transient("HTTP 503")
        if user.startswith("bad"):
            raise RuntimeError("HTTP 400: unsupported parameter")
        if user.startswith("long"):
            return reply(None, finish="length")
        if user.startswith("json"):
            return reply('[{"prompt": "ok"}]' if "failed to parse" in user else "not json at all")
        return reply(f"  echo {user}  ")

    c = p.APIClient(cfg, run_id="selftest", effort="high", usage_path=usage, reasoning_path=reasoning,
                    concurrency=4, post=fake, backoff=0)
    assert c.post is fake and getattr(c, "llm", None) is None
    users = [f"u{i}" for i in range(20)]
    out = c.complete_batch([("sys", u) for u in users], temperature=0.7, max_tokens=99)
    assert out == [f"echo {u}" for u in users], "order or stripping"
    b = seen[0]
    assert (b["model"], b["temperature"], b["max_tokens"], b["top_p"], b["reasoning_effort"], b["seed"]) == \
        (MODEL, 0.7, 99, cfg.top_p, "high", 7)
    assert c.complete_json_batch([("sys", "json one"), ("sys", "json two")]) == [[{"prompt": "ok"}]] * 2, "JSON repair"
    assert c.complete_batch([("sys", "flaky one")]) == ["echo flaky one"], "retry"
    assert c.complete_batch([("sys", "long one")]) == [""], "empty content"
    try:
        c.complete_batch([("sys", "bad one")])
        raise AssertionError("a 400 must stop the run")
    except RuntimeError:
        pass
    recs = [json.loads(x) for x in usage.read_text().splitlines()]
    assert {r["stage"] for r in recs} == {"sft"}
    assert next(r for r in recs if r["user_sha16"] == sha16("flaky one"))["attempts"] == 3
    assert next(r for r in recs if r["user_sha16"] == sha16("long one"))["finish_reason"] == "length"
    assert recs[-1]["status"] == "error"
    rs = [json.loads(x) for x in reasoning.read_text().splitlines()]
    assert all(r["reasoning"] == "thinking" for r in rs)
    assert sha16("echo u3") in {r["content_sha16"] for r in rs}
    assert p.stage_of(p.scenarios.SCENARIO_SYSTEM_PROMPT) == "scenarios"
    assert p.stage_of(p.dpo.REJECTED_SYSTEM_PROMPT) == "dpo-rejected"
    dead = p.APIClient(cfg, run_id="selftest", effort="high", usage_path=usage, reasoning_path=reasoning,
                       concurrency=1, post=lambda b: (_ for _ in ()).throw(Transient("HTTP 503")), backoff=0)
    try:
        dead.complete_batch([("sys", f"x{i}") for i in range(MAX_FAILS_IN_ROW)])
        raise AssertionError("repeated failures must stop the run")
    except RuntimeError:
        pass
    text = usage.read_text() + reasoning.read_text()
    assert secret not in text and "Bearer" not in text
    print(f"api_client selftest ok ({len(seen)} fake calls)")
