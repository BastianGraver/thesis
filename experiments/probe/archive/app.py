"""Manual ODIN probe console.

Paste a prompt, fire it k times, read the k responses side by side.
No batching and no scoring — that comes later. Every call is appended to
data/runs/session-YYYYMMDD.jsonl so exploratory poking isn't lost.

Run with:  ../../../.venv/bin/python app.py
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv
from openai import OpenAI

HERE = Path(__file__).resolve().parent
load_dotenv(HERE.parents[1] / ".env")

MODEL = os.getenv("ODIN_MODEL", "odin-2")
BASE_URL = os.getenv("ORDBOGEN_BASE_URL", "https://api.ordbogen.ai/v1")
API_KEY = os.getenv("ORDBOGEN_API_KEY")

MAX_PANELS = 10
RUNS_DIR = HERE / "data" / "runs"

# Placeholder key so the app still starts with an empty .env — probe() reports
# the missing key in the UI rather than crashing at import.
client = OpenAI(api_key=API_KEY or "no-key-set", base_url=BASE_URL)


def _log(record):
    """Append one call to today's JSONL. The archive is write-only — never edit it."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = RUNS_DIR / f"session-{datetime.now().strftime('%Y%m%d')}.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def _call(prompt, instructions, temperature, top_p, sample_idx):
    kwargs = {
        "model": MODEL,
        "input": prompt,
        "temperature": temperature,
        "top_p": top_p,
    }
    if instructions.strip():
        kwargs["instructions"] = instructions

    started = datetime.now(timezone.utc).isoformat()
    try:
        resp = client.responses.create(**kwargs)
    except Exception as exc:
        _log({"ts": started, "sample": sample_idx, "request": kwargs, "error": repr(exc)})
        return None, f"⚠️  {type(exc).__name__}: {exc}"

    _log({
        "ts": started,
        "sample": sample_idx,
        "request": kwargs,
        "response": resp.model_dump(),
    })
    return resp, resp.output_text


def _label(idx, resp):
    """Panel label doubles as the usage footer — keeps the component count down."""
    if resp is None:
        return f"#{idx} · fejlede"
    u = resp.usage
    reasoning = u.output_tokens_details.reasoning_tokens
    return f"#{idx} · {u.output_tokens} ud ({reasoning} reasoning) · {resp.id}"


def probe(prompt, instructions, temperature, top_p, k):
    hidden = [gr.update(visible=False) for _ in range(MAX_PANELS)]

    if not API_KEY:
        return ["**ORDBOGEN_API_KEY mangler i `code/.env`.**", *hidden]
    if not prompt.strip():
        return ["Skriv en prompt først.", *hidden]

    k = int(k)
    with ThreadPoolExecutor(max_workers=k) as pool:
        results = list(pool.map(
            lambda i: _call(prompt, instructions, temperature, top_p, i),
            range(1, k + 1),
        ))

    panels = []
    for i in range(MAX_PANELS):
        if i < k:
            resp, text = results[i]
            panels.append(gr.update(value=text, label=_label(i + 1, resp), visible=True))
        else:
            panels.append(gr.update(visible=False))

    ok = sum(1 for resp, _ in results if resp is not None)
    system_note = "med `instructions`" if instructions.strip() else "bar (ingen systemprompt)"
    status = (
        f"{ok}/{k} kald lykkedes · `{MODEL}` · temp {temperature} · top_p {top_p} · {system_note}"
    )
    return [status, *panels]


with gr.Blocks(title="ODIN probe") as demo:
    gr.Markdown(
        "## ODIN probe — manuel\n"
        "Indsæt én prompt, kør den *k* gange, sammenlign svarene. "
        "Alle kald logges til `data/runs/`."
    )
    with gr.Row():
        with gr.Column(scale=2):
            prompt = gr.Textbox(label="Prompt", lines=6, placeholder="Indsæt prompt her…")
            k = gr.Slider(1, MAX_PANELS, value=5, step=1, label="Antal samples")
            send = gr.Button("Send", variant="primary")
            status = gr.Markdown()
            with gr.Accordion("Parametre", open=False):
                instructions = gr.Textbox(
                    label="instructions (systemprompt) — tom = bar ODIN",
                    lines=3,
                )
                temperature = gr.Slider(
                    0.0, 2.0, value=1.0, step=0.05, label="temperature (API-default 1.0)"
                )
                top_p = gr.Slider(
                    0.0, 1.0, value=0.95, step=0.01, label="top_p (API-default 0.95)"
                )
        with gr.Column(scale=3):
            panels = [
                gr.Textbox(label=f"#{i + 1}", lines=8, visible=False, buttons=["copy"])
                for i in range(MAX_PANELS)
            ]

    gr.on(
        triggers=[send.click, prompt.submit],
        fn=probe,
        inputs=[prompt, instructions, temperature, top_p, k],
        outputs=[status, *panels],
    )


if __name__ == "__main__":
    demo.launch()
