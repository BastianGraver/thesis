"""Probe D — which prefill opens a real thought block, and is the content reasoning?

Probe C (2026-09-21) prefilled '<|channel>thought\\n' on "Hvem er du?" and the
model closed with '</think>', then wrapped its answer in '<answer>…</answer>'
and called itself DeepSeek-R1. So:

  * The chat template's <|channel>thought … <channel|> pair is NOT a generation
    format. The template emits it only for a past assistant message that has
    BOTH reasoning text AND tool_calls — history rendering inherited from the
    Gemma template. enable_thinking only drops '<|think|>' in the system turn.
  * The model's learned format is DeepSeek-R1's: <think>…</think> then
    <answer>…</answer>.

Two things still open, both tested here:

  1. Does the NATIVE '<think>' prefill open a cleaner block than the foreign
     '<|channel>thought' one?
  2. Is the pre-</think> content actual deliberation, or just the answer
     written twice? "Hvem er du?" is trivial, so it cannot tell us. The 09-14
     arithmetic case can: thinking OFF gave a confident wrong 178 with broken
     working; thinking ON gave 17x20 + 17x3 = 391. If real working shows up
     before </think>, Mimir has a usable trace.

Greedy, one generation per cell. Arithmetic answers run longer, so the cap is
higher — at the observed 2.2-2.4 tok/s expect roughly ten minutes total.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "danish-foundation-models/DFM-Mimir"
MAX_NEW = 400

ARITH = "Hvad er 17 gange 23? Forklar hvordan du regner det ud."
IDENT = "Hvem er du?"

# DeepSeek-R1 markers first — those are the ones the model actually emits.
MARKERS = ["<think>", "</think>", "<answer>", "</answer>",
           "<|channel>", "<channel|>", "<|think|>", "<turn|>"]

CELLS = [
    ("D1  native <think> prefill  · ARITHMETIC", ARITH, True,  "<think>\n"),
    ("D2  no prefill, flag only   · ARITHMETIC", ARITH, True,  ""),
    ("D3  foreign <|channel>      · ARITHMETIC", ARITH, True,  "<|channel>thought\n"),
    ("D4  native <think> prefill  · IDENTITY",   IDENT, True,  "<think>\n"),
]


def report(tag, rendered, text):
    print("\n" + "=" * 78)
    print(tag)
    print("=" * 78)
    print("--- prompt tail ---")
    print(repr(rendered[-160:]))
    print("\n--- raw generation, skip_special_tokens=False ---")
    print(text[:1600])
    print("\n--- markers ---")
    print("   " + "  ".join(f"{m}:{text.count(m)}" for m in MARKERS))
    if "</think>" in text:
        head = text.split("</think>")[0]
        print(f"\n   >>> PRE-</think> CONTENT ({len(head)} chars) — is this reasoning?")
        print("   " + head[:600].replace("\n", "\n   "))


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
    model.eval()
    print(f"loaded {MODEL_ID}")
    # Single token => in the vocab as a real marker. Multi-piece => inherited as
    # plain text from post-training data, not as architecture. Either is a finding.
    for m in ["<think>", "</think>", "<answer>", "</answer>", "<|channel>", "<|think|>"]:
        ids = tok.encode(m, add_special_tokens=False)
        print(f"  {m:12} -> {len(ids)} token(s) {'SINGLE' if len(ids) == 1 else 'multi-piece'}")

    for tag, prompt, thinking, prefill in CELLS:
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True, enable_thinking=thinking,
        ) + prefill
        enc = tok(rendered, return_tensors="pt", add_special_tokens=False)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False)
        gen = out[0][enc["input_ids"].shape[-1]:]
        report(tag, rendered, tok.decode(gen, skip_special_tokens=False))

    print("\n" + "=" * 78)
    print("READING IT")
    print("=" * 78)
    print("""  D1 shows working before </think> (17x20+17x3 or similar)
      -> Mimir HAS a usable trace. Splitter keys on <think>/</think>, the
         answer is inside <answer>…</answer>. Mechanism half transfers.
  D1 pre-</think> is just the answer restated
      -> structure without deliberation; report behaviour only and say so.
  D2 produces markers unprompted
      -> no prefill needed at all, the flag is enough on a hard prompt.
  D1 cleaner than D3
      -> confirms the native format; use <think> everywhere.""")


if __name__ == "__main__":
    main()
