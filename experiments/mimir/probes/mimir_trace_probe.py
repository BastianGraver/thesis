"""Does Mimir emit a readable reasoning trace? Three probes, one prompt each.

Background: the 2026-09-14 smoke test set enable_thinking=True on two prompts
and saw no <|channel>thought block. That was n=2 and the open question says
revisit. Two hypotheses, both testable here:

  1. The trace IS generated and thrown away at decode. <|think|>, <|channel>
     and <channel|> are likely registered special tokens, and
     skip_special_tokens=True (the default in pipeline(), and the usual habit
     with batch_decode) strips them silently. Same class of bug as ODIN's
     trace_ok reporting healthy on an empty trace: the check passed because the
     evidence was already gone. EVERY decode here is skip_special_tokens=False.

  2. The thinking trigger is in the wrong turn. enable_thinking puts <|think|>
     in the SYSTEM turn. In Gemma-family templates a thought is usually started
     by prefilling the MODEL's own turn, so the model continues inside a thought
     block. A flag asks; a prefill forces. Probe C prefills.

Marker shapes differ from ODIN and that matters for any splitter:
  ODIN   thought\\n<reasoning>\\n<channel|><answer><turn|>   — one closing delimiter
  Mimir  <|channel>thought\\n…<channel|>                     — matched open/close pair

Run on the HPC. Greedy, one generation per probe, short cap — this is a
format diagnostic, not a measurement. ~3 generations x <=200 tokens at the
observed 2.2-2.4 tok/s is a couple of minutes.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "danish-foundation-models/DFM-Mimir"
PROMPT = "Hvem er du?"          # the documented identity failure
MAX_NEW = 200

MARKERS = ["<|think|>", "<|channel>", "<channel|>", "<|turn>", "<turn|>", "thought"]


def report(tag, rendered, text):
    print("\n" + "=" * 78)
    print(f"PROBE {tag}")
    print("=" * 78)
    print("--- prompt as rendered (tokenize=False) ---")
    print(repr(rendered[-300:]))
    print("\n--- raw generation, skip_special_tokens=False ---")
    print(repr(text[:1200]))
    print("\n--- markers present in the generation ---")
    for m in MARKERS:
        print(f"    {m:14} {text.count(m)}")
    if "<channel|>" in text:
        i = text.find("<channel|>")
        print(f"\n    >>> CLOSING MARKER FOUND at {i} — {i} chars before it look like:")
        print("    " + repr(text[:i][-400:]))


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
    model.eval()
    print(f"loaded {MODEL_ID}")
    print("special tokens:", tok.all_special_tokens)
    # Are the thinking markers even in the vocab? If they tokenise to several
    # pieces they are not special tokens, and hypothesis 1 is dead on arrival.
    for m in ["<|think|>", "<|channel>", "<channel|>"]:
        ids = tok.encode(m, add_special_tokens=False)
        print(f"  {m:12} -> {ids}  ({'single token' if len(ids) == 1 else 'MULTI-PIECE'})")

    msgs = [{"role": "user", "content": PROMPT}]

    def run(rendered):
        enc = tok(rendered, return_tensors="pt", add_special_tokens=False)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False)
        gen = out[0][enc["input_ids"].shape[-1]:]
        return tok.decode(gen, skip_special_tokens=False)

    # A — thinking off. Baseline: what does an ordinary generation look like raw?
    r = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    report("A  thinking OFF", r, run(r))

    # B — thinking on, exactly as the 09-14 test did it, but decoded honestly.
    r = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                enable_thinking=True)
    report("B  thinking ON (flag only)", r, run(r))

    # C — thinking on AND the model's turn prefilled with the channel opener,
    # so the model continues inside a thought block rather than choosing to.
    r2 = r + "<|channel>thought\n"
    report("C  thinking ON + prefilled <|channel>thought", r2, run(r2))

    print("\n" + "=" * 78)
    print("READING THE RESULT")
    print("=" * 78)
    print("""  B has markers            -> hypothesis 1: the 09-14 result was a decode
                              artefact. Fix is skip_special_tokens=False plus a
                              Mimir splitter keyed on the OPEN/CLOSE pair.
  B empty, C has markers   -> hypothesis 2: the trace needs a prefill, not a
                              flag. Mimir has a trace and the mechanism half of
                              the ODIN experiment transfers.
  neither                  -> 09-14 stands on n=3. Run the identity experiment
                              behaviour-only and say so.""")


if __name__ == "__main__":
    main()
