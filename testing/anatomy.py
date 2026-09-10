"""Take an ODIN response apart, step by step, so the trace claim is inspectable.

Companion to cot_test.py: that script makes the call, this one dissects what
came back. It reads a SAVED capture and makes NO API call, so it is free to
re-run and gives the same output every time — which is what you want when
walking someone else through the argument.

The claim it demonstrates: `choices[0]` carries the generation TWICE. `message`
is the filtered copy, `logprobs` is the raw one. Step 11 reduces the server's
whole filter to a single line and then executes it to prove it.

Usage:
    python3 anatomy.py                # newest capture, by mtime
    python3 anatomy.py 0              # oldest; any index works
    python3 anatomy.py path/to.json   # a specific capture
"""
import glob, json, os, sys, textwrap
from pathlib import Path

# Resolved from this file, not hardcoded, so the script survives being moved
# and works on a reviewer's checkout.
CAPTURES = Path(__file__).resolve().parents[1] / "experiments/probe/data/verification"

FILES = sorted(glob.glob(str(CAPTURES / "cot-test-*.json")), key=os.path.getmtime)
if not FILES:
    sys.exit(f"no captures in {CAPTURES}\nrun cot_test.py first to make one")
# argv[1] = a path, or an index (-1 = newest). Default newest, chosen by TIME
# not name — response ids are random hex, so sorting by name picks at random.
PATH = FILES[-1]
if len(sys.argv) > 1:
    PATH = sys.argv[1] if not sys.argv[1].lstrip("-").isdigit() else FILES[int(sys.argv[1])]
MARK, TURN = "<channel|>", "<turn|>"

def step(n, t): print(f"\n\033[1m{'='*78}\n STEP {n}. {t}\n{'='*78}\033[0m")
def show(s, n=200): return textwrap.shorten(s.replace("\n", "\\n"), n, placeholder=" …")

import datetime as _dt

d = json.load(open(PATH))
print(f"file: {PATH.split('/')[-1]}")
print(f"saved: {_dt.datetime.fromtimestamp(os.path.getmtime(PATH)):%Y-%m-%d %H:%M:%S}")
print(f"({len(FILES)} captures available; pass a path or an index to pick another)")

step(0, "WHAT WE SENT  (the only unusual part is logprobs)")
print(json.dumps({"model": "odin-2", "messages": [{"role": "user", "content": "Hvis jeg vil …"}],
                  "logprobs": True}, indent=2, ensure_ascii=False))

step(1, "TOP LEVEL of the response")
for k in sorted(d):
    v = d[k]
    kind = f"list[{len(v)}]" if isinstance(v, list) else type(v).__name__
    print(f"  {k:22} {kind:12} {show(str(v), 46)}")

step(2, "choices[0] — FOUR SIBLINGS. Two of them carry the generation.")
ch = d["choices"][0]
for k in sorted(ch):
    v = ch[k]
    kind = f"list[{len(v)}]" if isinstance(v, list) else type(v).__name__
    tag = "  <-- the generation, FILTERED" if k == "message" else \
          "  <-- the generation, RAW" if k == "logprobs" else ""
    print(f"  choices[0].{k:14} {kind:12}{tag}")

step(3, "choices[0].message — this is all the API 'normally' gives you")
for k in sorted(ch["message"]):
    print(f"  message.{k:12} {show(str(ch['message'][k]), 150)}")
print(f"\n  NOTE: no 'reasoning' field. Lukas is right about this part.")
content = ch["message"]["content"]
print(f"  message.content is {len(content)} characters.")

step(4, "choices[0].logprobs — the OUTER list. Streaming buffer chunks.")
lp = ch["logprobs"]
print(f"  type: {type(lp).__name__}, length: {len(lp)} chunks")
print(f"  entries per chunk, first 15: {[len(c['content']) for c in lp[:15]]}")
print("  Chunk sizes are meaningless - they are just where the server flushed.")

step(5, "ONE CHUNK unpacked — note it nests AGAIN under 'content'")
print(f"  logprobs[0] keys: {sorted(lp[0])}")
for j, t in enumerate(lp[0]["content"]):
    print(f"    logprobs[0]['content'][{j}]['token'] = {t['token']!r}")

step(6, "ONE TOKEN ENTRY, in full")
print(json.dumps(lp[0]["content"][0], indent=4, ensure_ascii=False))

step(7, "FLATTEN both levels -> the generation, in order")
toks = [t for c in lp for t in (c.get("content") or [])]
strm = "".join(t["token"] for t in toks)
print(f"  chunks {len(lp)}  ->  tokens {len(toks)}  ->  {len(strm)} characters")
print(f"\n  WRONG (only content[0] of each chunk): {len(lp)} tokens")
print(f"    {show(''.join(c['content'][0]['token'] for c in lp), 90)}")
print(f"  RIGHT (every entry of every chunk):    {len(toks)} tokens")
print(f"    {show(strm, 90)}")

step(8, "FIND THE BOUNDARY the model wrote itself")
i = strm.find(MARK)
acc, m = "", 0
for k, t in enumerate(toks):
    if MARK in acc + t["token"]: m = k; break
    acc += t["token"]
print(f"  {MARK!r} at character {i} of {len(strm)}   (token index {m} of {len(toks)})")

step(9, "THE THREE SEGMENTS")
A, B = strm[:i], strm[i + len(MARK):]
B = B[:-len(TURN)] if B.endswith(TURN) else B
rows = [("A  reasoning ", f"tokens 0..{m-1}", len(A), "NO"),
        ("   <channel|>", f"token {m}", len(MARK), "NO"),
        ("B  answer    ", f"tokens {m+1}..{len(toks)-1}", len(B), "YES"),
        ("   <turn|>   ", "last", len(TURN), "NO")]
print(f"  {'segment':15}{'tokens':22}{'chars':>7}   in message.content?")
for r in rows: print(f"  {r[0]:15}{r[1]:22}{r[2]:>7}   {r[3]}")

step(10, "PROOF: segment B *is* message.content")
print(f"  B == message.content ................. {B.strip() == content.strip()}")
print(f"  segment A appears in message.content .. {A[:150] in content}")
print(f"\n  A ends ....: …{A[-90:]!r}")
print(f"  B begins ..: {B[:90]!r}…")
print(f"  content ...: {content[:90]!r}…")

step(11, "WHAT THE SERVER DID — the entire filter, in one line")
print('  message.content = stream.split("<channel|>")[1].removesuffix("<turn|>").strip()')
print(f"  reproduce it here: {strm.split(MARK)[1].removesuffix(TURN).strip() == content.strip()}")

step(12, "CROSS-CHECK against the server's own token accounting")
u = d["usage"]
print(f"  usage.completion_tokens ........ {u['completion_tokens']}")
print(f"  tokens we rebuilt from logprobs. {len(toks)}   (ratio {len(toks)/u['completion_tokens']:.3f})")
print(f"  -> logprobs covers the WHOLE generation, not just the visible answer.")
r = u.get("completion_tokens_details", {}).get("reasoning_tokens")
print(f"\n  usage.reasoning_tokens ......... {r}  ({r/u['completion_tokens']:.1%} of completion)")
print(f"  tokens before <channel|> ....... {m}  ({m/len(toks):.1%} of stream)")
print("  ^ THE ONE NUMBER THAT DOES NOT RECONCILE. Disclose it; do not hide it.")
