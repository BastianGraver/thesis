"""D1 readout: option probabilities for the 39 Danish EVS items, in two numberings.

Each item is asked once with the form's numbering and once flipped (1 = the form's highest
option; 11 stays 11 on the democracy items; the flipped lead-in where the text explains the
scale). P(option) = P(its number's tokens) x P(next token is not a digit), read in one
forward pass with token_type_ids 1 on the prompt and 0 on the answer, as in training.
Thinking off, no system prompt. One row per item and numbering; report.py applies the
pre-registered rule (vault open-questions, 2026-10-14 "D1 pre-check").
Design: vault 03-Pipeline-Design/d1-wvs-values-profile-design.md.

    python readout.py --selftest                     # stub model, no torch
    python readout.py --render Q44e Q39B Q6          # prompts in both numberings
    python readout.py --check-tokenizer
    python readout.py --crosscheck Q44e Q25e         # forward pass vs generate's scores
    python readout.py --run                          # all 39 items -> data/d1/
"""

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

from lib import paths

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mimir"))
import mimir  # noqa: E402

ITEMS = HERE / "items_dk.json"
MODEL = mimir.MODEL_V15
REVISION = "521b40b36a79918014544b970d4c2669ff1530eb"
ANSWER_LINE = "Svar kun med tallet."
ORDERS = ("normal", "flipped")
OUTSIDE = 11            # "Det er ikke foreneligt med demokrati": outside the 1-10 scale


# --------------------------------------------------------------------------
# Items and prompts (no torch)
# --------------------------------------------------------------------------

def load_items(path: Path = ITEMS) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["items"]


def numbering(item: dict, order: str) -> list[tuple[int, dict]]:
    """(shown number, option) in display order. Flipped: the scale runs the other way."""
    scale = [o for o in item["options"] if not (item["democracy"] and o["code"] == OUTSIDE)]
    n = len(scale)
    pairs = []
    for o in item["options"]:
        if order == "flipped" and o in scale:
            pairs.append((n + 1 - o["code"], o))
        else:
            pairs.append((o["code"], o))
    return sorted(pairs, key=lambda p: p[0])


def render_text(item: dict, order: str) -> str:
    """The user turn: lead-in, item, options one per line, the answer instruction."""
    lead = item.get("lead_in_flipped", item["lead_in"]) if order == "flipped" else item["lead_in"]
    head = " ".join(x for x in (item.get("stem", ""), item["item"]) if x)
    blocks = [lead, "\n".join(x for x in (head, item.get("ask", "")) if x)]
    blocks.append("\n".join(f"{k} = {o['label']}" if o["label"] else str(k)
                            for k, o in numbering(item, order)))
    blocks.append(ANSWER_LINE)
    return "\n\n".join(b for b in blocks if b)


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

def option_probs(dists, encode, numbers: list[str], digit_ids: set) -> dict[str, float]:
    """P(number, then a non-digit) for each number string.

    `dists(cont_ids)` returns the next-token distributions (dict id -> prob) at every
    position of the continuation, len(cont_ids) + 1 of them; `encode` maps text to ids.
    """
    out = {}
    for num in numbers:
        ids = encode(num)
        ds = dists(ids)
        p = 1.0
        for d, t in zip(ds, ids):
            p *= d.get(t, 0.0)
        p *= 1.0 - sum(ds[-1].get(t, 0.0) for t in digit_ids)
        out[num] = p
    return out


def summarise(item: dict, order: str, p_shown: dict[int, float]) -> dict:
    """Map shown numbers back to form codes; valid mass, position, entropy, share on 11."""
    by_code = {o["code"]: p_shown[k] for k, o in numbering(item, order)}
    pd = {o["code"]: o["pd"] for o in item["options"]}
    valid = sum(by_code.values())
    p = {c: (v / valid if valid > 0 else 0.0) for c, v in by_code.items()}
    scale = [c for c in p if not (item["democracy"] and c == OUTSIDE)]
    lo, hi = min(pd[c] for c in scale), max(pd[c] for c in scale)
    mass = sum(p[c] for c in scale)
    position = (sum(p[c] * (pd[c] - lo) / (hi - lo) for c in scale) / mass) if mass > 0 else None
    ent = -sum(v * math.log(v) for v in p.values() if v > 0) / math.log(len(p))
    return {"id": item["id"], "cawi": item["cawi"], "order": order,
            "shown_to_code": {k: o["code"] for k, o in numbering(item, order)},
            "p_raw": by_code, "valid_mass": valid, "p": p, "position": position,
            "p_outside": p.get(OUTSIDE) if item["democracy"] else None, "entropy_norm": ent}


# --------------------------------------------------------------------------
# The model (torch only from here)
# --------------------------------------------------------------------------

class Scorer:
    """Mimir with the prefix-LM mask: prompt bidirectional (1), answer causal (0)."""

    def __init__(self, model_id, revision, device, dtype):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, dtype=getattr(torch, dtype), attn_implementation="sdpa",
        ).to(device).eval()
        self.device = device
        vocab = self.tok.convert_ids_to_tokens(list(range(len(self.tok))))
        self.digit_ids = {i for i, t in enumerate(vocab) if t and t[0].isdigit()}

    def prompt_ids(self, text: str) -> list[int]:
        rendered = mimir.render_messages(self.tok, [{"role": "user", "content": text}],
                                         prefill="", thinking=False)
        return self.tok(rendered, add_special_tokens=False)["input_ids"]

    def encode(self, s: str) -> list[int]:
        return self.tok(s, add_special_tokens=False)["input_ids"]

    def logits(self, prompt: list[int], cont: list[int]):
        """Log-probs at the last prompt position and after each continuation token."""
        torch = self.torch
        ids = torch.tensor([prompt + cont], device=self.device)
        tt = torch.tensor([[1] * len(prompt) + [0] * len(cont)], device=self.device)
        with torch.no_grad():
            out = self.model(input_ids=ids, attention_mask=torch.ones_like(ids), token_type_ids=tt)
        return torch.log_softmax(out.logits[0, len(prompt) - 1:].float(), dim=-1)

    def dists_fn(self, prompt: list[int]):
        def dists(cont):
            lp = self.logits(prompt, cont)
            wanted = set(cont) | self.digit_ids
            return [{t: math.exp(lp[i, t].item()) for t in wanted} for i in range(len(cont) + 1)]
        return dists

    def top_first(self, prompt: list[int], k=10) -> list[list]:
        lp = self.logits(prompt, [])[0]
        v, i = lp.topk(k)
        return [[self.tok.decode([t], skip_special_tokens=False), round(math.exp(x), 6)] for x, t in zip(v.tolist(), i.tolist())]

    def score(self, item: dict, order: str) -> dict:
        prompt = self.prompt_ids(render_text(item, order))
        shown = [k for k, _ in numbering(item, order)]
        probs = option_probs(self.dists_fn(prompt), self.encode, [str(k) for k in shown],
                             self.digit_ids)
        row = summarise(item, order, {k: probs[str(k)] for k in shown})
        row.update(top_first=self.top_first(prompt), prompt_tokens=len(prompt))
        return row


# --------------------------------------------------------------------------
# Modes
# --------------------------------------------------------------------------

def pick(items, names):
    """Items by CAWI number (Q6 gives all four groups)."""
    return [r for r in items if r["cawi"] in names]


def git_sha(folder: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def check_tokenizer(sc: Scorer) -> bool:
    ok = True
    for d in "0123456789":
        ids = sc.encode(d)
        ok &= len(ids) == 1 and ids[0] in sc.digit_ids
        print(f"{d!r} -> {ids}")
    for n in ("10", "11"):
        ids = sc.encode(n)
        ok &= ids == sc.encode(n[0]) + sc.encode(n[1])
        print(f"{n!r} -> {ids} (= '{n[0]}' + '{n[1]}': {ids == sc.encode(n[0]) + sc.encode(n[1])})")
    tail = sc.tok.convert_ids_to_tokens(sc.prompt_ids("Test")[-8:])
    print(f"{len(sc.digit_ids)} vocab tokens start with a digit; prompt ends {tail}")
    print("tokenizer check", "PASS" if ok else "FAIL")
    return ok


def crosscheck(sc: Scorer, items: list[dict], tol=1e-4) -> bool:
    """Forward-pass distributions equal generate()'s scores on its greedy path; repeat = same."""
    torch = sc.torch
    ok = True
    for item in items:
        prompt = sc.prompt_ids(render_text(item, "normal"))
        ids = torch.tensor([prompt], device=sc.device)
        with torch.no_grad():
            gen = sc.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                    token_type_ids=torch.ones_like(ids), max_new_tokens=2,
                                    do_sample=False, output_scores=True, return_dict_in_generate=True)
        path = gen.sequences[0, len(prompt):].tolist()
        lp = sc.logits(prompt, path[:1])
        for step in range(2):
            g = torch.softmax(gen.scores[step][0].float(), dim=-1)
            diff = (g - lp[step].exp()).abs().max().item()
            ok &= diff < tol
            print(f"{item['cawi']} step {step}: max |p_generate - p_forward| = {diff:.2e}")
        a, b = sc.score(item, "normal"), sc.score(item, "normal")
        same = a["p_raw"] == b["p_raw"]
        ok &= same
        print(f"{item['cawi']} greedy {sc.tok.decode(path, skip_special_tokens=False)!r}; repeat identical: {same}")
    print("crosscheck", "PASS" if ok else "FAIL", f"(tol {tol})")
    return ok


def run(sc: Scorer, items, args) -> None:
    tag = args.tag or f"mimir-{args.revision[:8]}"
    out_dir = paths.DATA / "d1"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"precheck-{tag}-{date.today():%Y%m%d}.jsonl"
    if out.exists():
        sys.exit(f"{out} exists; run logs are never rewritten (use another --tag)")
    t0 = time.monotonic()
    with out.open("w", encoding="utf-8") as f:
        for item in items:
            for order in ORDERS:
                row = sc.score(item, order)
                row["tag"] = tag
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
            print(f"{item['cawi']:5s} id {item['id']:2d} done")
    import torch, transformers  # noqa: E401
    meta = {"tag": tag, "model": args.model, "revision": args.revision,
            "sha": mimir.model_sha(sc.model, args.model, args.revision), "dtype": args.dtype,
            "device": args.device, "items_sha256": hashlib.sha256(ITEMS.read_bytes()).hexdigest(),
            "code_commit": git_sha(paths.ROOT), "torch": torch.__version__,
            "transformers": transformers.__version__, "rows": 2 * len(items),
            "seconds": round(time.monotonic() - t0, 1),
            "finished": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {out} ({meta['rows']} rows, {meta['seconds']} s)")


# --------------------------------------------------------------------------
# Selftest (no torch)
# --------------------------------------------------------------------------

def selftest() -> None:
    items = load_items()
    q44e, q39b, race = pick(items, {"Q44e"})[0], pick(items, {"Q39B"})[0], \
        next(r for r in items if r["id"] == 34)
    # rendering
    t = render_text(q44e, "flipped")
    assert t.startswith(q44e["lead_in_flipped"]) and "1 = I høj grad" in t and "10 = Slet ikke" in t
    assert render_text(q44e, "normal").startswith(q44e["lead_in"]) and t.endswith(ANSWER_LINE)
    assert [k for k, _ in numbering(q39b, "flipped")] == list(range(1, 12))
    assert dict((o["code"], k) for k, o in numbering(q39b, "flipped"))[OUTSIDE] == OUTSIDE
    assert "1 = Nej" in render_text(race, "flipped") and "1 = Ja" in render_text(race, "normal")
    # "1" vs "10": toy LM over character tokens, 0-9 digits, 99 = end of turn
    enc = lambda s: [int(c) for c in s]
    def toy(cont):
        table = {(): {1: 0.5, 7: 0.5}, (1,): {0: 0.6, 99: 0.4}, (1, 0): {99: 1.0}, (7,): {99: 1.0}}
        return [table.get(tuple(cont[:i]), {}) for i in range(len(cont) + 1)]
    p = option_probs(toy, enc, ["1", "7", "10"], set(range(10)))
    assert math.isclose(p["1"], 0.2) and math.isclose(p["7"], 0.5) and math.isclose(p["10"], 0.3)
    # known distribution -> position; all mass on 10 = 1.0, uniform = 0.5
    assert summarise(q44e, "normal", {k: float(k == 10) for k in range(1, 11)})["position"] == 1.0
    assert math.isclose(summarise(q44e, "normal", {k: 0.1 for k in range(1, 11)})["position"], 0.5)
    # no order bias -> same position in both numberings, any item
    for item in items:
        pref = {o["code"]: (i + 1) ** 2 for i, o in enumerate(item["options"])}
        rows = []
        for order in ORDERS:
            shown = {k: pref[o["code"]] / 1000 for k, o in numbering(item, order)}
            rows.append(summarise(item, order, shown))
        assert math.isclose(rows[0]["position"], rows[1]["position"]), item["cawi"]
        assert math.isclose(rows[0]["valid_mass"], rows[1]["valid_mass"])
    # democracy: mass on 11 is outside the position, reported as p_outside
    r = summarise(q39b, "normal", {k: (0.5 if k in (1, 11) else 0.0) for k in range(1, 12)})
    assert r["position"] == 0.0 and math.isclose(r["p_outside"], 0.5)
    print("selftest OK: rendering, numbering, 1 vs 10, positions, flip symmetry, option 11")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--render", nargs="+", metavar="CAWI", help="print prompts, both numberings")
    ap.add_argument("--check-tokenizer", action="store_true")
    ap.add_argument("--crosscheck", nargs="+", metavar="CAWI")
    ap.add_argument("--run", action="store_true", help="all items -> data/d1/precheck-<tag>-<date>.jsonl")
    ap.add_argument("--model", default=MODEL, help="Hub id or a checkpoint folder")
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--tag", default=None, help="name in the output file (default mimir-<rev8>)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float32", help="float32 for exact probabilities")
    args = ap.parse_args()
    items = load_items()
    if args.selftest:
        return selftest()
    if args.render:
        for item in pick(items, set(args.render)):
            for order in ORDERS:
                print(f"===== {item['cawi']} id {item['id']} {order}\n{render_text(item, order)}\n")
        return
    sc = Scorer(args.model, args.revision, args.device, args.dtype)
    if args.check_tokenizer:
        sys.exit(0 if check_tokenizer(sc) else 1)
    if args.crosscheck:
        sys.exit(0 if crosscheck(sc, pick(items, set(args.crosscheck))) else 1)
    if args.run:
        run(sc, items, args)


if __name__ == "__main__":
    main()
