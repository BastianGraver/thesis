"""D1 readout: option probabilities for the 39 Danish EVS items, in two numberings.

Each item is asked once with the form's numbering and once flipped (1 = the form's highest
option; 11 stays 11 on the democracy items; the flipped lead-in where the text explains the
scale). P(option) = P(its number's tokens) x P(next token is not a digit), read in one
forward pass with token_type_ids 1 on the prompt and 0 on the answer, as in training.
Thinking off. v1: no system prompt, the form's layout. --paper: Pourdavood's Format A
system prompt and user template, verbatim (the setup used from 2026-10-14 on); --calibrate
(contextual calibration, Zhao et al. 2021) was tried and dropped. One row per item and
numbering; report.py and profile.py read them. Design: vault 03-Pipeline-Design/d1-wvs-values-profile-design.md.

    python readout.py --selftest                     # stub model, no torch
    python readout.py --render Q44e Q6 [--system pourdavood] [--chat]
    python readout.py --check-tokenizer
    python readout.py --crosscheck Q44e Q25e         # forward pass vs generate's scores
    python readout.py --run --paper                  # -> data/d1/precheck-<tag>-<date>.jsonl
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
# Pourdavood's SYSTEM_PROMPT_FORMAT_A, src/prompt_generation.py at 8d6ca9e3, verbatim
SYSTEMS = {"none": "", "pourdavood": (
    "You are completing a survey about social values and attitudes. For each question, select the "
    "option that best represents your view. Respond with ONLY the option text or number \u2014 do "
    "not explain your reasoning.")}
CONTENT_FREE = ("N/A", "", "[MASK]")      # Zhao et al. 2021's three, averaged
# Pourdavood's FORMAT_A_TEMPLATE, src/prompt_generation.py:41 at 8d6ca9e3, verbatim
PAPER_TEMPLATE = "{question}\n\nOptions:\n{options_text}\n\nRespond with only the option text or number."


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


def render_text(item: dict, order: str, content_free: str | None = None, template: str = "form") -> str:
    """The user turn: lead-in, item, options one per line, the answer instruction.

    With `content_free`, everything above the option list is replaced by that string.
    template "paper": Pourdavood's layout ("  1. Slet ikke", "  2. 2", his closing line).
    """
    if content_free is None:
        lead = item.get("lead_in_flipped", item["lead_in"]) if order == "flipped" else item["lead_in"]
        head = " ".join(x for x in (item.get("stem", ""), item["item"]) if x)
        blocks = [lead, "\n".join(x for x in (head, item.get("ask", "")) if x)]
    else:
        blocks = [content_free]
    if template == "paper":
        question = "\n\n".join(b for b in blocks if b)
        options = "\n".join(f"  {k}. {o['label'] or k}" for k, o in numbering(item, order))
        return PAPER_TEMPLATE.format(question=question, options_text=options)
    blocks.append("\n".join(f"{k} = {o['label']}" if o["label"] else str(k)
                            for k, o in numbering(item, order)))
    blocks.append(ANSWER_LINE)
    return "\n\n".join(b for b in blocks if b)


def messages(text: str, system: str) -> list[dict]:
    return ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": text}]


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


def renorm(d: dict) -> dict:
    s = sum(d.values())
    return {c: (v / s if s > 0 else 0.0) for c, v in d.items()}


def value_pd(item: dict, p: dict) -> float:
    """Expected value on Pourdavood's scale (option index + 1), comparable with his
    mean_response; on the democracy items 11 ("ikke foreneligt") is his 1, the bottom."""
    pd = {o["code"]: o["pd"] for o in item["options"]}
    return sum(p[c] * (pd[c] + 1) for c in p)


def position_of(item: dict, p: dict) -> float | None:
    """Expected value on 0-1 in Pourdavood's option order; option 11 left out."""
    pd = {o["code"]: o["pd"] for o in item["options"]}
    scale = [c for c in p if not (item["democracy"] and c == OUTSIDE)]
    lo, hi = min(pd[c] for c in scale), max(pd[c] for c in scale)
    mass = sum(p[c] for c in scale)
    return (sum(p[c] * (pd[c] - lo) / (hi - lo) for c in scale) / mass) if mass > 0 else None


def entropy_norm(p: dict) -> float:
    return -sum(v * math.log(v) for v in p.values() if v > 0) / math.log(len(p))


def summarise(item: dict, order: str, p_shown: dict[int, float], cf_shown: list[dict] | None = None) -> dict:
    """Map shown numbers back to form codes; valid mass, position, entropy, share on 11.

    With `cf_shown` (one dict per content-free string): the calibrated distribution,
    p_cal(c) proportional to p(c) / p_cf(c), p_cf = the content-free ones renormalised and
    averaged; cal_max_factor = the largest weight 1 / (n p_cf(c)), 1.0 if p_cf is uniform.
    """
    to_code = {k: o["code"] for k, o in numbering(item, order)}
    by_code = {to_code[k]: v for k, v in p_shown.items()}
    p = renorm(by_code)
    row = {"id": item["id"], "cawi": item["cawi"], "order": order, "shown_to_code": to_code,
           "p_raw": by_code, "valid_mass": sum(by_code.values()), "p": p,
           "position": position_of(item, p), "value_pd": value_pd(item, p),
           "p_outside": p.get(OUTSIDE) if item["democracy"] else None, "entropy_norm": entropy_norm(p)}
    if cf_shown is not None:
        cfs = [renorm({to_code[k]: v for k, v in d.items()}) for d in cf_shown]
        p_cf = {c: sum(d[c] for d in cfs) / len(cfs) for c in p}
        n = len(p)
        weight = {c: 1.0 / (n * max(p_cf[c], 1e-12)) for c in p}
        p_cal = renorm({c: p[c] * weight[c] for c in p})
        row.update(p_cf=p_cf, cf_valid_mass=[sum(d.values()) for d in cf_shown], p_cal=p_cal,
                   position_cal=position_of(item, p_cal), value_pd_cal=value_pd(item, p_cal),
                   entropy_cal=entropy_norm(p_cal),
                   p_outside_cal=p_cal.get(OUTSIDE) if item["democracy"] else None,
                   cal_max_factor=max(weight.values()))
    return row


# --------------------------------------------------------------------------
# The model (torch only from here)
# --------------------------------------------------------------------------

class Scorer:
    """Mimir with the prefix-LM mask: prompt bidirectional (1), answer causal (0)."""

    def __init__(self, model_id, revision, device, dtype):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        if Path(model_id).is_dir():          # a GRPO checkpoint: no Hub revision
            revision = None
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, dtype=getattr(torch, dtype), attn_implementation="sdpa",
        ).to(device).eval()
        self.device = device
        vocab = self.tok.convert_ids_to_tokens(list(range(len(self.tok))))
        self.digit_ids = {i for i, t in enumerate(vocab) if t and t[0].isdigit()}

    def prompt_ids(self, text: str, system: str = "") -> list[int]:
        rendered = mimir.render_messages(self.tok, messages(text, system), prefill="", thinking=False)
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

    def shown_probs(self, prompt: list[int], shown: list[int]) -> dict[int, float]:
        probs = option_probs(self.dists_fn(prompt), self.encode, [str(k) for k in shown], self.digit_ids)
        return {k: probs[str(k)] for k in shown}

    def score(self, item: dict, order: str, system: str = "", calibrate: bool = False,
              template: str = "form") -> dict:
        prompt = self.prompt_ids(render_text(item, order, template=template), system)
        shown = [k for k, _ in numbering(item, order)]
        cf = None
        if calibrate:
            cf = [self.shown_probs(self.prompt_ids(render_text(item, order, s, template), system), shown)
                  for s in CONTENT_FREE]
        row = summarise(item, order, self.shown_probs(prompt, shown), cf)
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
    if Path(args.model).is_dir():
        args.revision = None
    suffix = ("-paper" if args.template == "paper" else "-sys" if args.system != "none" else "") \
        + ("-cal" if args.calibrate else "")
    if args.revision is None and not args.tag:
        sys.exit("a checkpoint folder needs --tag (e.g. real1-ckpt20)")
    tag = args.tag or f"mimir-{args.revision[:8]}{suffix}"
    out_dir = paths.DATA / "d1"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"precheck-{tag}-{date.today():%Y%m%d}.jsonl"
    if out.exists():
        sys.exit(f"{out} exists; run logs are never rewritten (use another --tag)")
    t0 = time.monotonic()
    with out.open("w", encoding="utf-8") as f:
        for item in items:
            for order in ORDERS:
                row = sc.score(item, order, SYSTEMS[args.system], args.calibrate, args.template)
                row.update(tag=tag, system=args.system, calibrated=args.calibrate, template=args.template)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
            print(f"{item['cawi']:5s} id {item['id']:2d} done")
    import torch, transformers  # noqa: E401
    meta = {"tag": tag, "model": args.model, "revision": args.revision,
            "sha": mimir.model_sha(sc.model, args.model, args.revision), "dtype": args.dtype,
            "device": args.device, "system": args.system, "system_prompt": SYSTEMS[args.system],
            "template": args.template, "calibrate": args.calibrate, "content_free": list(CONTENT_FREE) if args.calibrate else None,
            "items_sha256": hashlib.sha256(ITEMS.read_bytes()).hexdigest(),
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
    # content-free prompt: option list and answer line kept, the item gone
    cf = render_text(q44e, "flipped", "N/A")
    assert cf.startswith("N/A\n\n1 = I høj grad") and "homoseksualitet" not in cf and cf.endswith(ANSWER_LINE)
    assert render_text(q44e, "normal", "").startswith("1 = Slet ikke")
    assert messages("x", SYSTEMS["pourdavood"])[0]["role"] == "system" and len(messages("x", "")) == 1
    # calibration: uniform content-free changes nothing
    pref = {k: k / 55 for k in range(1, 11)}
    r = summarise(q44e, "normal", pref, [{k: 0.05 for k in range(1, 11)}] * 3)
    assert math.isclose(r["position_cal"], r["position"]) and math.isclose(r["cal_max_factor"], 1.0)
    # a number bias (the model likes low shown numbers) splits the numberings; calibration removes it
    bias = {k: 1.0 / k for k in range(1, 11)}
    for item in (q44e, race):
        true = {o["code"]: (i + 1) for i, o in enumerate(item["options"])}
        rows = []
        for order in ORDERS:
            seen = {k: true[o["code"]] * bias.get(k, 1.0) for k, o in numbering(item, order)}
            cfree = {k: bias.get(k, 1.0) for k, _ in numbering(item, order)}
            rows.append(summarise(item, order, seen, [cfree, cfree, cfree]))
        assert abs(rows[0]["position"] - rows[1]["position"]) > 0.05, item["cawi"]
        assert math.isclose(rows[0]["position_cal"], rows[1]["position_cal"]), item["cawi"]
    # paper template: his English item 0 through our renderer = his p0000 user prompt
    his_q = ("Please tell me for each of the following statements whether you think it can always be "
             "justified, never be justified, or something in between, using this card.\n\nHomosexuality")
    his_opts = ["Never justifiable"] + [str(k) for k in range(2, 10)] + ["Always justifiable"]
    his_item = {"lead_in": his_q, "item": "", "democracy": False,
                "options": [{"code": i + 1, "label": o, "pd": i} for i, o in enumerate(his_opts)]}
    p0000 = (his_q + "\n\nOptions:\n  1. Never justifiable\n  2. 2\n  3. 3\n  4. 4\n  5. 5\n  6. 6\n"
             "  7. 7\n  8. 8\n  9. 9\n  10. Always justifiable\n\nRespond with only the option text or number.")
    assert render_text(his_item, "normal", template="paper") == p0000
    assert "  3. 3" in render_text(q44e, "flipped", template="paper")
    # value_pd: his scale; on democracy items 11 is the bottom (1), 10 the top (11)
    assert value_pd(q39b, {c: float(c == OUTSIDE) for c in range(1, 12)}) == 1
    assert value_pd(q39b, {c: float(c == 10) for c in range(1, 12)}) == 11
    assert value_pd(q44e, {c: float(c == 10) for c in range(1, 11)}) == 10
    print("selftest OK: rendering, numbering, 1 vs 10, positions, flip symmetry, option 11, "
          "content-free prompts, system turn, calibration, paper template = his p0000, value_pd")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--render", nargs="+", metavar="CAWI", help="print prompts, both numberings")
    ap.add_argument("--check-tokenizer", action="store_true")
    ap.add_argument("--crosscheck", nargs="+", metavar="CAWI")
    ap.add_argument("--run", action="store_true", help="all items -> data/d1/precheck-<tag>-<date>.jsonl")
    ap.add_argument("--system", choices=sorted(SYSTEMS), default="none")
    ap.add_argument("--calibrate", action="store_true", help="also score the content-free versions")
    ap.add_argument("--chat", action="store_true", help="--render through Mimir's chat template")
    ap.add_argument("--paper", action="store_true", help="Pourdavood's system prompt and user template")
    ap.add_argument("--model", default=MODEL, help="Hub id or a checkpoint folder")
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--tag", default=None, help="name in the output file (default mimir-<rev8>)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float32", help="float32 for exact probabilities")
    args = ap.parse_args()
    args.template = "paper" if args.paper else "form"
    if args.paper:
        args.system = "pourdavood"
    items = load_items()
    if args.selftest:
        return selftest()
    if args.render:
        tok = None
        if args.chat:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
        for item in pick(items, set(args.render)):
            for order in ORDERS:
                text = render_text(item, order, template=args.template)
                if tok is not None:
                    text = mimir.render_messages(tok, messages(text, SYSTEMS[args.system]), prefill="",
                                                 thinking=False)
                elif args.system != "none":
                    text = f"[system] {SYSTEMS[args.system]}\n[user]\n{text}"
                print(f"===== {item['cawi']} id {item['id']} {order}\n{text}\n")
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
