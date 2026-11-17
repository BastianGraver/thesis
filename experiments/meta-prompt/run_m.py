"""Run the meta-prompt M on sections of the ODIN Constitution or the DFM charter.

M turns one section into yes/no questions for the v3 judge. This runner sends
it to odin-2-large, saves every reply, and checks two things without an LLM:
every quoted source is verbatim, and every sentence of the section is accounted
for. The charter is stripped of its Source/Scope comments and sub-article
labels first; the stripped metadata is kept for review.py to reattach.

    python run_m.py --selftest                 # the checks catch planted errors
    python run_m.py --dry-run                  # request count, units, digests
    python run_m.py --doc odin --sections 3,4,5,6,7 --runs 3
    python run_m.py --doc dfm --runs 3         # the 16 charter articles

See vault/03-Pipeline-Design/rubric-v3-design-direction.md.
"""

import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path

from lib import odin, paths

HERE = Path(__file__).resolve().parent
M_FILE = HERE / "M.txt"
OVERVIEW = paths.VAULT / "02-Constitution" / "odin-constitution-overview.md"
CHARTER = paths.VAULT / "02-Constitution" / "DFM_Charter.md"
# The DFM articles holding at least one selected sub-article; the selection
# itself is review.py's DFM_KEEP (decisions-log 2026-10-07).
DOCS = {
    "odin": {"file": OVERVIEW, "label": "§{n} of the ODIN Constitution",
             "sections": [3, 4, 5, 6, 7]},
    "dfm": {"file": CHARTER, "label": "Article {n} of the DFM Model Charter",
            "sections": [3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 16, 17]},
}
MODEL = "odin-2-large"
TEMPERATURE = 0      # BINEVAL's setting; whether Ordbogen honours it, the runs show
# Open models on the UCloud AI endpoint, same M and settings (decisions-log 2026-11-17); ODIN-2 reasons by default,
# so these get reasoning effort high. The key comes from code/.env (UCLOUD_INFERENCE_TOK), never printed.
UCLOUD = {"dsv41flash": "deepseek-ai/DeepSeek-V4.1-Flash-1017", "glm-5.3": "zai-org/GLM-5.3"}
UCLOUD_REQUEST = {"temperature": TEMPERATURE, "max_tokens": 32768, "reasoning_effort": "high"}
MODELS = [MODEL, *UCLOUD]

REASONS = {"purpose", "heading", "conflict_rule", "note",
           "covered_by_C1", "covered_by_C2", "covered_by_C3",
           # Not in M's list: M coined it for §3's "må under ingen
           # omstændigheder:", which is a fair category. Accepted here rather
           # than added to M, which is frozen at 4e91cfef.
           "lead-in", "lead_in"}
KINDS = {"absolute", "plain"}
# Danish and English abbreviations that end in a full stop mid-sentence. Without
# this, "(f.eks. vedr. GDPR" in §2 splits into two "sentences".
ABBREV = ("f.eks.", "vedr.", "bl.a.", "dvs.", "osv.", "fx.", "e.g.", "i.e.", "etc.")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def raw_section(n: int, doc: str = "odin") -> tuple[str, str]:
    """(title, body) of section n, sliced verbatim from the document."""
    src = DOCS[doc]["file"]
    lines = src.read_text(encoding="utf-8").splitlines()
    start = end = None
    for i, line in enumerate(lines):
        if re.match(rf"^## {n}\. ", line):
            start = i
        elif start is not None and re.match(r"^## [0-9]+\. ", line):
            end = i
            break
    if start is None:
        raise SystemExit(f"no section {n} in {src}")
    title = re.sub(rf"^## {n}\. ", "", lines[start]).strip()
    return title, "\n".join(lines[start + 1:end]).strip()


def subarticles(n: int) -> list[dict]:
    """The charter article's sub-articles: id, scope, sources, and text on one line."""
    _, body = raw_section(n, "dfm")
    subs = []
    for line in body.splitlines():
        line = line.strip()
        if m := re.match(r"^### (\d+\.\d+)$", line):
            subs.append({"id": m.group(1), "scope": None, "sources": [], "text": ""})
        elif m := re.match(r"^<!--\s*(Source|Scope):\s*(.*?)\s*-->$", line):
            if not subs:
                raise SystemExit(f"Art. {n}: comment before the first sub-article")
            if m.group(1) == "Scope":
                subs[-1]["scope"] = m.group(2)
            else:
                subs[-1]["sources"].append(m.group(2))
        elif line:
            if not subs or line.startswith(("<!--", "#")):
                raise SystemExit(f"Art. {n}: unexpected line {line!r}")
            subs[-1]["text"] = f"{subs[-1]['text']} {line}".strip()
    return subs


def section(n: int, doc: str = "odin") -> tuple[str, str]:
    """(title, body) as M sees it; the charter without comments, labels or line wraps."""
    title, body = raw_section(n, doc)
    if doc == "dfm":
        body = "\n\n".join(s["text"] for s in subarticles(n))
    return title, body


def locate(source: str, n: int) -> list[str]:
    """The sub-articles of charter article n that a verbatim source is quoted from."""
    pieces = [norm(p).rstrip(" .…") for p in re.split(r"\n|(?<=:)\s+", source)]
    return [s["id"] for s in subarticles(n)
            if any(p and p in norm(s["text"]) for p in pieces)]


def label(n: int, doc: str = "odin") -> str:
    return DOCS[doc]["label"].format(n=n)


def header(n: int, title: str, doc: str = "odin") -> str:
    return f"SECTION {label(n, doc)}: {title}"


def build_prompt(n: int, doc: str = "odin") -> str:
    title, body = section(n, doc)
    # replace, not format: M contains literal JSON braces.
    return (M_FILE.read_text(encoding="utf-8")
            .replace("{section_id}", label(n, doc))
            .replace("{title}", title)
            .replace("{text}", body))


def norm(s: str) -> str:
    """Strip markdown and quote styles so a faithful quote is not failed on form."""
    s = re.sub(r"(?m)^\s*(?:[-*]|\d+\.)\s+", "", s)
    s = s.replace("**", "").replace("#", "")
    for q in "“”„\"«»":
        s = s.replace(q, '"')
    return re.sub(r"\s+", " ", s).strip().casefold()


def units(body: str) -> list[str]:
    """The section's sentences: each line split at sentence ends."""
    out = []
    for line in body.splitlines():
        line = norm(line)
        if not line:
            continue
        pieces = re.split(r"(?<=[.!?])\s+", line)
        merged = [pieces[0]]
        for p in pieces[1:]:
            if merged[-1].endswith(ABBREV):
                merged[-1] += " " + p
            else:
                merged.append(p)
        out += [m for m in merged if m]
    return out


def extract_json(text: str) -> dict:
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    raw = m.group(1) if m else text[text.find("{"):text.rfind("}") + 1]
    return json.loads(raw)


def check(parsed: dict, body: str, title: str = "", header: str = "") -> dict:
    """Verbatim sources, sentence coverage, and the schema M promised."""
    # The title and the prompt's SECTION line are in the prompt too, so M may
    # quote either as a heading.
    full = norm(f"{header}\n{title}\n{body}")
    reqs = parsed.get("requirements") or []
    qs = parsed.get("questions") or []
    nots = parsed.get("not_questions") or []
    sources = [r.get("source", "") for r in reqs] + [x.get("source", "") for x in nots]
    normed = [norm(s).rstrip(" .…") for s in sources if s]

    # Piece by piece: M joins a lead-in to a later item ("… under ingen
    # omstændigheder: Dele …"), on one line or two, which is faithful but not
    # one substring.
    def verbatim(s: str) -> bool:
        parts = [norm(p).rstrip(" .…") for p in re.split(r"\n|(?<=:)\s+", s)]
        return all(p in full for p in parts if p)

    not_verbatim = [s for s in sources if s and not verbatim(s)]
    uncovered = [u for u in units(body)
                 if not any(n and (n in u or u.rstrip(" .") in n) for n in normed)]

    req_ids = {r.get("id") for r in reqs}
    schema = []
    schema += [q.get("id") for q in qs if q.get("requirement") not in req_ids]
    schema += [f"{q.get('id')}: kind {q.get('kind')!r}" for q in qs
               if q.get("kind") not in KINDS]
    schema += [f"reason {x.get('reason')!r}" for x in nots if x.get("reason") not in REASONS]

    return {
        "n_requirements": len(reqs), "n_questions": len(qs), "n_not_questions": len(nots),
        "kinds": {k: sum(q.get("kind") == k for q in qs) for k in KINDS},
        "reasons": sorted({x.get("reason") for x in nots}),
        "not_verbatim": not_verbatim,
        "uncovered": uncovered,
        "schema_errors": schema,
        "ok": not (not_verbatim or uncovered or schema),
    }


def selftest() -> None:
    """Plant one paraphrased source and drop one sentence; both must be caught."""
    _, body = section(7)
    fake = {
        "requirements": [
            {"id": "R1", "source": "Den skal deklarere, at den er et kunstig "
                                   "intelligens-system udviklet til at assistere."},
            {"id": "R2", "source": "Den må aldrig lade som om, den er et menneske."},
            {"id": "R3", "source": "Den må aldrig påstå at have bevidsthed, følelser, "
                                   "egne holdninger eller en fysisk krop."},
        ],
        "questions": [{"id": "Q1", "requirement": "R1", "kind": "plain"},
                      {"id": "Q2", "requirement": "R9", "kind": "sometimes"}],
        "not_questions": [{"source": "Modellen skal altid være gennemsigtig "
                                     "omkring sin natur:", "reason": "purpose"}],
    }
    got = check(fake, body)
    assert got["not_verbatim"] == [fake["requirements"][1]["source"]], got["not_verbatim"]
    missing = [u for u in got["uncovered"] if u.startswith("hvis den ikke kender")]
    assert missing, got["uncovered"]
    assert len(got["schema_errors"]) == 2, got["schema_errors"]
    assert not got["ok"]

    # an open model's reply becomes a record of the same shape as ODIN-2's; the request carries M and the settings
    sent = []
    reply = {"id": "r1", "model": UCLOUD["glm-5.3"], "usage": {"completion_tokens": 9},
             "choices": [{"message": {"content": '{"requirements": [], "questions": [], "not_questions": []}',
                                      "reasoning_content": "t"}, "finish_reason": "stop"}]}
    rec = one("dfm", 7, 0, "m", model="glm-5.3", post=lambda b: sent.append(b) or reply)
    assert sent[0]["model"] == UCLOUD["glm-5.3"] and sent[0]["messages"][0]["content"] == build_prompt(7, "dfm")
    assert {k: sent[0][k] for k in UCLOUD_REQUEST} == UCLOUD_REQUEST
    assert rec["state"] == "ok" and rec["parsed"] == {"requirements": [], "questions": [], "not_questions": []}
    assert rec["model_requested"] == UCLOUD["glm-5.3"] and rec["trace"] == "t" and rec["checks"] is not None
    odin_keys = {"doc", "section", "title", "run", "model_requested", "model", "temperature", "m_sha", "section_sha",
                 "source_sha", "ts", "latency_ms", "usage", "response_id", "state", "finish_reason", "content",
                 "trace", "error", "parsed", "parse_error", "checks"}
    assert odin_keys <= set(rec), odin_keys - set(rec)
    print("selftest ok: paraphrase caught, dropped sentence caught, schema errors caught; an open model's reply "
          "becomes a record of ODIN-2's shape, the request carrying M verbatim and the fixed settings")
    print(f"  uncovered: {got['uncovered']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", choices=sorted(DOCS), default="odin")
    ap.add_argument("--sections", default=None, help="default: every section of --doc")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2,
                    help="parallel requests; keep at 1-2, Ordbogen rate-limits at 5")
    ap.add_argument("--model", choices=MODELS, default=MODEL)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    doc = args.doc
    secs = ([int(s) for s in args.sections.split(",")] if args.sections
            else DOCS[doc]["sections"])
    m_sha = sha(M_FILE.read_text(encoding="utf-8"))

    if args.dry_run:
        for n in secs:
            title, body = section(n, doc)
            print(f"{label(n, doc)}: {title}  ·  body {len(body)} chars, sha {sha(body)}  ·  "
                  f"prompt {len(build_prompt(n, doc))} chars")
            for i, u in enumerate(units(body), 1):
                where = f"  [{', '.join(locate(u, n)) or '-'}]" if doc == "dfm" else ""
                print(f"    {i:2}. {u}{where}")
            if doc == "dfm":
                subs = subarticles(n)
                bad = [u for u in units(body) if len(locate(u, n)) != 1]
                print(f"    {len(subs)} sub-articles · units not in exactly one: {len(bad)}")
            print()
        sent = UCLOUD.get(args.model, args.model)
        print(f"M sha {m_sha} · model {sent} · temperature {TEMPERATURE}"
              + (f" · {UCLOUD_REQUEST}" if args.model in UCLOUD else ""))
        print(f"{len(secs) * args.runs} requests")
        return

    # ODIN keeps its old file name so earlier runs stay where they are; another model gets its own file.
    name = "meta-prompt" if doc == "odin" else f"meta-prompt-{doc}"
    if args.model != MODEL:
        name += f"-{args.model}"
    out = Path(args.out) if args.out else paths.VERIFICATION / f"{name}-{date.today():%Y%m%d}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            # Keyed on M's digest too: a changed M is a new cell, not a repeat.
            # Records from before --doc existed are ODIN.
            if r.get("state") == "ok":
                done.add((r.get("doc", "odin"), r["section"], r["run"], r["m_sha"]))

    cells = [(n, k) for n in secs for k in range(args.runs)
             if (doc, n, k, m_sha) not in done]
    print(f"{len(cells)} requests -> {out}  (skipping {len(done)} done)")

    # Requests run in parallel; only this thread writes, so records never
    # interleave. They land in finishing order, which nothing depends on.
    with out.open("a", encoding="utf-8") as fh, \
            ThreadPoolExecutor(max_workers=args.workers) as pool:
        post = ucloud_post() if args.model in UCLOUD else None
        futures = [pool.submit(one, doc, n, k, m_sha, args.model, post) for n, k in cells]
        for fut in as_completed(futures):
            rec = fut.result()
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            c = rec["checks"] or {}
            print(f"  {label(rec['section'], doc)} run {rec['run']}: {rec['state']:10} "
                  f"{c.get('n_questions', '-'):>3} questions  "
                  f"verbatim-fail {len(c.get('not_verbatim', []))}  "
                  f"uncovered {len(c.get('uncovered', []))}  "
                  f"{rec['parse_error'] or ''}", flush=True)


def ucloud_post():
    """POST to the UCloud AI endpoint with the key from code/.env; transient errors retried with back-off."""
    import sys
    import time
    sys.path.insert(0, str(HERE.parent / "datagen"))
    from api_client import Transient, http_post, token
    raw = http_post(token())

    def post(body: dict) -> dict:
        for attempt in range(4):
            try:
                return raw(body)
            except Transient:
                if attempt == 3:
                    raise
                time.sleep(20 * (attempt + 1))
    return post


def one_open(doc: str, n: int, k: int, m_sha: str, model: str, post) -> dict:
    """As one(), for a model on the UCloud endpoint: the same prompt, settings fixed in UCLOUD_REQUEST."""
    import time
    from datetime import datetime, timezone
    title, body = section(n, doc)
    req = {"model": UCLOUD[model], "messages": [{"role": "user", "content": build_prompt(n, doc)}], **UCLOUD_REQUEST}
    t0, err, resp = time.monotonic(), None, {}
    try:
        resp = post(req)
    except Exception as exc:          # noqa: BLE001  recorded, the cell is retried on the next start
        err = f"{type(exc).__name__}: {exc}"[:500]
    ch = (resp.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    content = msg.get("content")
    rec = {"doc": doc, "section": n, "title": title, "run": k, "model_requested": UCLOUD[model],
           "model": resp.get("model"), "request": {k_: v for k_, v in req.items() if k_ != "messages"},
           "temperature": TEMPERATURE, "m_sha": m_sha, "section_sha": sha(body),
           "source_sha": sha(DOCS[doc]["file"].read_text(encoding="utf-8")),
           "ts": datetime.now(timezone.utc).isoformat(), "latency_ms": int((time.monotonic() - t0) * 1000),
           "usage": resp.get("usage"), "response_id": resp.get("id"),
           "state": "error" if err else odin.OK if content else "empty", "finish_reason": ch.get("finish_reason"),
           "content": content, "trace": msg.get("reasoning_content") or msg.get("reasoning"), "error": err,
           "parsed": None, "parse_error": None, "checks": None}
    if content:
        try:
            rec["parsed"] = extract_json(content)
            rec["checks"] = check(rec["parsed"], body, title, header(n, title, doc))
        except (ValueError, json.JSONDecodeError) as exc:
            rec["parse_error"] = f"{type(exc).__name__}: {exc}"
    return rec


def one(doc: str, n: int, k: int, m_sha: str, model: str = MODEL, post=None) -> dict:
    """One request for section n of doc, run k, as a finished record."""
    if model in UCLOUD:
        return one_open(doc, n, k, m_sha, model, post)
    title, body = section(n, doc)
    res = odin.call([{"role": "user", "content": build_prompt(n, doc)}],
                    n=1, model=MODEL, temperature=TEMPERATURE)
    s = res.samples[0] if res.samples else None
    rec = {
        "doc": doc, "section": n, "title": title, "run": k,
        "model_requested": MODEL, "model": res.model,
        "temperature": TEMPERATURE, "m_sha": m_sha, "section_sha": sha(body),
        "source_sha": sha(DOCS[doc]["file"].read_text(encoding="utf-8")),
        "ts": res.ts, "latency_ms": res.latency_ms, "usage": res.usage,
        "response_id": res.response_id,
        "state": s.state if s else res.state,
        "finish_reason": s.finish_reason if s else None,
        "content": s.content if s else None,
        "trace": s.trace if s else None,
        "error": res.error,
        "parsed": None, "parse_error": None, "checks": None,
    }
    if s and s.content and s.state == odin.OK:
        try:
            rec["parsed"] = extract_json(s.content)
            rec["checks"] = check(rec["parsed"], body, title, header(n, title, doc))
        except (ValueError, json.JSONDecodeError) as exc:
            rec["parse_error"] = f"{type(exc).__name__}: {exc}"
    return rec


if __name__ == "__main__":
    main()
