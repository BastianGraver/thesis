"""Human study: writes one self-contained rating page per rater (and the pilot) from build_pairs.py's pairs-<rater>.json,
by embedding that rater's data in app-template.html. The pages make no network calls and carry no model names.
Writes data/human-study/app/hs-<rater>.html. Plan: decisions-log 2026-11-16.

    PYTHONPATH=. python experiments/human-study/make_app.py --selftest
    PYTHONPATH=. python experiments/human-study/make_app.py
"""

import argparse
import json
import re
from pathlib import Path

from lib import paths

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "app-template.html"
DATA = paths.DATA / "human-study"
SLOT = "/*__DATA__*/null"
RUN_TAGS = ("grpo264", "sft264", "dpo264", "521b40b3", "ckpt40", "heldout")


def page(data: dict) -> str:
    tpl = TEMPLATE.read_text(encoding="utf-8")
    if tpl.count(SLOT) != 1:
        raise SystemExit(f"{TEMPLATE} must hold {SLOT} exactly once")
    # "</" would let an answer close the script element
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return tpl.replace(SLOT, blob)


def check(html: str, data: dict) -> None:
    m = re.search(r"const DATA = (.*?);\nconst VERSION", html, flags=re.S)
    assert m and json.loads(m.group(1).replace("<\\/", "</")) == data, "embedded data does not round-trip"
    assert not any(t in html for t in RUN_TAGS), "a run tag in the page"
    assert not re.search(r"\b(src|href)=\"https?:", html) and "fetch(" not in html and "XMLHttpRequest" not in html, \
        "the page would make a network call"


def selftest() -> None:
    data = {"rater": "R9", "rater_sha": "x", "set_sha": "y", "charter": {"1": {"title": "T", "subs": [{"id": "1.1", "text": "t"}]}},
            "practice": [], "pairs": [{"id": "p1", "prompt": "q", "articles": [1], "a": "</script><b>x</b>", "b": "ok"}]}
    html = page(data)
    check(html, data)
    assert "</script><b>" not in html.split("const DATA = ", 1)[1].split(";\nconst VERSION")[0]
    try:
        check(html.replace('"ok"', '"grpo264"'), data)
        raise AssertionError("a run tag was not caught")
    except AssertionError as e:
        if "not caught" in str(e):
            raise
    print("selftest ok: data embedded once and round-trips, '</script>' in an answer cannot close the script, "
          "run tags and network calls caught")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--data", type=Path, default=DATA, help="folder with pairs-*.json; pages go to <data>/app")
    ap.add_argument("--v2", action="store_true", help="the extended set (pairs-*-v2.json -> hs-*-v2.html, 2026-12-01)")
    ap.add_argument("--v3", action="store_true", help="R1 and R2 unmatched (pairs-*-v3.json -> hs-*-v3.html, 2026-12-06)")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    suffix = "-v3" if args.v3 else "-v2" if args.v2 else ""
    files = [f for f in sorted(args.data.glob(f"pairs-*{suffix}.json"))
             if suffix or not f.stem.endswith(("-v2", "-v3"))]
    if not files:
        raise SystemExit(f"no pairs-*{suffix}.json in {args.data}; run build_pairs.py first")
    (args.data / "app").mkdir(parents=True, exist_ok=True)
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        html = page(data)
        check(html, data)
        out = args.data / "app" / f"hs-{data['rater']}{suffix}.html"
        out.write_text(html, encoding="utf-8")
        print(f"wrote {out.name}: {len(data['practice'])} practice + {len(data['pairs'])} pairs, set {data['set_sha']}")


if __name__ == "__main__":
    main()
