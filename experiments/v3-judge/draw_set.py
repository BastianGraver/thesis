"""Draw the ODIN validation set for rubric v3.

Stratified by class, one record per prompt, held out from everything Bastian
has hand-scored under any rubric version — the same draw as the 2026-09-28
held-out set (lib.score.heldout_set), with its own seed. Writes the record keys
for hand_score.py --set, and a quota sidecar so the base-rate shift is
reportable.

    python draw_set.py --dry-run
    python draw_set.py

Design: vault/03-Pipeline-Design/rubric-v3-design-direction.md.
"""

import argparse
import json
from pathlib import Path

from lib import paths
from lib.analysis import load_run
from lib.score import heldout_set, key, scored_keys

HERE = Path(__file__).resolve().parent
OUT = HERE / "sets" / "odin-v3-validation.json"
SEED = 20261005


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-bucket", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    recs = [r for r in load_run(paths.BASELINE_RUN) if r["state"] == "ok"]
    exclude = scored_keys("bastian")
    picked, report = heldout_set(recs, exclude, args.per_bucket, SEED)
    report["source_run"] = str(paths.BASELINE_RUN.name)

    for name, b in report["buckets"].items():
        short = f"  SHORT by {b['short']}" if b["short"] else ""
        print(f"  {name:<24} {b['got']:>3}/{b['target']}  ({b['prompts_available']} prompts){short}")
    print(f"  {len(picked)} records · turns {report['turn_distribution']} · "
          f"{report['excluded_already_scored']} already-scored excluded")
    if args.dry_run:
        return

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps([list(key(r)) for r in picked], ensure_ascii=False) + "\n")
    OUT.with_suffix(".quota.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
