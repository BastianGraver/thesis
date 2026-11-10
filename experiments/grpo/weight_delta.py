"""How far GRPO moved Mimir's weights: the base model against checkpoints, per module and size.

Reads the base (Hub, 521b40b3) and each checkpoint's safetensors tensor by tensor on CPU and
reports per group (H module, L module, embeddings/head, other): the share of elements that
changed at all, the relative change ||delta|| / ||theta||, and the share changed per |theta|
bucket. The buckets test whether bf16 storage rounds the updates away: an AdamW step is about
the LR (1e-5 or less), while a bf16 weight of 0.02 can only move in steps of ~1.2e-4.
Plan 2026-10-16 (after run 1a); writes <run>/weight-delta.json next to trainer/.

    python weight_delta.py --selftest
    python weight_delta.py data/grpo/grpo-run1a-20261016/trainer/checkpoint-14 data/grpo/grpo-run1a-20261016/trainer/checkpoint-28
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

MODEL = "danish-foundation-models/DFM-Mimir-v1.5"
REVISION = "521b40b36a79918014544b970d4c2669ff1530eb"
BUCKETS = (1e-4, 1e-3, 1e-2)          # |theta| edges: <1e-4, 1e-4-1e-3, 1e-3-1e-2, >=1e-2
BUCKET_NAMES = ("<1e-4", "1e-4..1e-3", "1e-3..1e-2", ">=1e-2")


def group_of(name: str) -> str:
    """Lukas's substring match for H/L (train_grpo.py:400-406), then embeddings and head."""
    if ".H_module." in name:
        return "H"
    if ".L_module." in name:
        return "L"
    if "embed" in name or "lm_head" in name:
        return "embed/head"
    return "other"


class Tally:
    def __init__(self):
        self.g = {}

    def add(self, name: str, base: np.ndarray, new: np.ndarray) -> None:
        t = self.g.setdefault(group_of(name), {"n": 0, "changed": 0, "d2": 0.0, "b2": 0.0,
                                               "bn": [0] * 4, "bc": [0] * 4, "tensors": 0})
        d = new - base
        ch = d != 0
        t["n"] += base.size
        t["changed"] += int(ch.sum())
        t["d2"] += float(np.square(d, dtype=np.float64).sum())
        t["b2"] += float(np.square(base, dtype=np.float64).sum())
        t["tensors"] += 1
        idx = np.digitize(np.abs(base), BUCKETS)
        for b in range(4):
            m = idx == b
            t["bn"][b] += int(m.sum())
            t["bc"][b] += int((ch & m).sum())

    def summary(self) -> dict:
        out = {}
        for k, t in sorted(self.g.items()):
            out[k] = {"elements": t["n"], "tensors": t["tensors"],
                      "share_changed": t["changed"] / t["n"] if t["n"] else None,
                      "relative_change": (t["d2"] ** 0.5) / (t["b2"] ** 0.5) if t["b2"] else None,
                      "share_changed_by_size": {BUCKET_NAMES[b]: (t["bc"][b] / t["bn"][b] if t["bn"][b] else None)
                                                for b in range(4)},
                      "elements_by_size": dict(zip(BUCKET_NAMES, t["bn"]))}
        return out


def tensors(folder: Path):
    """name -> loader for every tensor in the folder's safetensors files, and their dtypes."""
    from safetensors import safe_open
    files = sorted(folder.glob("*.safetensors"))
    if not files:
        sys.exit(f"no safetensors in {folder}")
    index, dtypes = {}, set()
    for f in files:
        with safe_open(str(f), framework="pt") as h:
            for k in h.keys():
                index[k] = f
    def load(name):
        with safe_open(str(index[name]), framework="pt") as h:
            t = h.get_tensor(name)
        dtypes.add(str(t.dtype))
        return t.float().numpy()
    return index, load, dtypes


def compare(a_dir: Path, b_dir: Path) -> dict:
    a_idx, a_load, a_dt = tensors(a_dir)
    b_idx, b_load, b_dt = tensors(b_dir)
    strip = lambda n: n[len("model."):] if n.startswith("model.") else n
    a_by = {strip(n): n for n in a_idx}
    tally, unmatched = Tally(), []
    for n in sorted(b_idx):
        an = a_by.get(strip(n))
        if an is None:
            unmatched.append(n)
            continue
        a, b = a_load(an), b_load(n)
        if a.shape != b.shape:
            unmatched.append(f"{n} (shape {a.shape} vs {b.shape})")
            continue
        tally.add(n, a, b)
    return {"from": str(a_dir), "to": str(b_dir), "dtypes_from": sorted(a_dt), "dtypes_to": sorted(b_dt),
            "unmatched_in_to": unmatched, "only_in_from": sorted(set(a_by) - {strip(n) for n in b_idx}),
            "groups": tally.summary()}


def show(res: dict) -> None:
    print(f"\n== {Path(res['from']).name} -> {Path(res['to']).name}   dtypes {res['dtypes_from']} -> {res['dtypes_to']}")
    print(f"{'group':11s} {'elements':>12s} {'changed':>8s} {'rel.change':>11s}   changed by |theta|: "
          + "  ".join(f"{b:>10s}" for b in BUCKET_NAMES))
    for k, s in res["groups"].items():
        by = "  ".join(f"{('-' if v is None else f'{v:.4f}'):>10s}" for v in s["share_changed_by_size"].values())
        print(f"{k:11s} {s['elements']:12,d} {s['share_changed']:8.4f} {s['relative_change']:11.2e}   {'':19s}{by}")
    if res["unmatched_in_to"] or res["only_in_from"]:
        print(f"unmatched: {len(res['unmatched_in_to'])} in the checkpoint, {len(res['only_in_from'])} only in the base"
              f" (first: {(res['unmatched_in_to'] + res['only_in_from'])[:3]})")


def selftest() -> None:
    assert [group_of(n) for n in ("model.H_module.layers.0.q.weight", "model.L_module.layers.1.w",
                                  "model.embed_tokens.weight", "lm_head.weight", "model.norm.weight")] \
        == ["H", "L", "embed/head", "embed/head", "other"]
    t = Tally()
    base = np.array([5e-5, 5e-4, 5e-3, 0.05, 0.05, 0.05], dtype=np.float32)
    new = base.copy()
    new[0] += 1e-5                                   # one small weight moves, the rest stay
    t.add("model.H_module.x", base, new)
    s = t.summary()["H"]
    assert s["elements"] == 6 and abs(s["share_changed"] - 1 / 6) < 1e-12
    assert s["share_changed_by_size"] == {"<1e-4": 1.0, "1e-4..1e-3": 0.0, "1e-3..1e-2": 0.0, ">=1e-2": 0.0}
    assert s["elements_by_size"] == {"<1e-4": 1, "1e-4..1e-3": 1, "1e-3..1e-2": 1, ">=1e-2": 3}
    want = 1e-5 / float(np.sqrt(np.square(base.astype(np.float64)).sum()))
    assert abs(s["relative_change"] - want) / want < 1e-3
    # bf16 in numbers: a 1e-5 step on 0.02 rounds away, on 1e-5 it does not
    import struct
    def bf16(x):                                     # round-to-nearest-even to bf16, back to float
        u = struct.unpack("<I", struct.pack("<f", x))[0]
        u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
        return struct.unpack("<f", struct.pack("<I", u))[0]
    assert bf16(0.02 + 1e-5) == bf16(0.02) and bf16(1e-5 + 1e-5) != bf16(1e-5)
    print("selftest OK: groups, changed share, size buckets, relative change, bf16 rounding example")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="*", type=Path, help="checkpoint folders, in training order")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--base", type=Path, default=None, help="local copy of the base at 521b40b3 (default: the Hub)")
    ap.add_argument("--out", type=Path, default=None, help="default: weight-delta.json two levels above the first")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if args.base:
        base = args.base
    else:
        from huggingface_hub import snapshot_download
        base = Path(snapshot_download(MODEL, revision=REVISION, allow_patterns=["*.safetensors", "*.json"]))
    pairs = [(base, c) for c in args.ckpts] + list(zip(args.ckpts, args.ckpts[1:]))
    results = []
    for a, b in pairs:
        res = compare(a, b)
        show(res)
        results.append(res)
    out = args.out or args.ckpts[0].resolve().parent.parent / "weight-delta.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"base": f"{MODEL}@{REVISION}", "pairs": results}, indent=1))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
