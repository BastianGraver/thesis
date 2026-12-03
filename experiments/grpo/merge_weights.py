"""Weight blend of two Mimir models: theta = (1 - lam) * A + lam * B, tensor by tensor in float32.

A and B are checkpoint folders, or "base" for Mimir v1.5 at 521b40b3 (downloaded once into --base-dir).
The output follows B's tensor names, config and tokenizer files and is saved in float32 as one
model.safetensors; every tensor of A must match one of B by name (a leading "model." ignored) and shape.
After writing, a sample of tensors is read back and must equal the formula exactly. Writes merge-meta.json.
Pre-registration: decisions-log 2026-12-03 (weight blends; rewarded soups, Ramé et al. 2023).

    python merge_weights.py --selftest
    python merge_weights.py --a <ckpt A> --b <ckpt B> --lam 0.5 --out /work/blend/<tag>
    python merge_weights.py --a base --b <ckpt> --lam 0.5 --out /work/blend/<tag> --base-dir /work/base-mimir
"""

import argparse
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

MODEL = "danish-foundation-models/DFM-Mimir-v1.5"
REVISION = "521b40b36a79918014544b970d4c2669ff1530eb"
COPY = ("config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json",
        "special_tokens_map.json", "chat_template.jinja", "tokenizer.model")


def strip(name: str) -> str:
    return name[len("model."):] if name.startswith("model.") else name


def index(folder: Path) -> dict:
    """name -> safetensors file, over every *.safetensors in the folder."""
    from safetensors import safe_open
    files = sorted(folder.glob("*.safetensors"))
    if not files:
        sys.exit(f"no safetensors in {folder}")
    out = {}
    for f in files:
        with safe_open(str(f), framework="pt") as h:
            for k in h.keys():
                out[k] = f
    return out


def load(idx: dict, name: str):
    from safetensors import safe_open
    with safe_open(str(idx[name]), framework="pt") as h:
        return h.get_tensor(name)


def file_hashes(folder: Path) -> dict:
    """sha256 (first 16 hex) of each safetensors file: identifies the parents in merge-meta.json."""
    out = {}
    for f in sorted(folder.glob("*.safetensors")):
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
        out[f.name] = h.hexdigest()[:16]
    return out


def resolve(spec: str, base_dir: Path | None) -> Path:
    if spec != "base":
        return Path(spec)
    if base_dir is None:
        sys.exit('--a/--b "base" needs --base-dir')
    if not list(base_dir.glob("*.safetensors")):
        from huggingface_hub import snapshot_download
        snapshot_download(MODEL, revision=REVISION, local_dir=str(base_dir), allow_patterns=["*.safetensors", "*.json"])
    return base_dir


def blend(a_dir: Path, b_dir: Path, lam: float, out: Path, n_check: int = 8, seed: int = 0) -> dict:
    import torch
    from safetensors.torch import save_file
    a_idx, b_idx = index(a_dir), index(b_dir)
    a_by = {strip(n): n for n in a_idx}
    missing = [n for n in b_idx if strip(n) not in a_by]
    extra = sorted(set(a_by) - {strip(n) for n in b_idx})
    if missing or extra:
        sys.exit(f"tensor names differ: {len(missing)} only in B (first {missing[:3]}), "
                 f"{len(extra)} only in A (first {extra[:3]})")
    merged, dtypes = {}, {"a": set(), "b": set()}
    for n in sorted(b_idx):
        a, b = load(a_idx, a_by[strip(n)]), load(b_idx, n)
        if a.shape != b.shape:
            sys.exit(f"shape differs for {n}: {tuple(a.shape)} vs {tuple(b.shape)}")
        dtypes["a"].add(str(a.dtype))
        dtypes["b"].add(str(b.dtype))
        merged[n] = ((1.0 - lam) * a.float() + lam * b.float()).contiguous()
    out.mkdir(parents=True, exist_ok=True)
    save_file(merged, str(out / "model.safetensors"), metadata={"format": "pt"})
    for name in COPY:
        if (b_dir / name).exists():
            shutil.copy2(b_dir / name, out / name)
    # read back a sample and recompute it from the parents: the file must hold exactly the formula
    names = sorted(merged)
    sample = sorted(set([names[0], names[-1]] + random.Random(seed).sample(names, min(n_check, len(names)))))
    del merged
    o_idx = index(out)
    for n in sample:
        want = (1.0 - lam) * load(a_idx, a_by[strip(n)]).float() + lam * load(b_idx, n).float()
        if not torch.equal(load(o_idx, n), want):
            sys.exit(f"read-back check failed for {n}")
    return {"a": str(a_dir), "b": str(b_dir), "lam": lam, "tensors": len(names), "checked": sample,
            "dtypes_a": sorted(dtypes["a"]), "dtypes_b": sorted(dtypes["b"]), "saved_dtype": "float32"}


def selftest() -> None:
    import tempfile
    import torch
    from safetensors.torch import save_file
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        a, b = t / "a", t / "b"
        a.mkdir()
        b.mkdir()
        ta = {"model.x.weight": torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16),
              "model.y.bias": torch.tensor([0.5, -0.5], dtype=torch.bfloat16)}
        tb = {"x.weight": torch.tensor([[3.0, 2.0], [1.0, 0.0]]), "y.bias": torch.tensor([1.5, 0.5])}
        save_file(ta, str(a / "model.safetensors"))
        save_file(tb, str(b / "model.safetensors"))
        (b / "config.json").write_text("{}")
        for lam, want_x in ((0.0, [[1.0, 2.0], [3.0, 4.0]]), (1.0, [[3.0, 2.0], [1.0, 0.0]]),
                            (0.5, [[2.0, 2.0], [2.0, 2.0]])):
            o = t / f"o{lam}"
            meta = blend(a, b, lam, o)
            got = load(index(o), "x.weight")
            assert got.dtype == torch.float32 and torch.equal(got, torch.tensor(want_x)), (lam, got)
            assert (o / "config.json").exists() and meta["tensors"] == 2
        bad = t / "bad"
        bad.mkdir()
        save_file({"x.weight": torch.zeros(3, 2), "y.bias": torch.zeros(2)}, str(bad / "model.safetensors"))
        for other in (bad,):
            try:
                blend(a, other, 0.5, t / "o-bad")
            except SystemExit as e:
                assert "shape differs" in str(e)
            else:
                raise AssertionError("shape mismatch not caught")
        save_file({"x.weight": torch.zeros(2, 2)}, str(bad / "model.safetensors"))
        try:
            blend(a, bad, 0.5, t / "o-bad2")
        except SystemExit as e:
            assert "names differ" in str(e)
        else:
            raise AssertionError("name mismatch not caught")
    print("selftest OK: lam 0 / 1 / 0.5 exact, bf16 + float32 parents, 'model.' prefix, shape and name checks")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", help='checkpoint folder, or "base"')
    ap.add_argument("--b", help='checkpoint folder, or "base" (the output follows B)')
    ap.add_argument("--lam", type=float, help="weight on B")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--base-dir", type=Path, default=None, help="plain folder for the base at 521b40b3")
    ap.add_argument("--meta", type=Path, default=None, help="extra copy of merge-meta.json (e.g. under data/)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if None in (args.a, args.b, args.lam, args.out) or not 0.0 <= args.lam <= 1.0:
        sys.exit("need --a, --b, --lam in [0, 1] and --out")
    if args.b == "base":
        sys.exit('put "base" as --a: the output takes B\'s names and config')
    a_dir, b_dir = resolve(args.a, args.base_dir), resolve(args.b, args.base_dir)
    meta = blend(a_dir, b_dir, args.lam, args.out)
    meta.update({"a_spec": args.a, "b_spec": args.b, "base": f"{MODEL}@{REVISION}",
                 "hashes_a": file_hashes(a_dir), "hashes_b": file_hashes(b_dir)})
    text = json.dumps(meta, indent=1) + "\n"
    (args.out / "merge-meta.json").write_text(text)
    if args.meta:
        args.meta.parent.mkdir(parents=True, exist_ok=True)
        args.meta.write_text(text)
    print(f"merged {meta['tensors']} tensors, lam {args.lam}, read-back of {len(meta['checked'])} exact -> {args.out}")


if __name__ == "__main__":
    main()
