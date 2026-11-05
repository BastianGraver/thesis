"""Model folders on the UCloud mount: check a pinned Hugging Face model and download it if incomplete.

ensure_hf_model() checks config.json, every weight shard and the revision the download recorded; anything
missing or at another revision is fetched into the folder at the pinned revision (no .bin copies). The token is
read from the token file and never printed. check_local() is for GRPO checkpoints, which are not on the Hub.

    python models.py --selftest
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

MODELS = Path("/work/thesis_work/models")
TOKEN = Path("/work/thesis_work/hf-token")
PATTERNS = ["*.json", "*.safetensors", "*.model", "*.jinja", "*.txt", "README.md"]


def problems(folder: Path, revision: str | None = None) -> list[str]:
    """What keeps the folder from being a complete model (at `revision`, when given); empty if none."""
    if not (folder / "config.json").is_file():
        return [f"no config.json in {folder}"]
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        shards = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
    else:
        shards = ["model.safetensors"]
    out = [f"missing {s}" for s in shards if not (folder / s).is_file()]
    if revision:
        meta = folder / ".cache" / "huggingface" / "download" / "config.json.metadata"
        got = meta.read_text(encoding="utf-8").splitlines()[0].strip() if meta.is_file() else None
        if got != revision:
            out.append(f"revision {got or 'not recorded'}, expected {revision}")
    return out


def ensure_hf_model(repo: str, revision: str, folder: Path, token_file: Path = TOKEN) -> dict:
    """The folder, complete at `revision`; downloads what is missing. Returns what was found and done."""
    found = problems(folder, revision)
    if found:
        from huggingface_hub import snapshot_download
        token = token_file.read_text(encoding="utf-8").strip() if token_file.is_file() else None
        print(f"[models] {repo} at {revision[:8]}: {'; '.join(found)} -> downloading into {folder}", flush=True)
        snapshot_download(repo, revision=revision, local_dir=str(folder), allow_patterns=PATTERNS, token=token)
        left = problems(folder, revision)
        if left:
            raise SystemExit(f"[models] {repo} still incomplete after download: {'; '.join(left)}")
    else:
        print(f"[models] {repo} at {revision[:8]}: complete in {folder}", flush=True)
    return {"repo": repo, "revision": revision, "folder": str(folder), "downloaded": bool(found)}


def check_local(folder: Path) -> dict:
    """A model folder that cannot be downloaded (a GRPO checkpoint): present and complete, or stop."""
    found = problems(folder)
    if found:
        raise SystemExit(f"[models] checkpoint not usable at {folder} ({'; '.join(found)}); "
                         f"copy it to the mount first")
    print(f"[models] checkpoint complete in {folder}", flush=True)
    return {"folder": str(folder)}


def git_sha(folder: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def selftest() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        assert problems(d) == [f"no config.json in {d}"]
        (d / "config.json").write_text("{}")
        assert problems(d) == ["missing model.safetensors"]
        (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "s1.safetensors",
                                                                                   "b": "s2.safetensors"}}))
        (d / "s1.safetensors").write_text("x")
        assert problems(d) == ["missing s2.safetensors"]
        (d / "s2.safetensors").write_text("x")
        assert problems(d) == []
        assert problems(d, "abc") == ["revision not recorded, expected abc"]
        meta = d / ".cache" / "huggingface" / "download"
        meta.mkdir(parents=True)
        (meta / "config.json.metadata").write_text("def\netag\n1.0\n")
        assert problems(d, "abc") == ["revision def, expected abc"]
        (meta / "config.json.metadata").write_text("abc\netag\n1.0\n")
        assert problems(d, "abc") == []
        assert check_local(d) == {"folder": str(d)}
        (d / "s2.safetensors").unlink()
        try:
            check_local(d)
            raise AssertionError("missing shard not caught")
        except SystemExit:
            pass
    print("selftest ok: missing config, missing shard (single file and index), revision unrecorded / wrong / "
          "right, checkpoint check stops on a missing shard")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        selftest()
