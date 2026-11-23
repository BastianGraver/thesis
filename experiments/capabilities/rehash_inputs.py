"""Input hashes by role and text, from an Inspect log, for runs whose stored hash included random message ids.

Up to code 12204bd, compact() hashed str(sample.input); for a message list (MMLU 5-shot) that string holds
the random id Inspect gives every chat message, so the hash differed on every run. This reads the run's own Inspect log
(.eval / .zip, zstd entries read with the zstd tool), hashes each question as run_capabilities.input_hash does now, and
writes data/capabilities/<tag>/inspect/<task>.input-hash.jsonl next to the per-question file, which is left unchanged.
It stops unless the log's question ids and answers match the per-question file. compare_capabilities.py uses the
side file when it exists. Decisions-log 2026-11-23.

  python experiments/capabilities/rehash_inputs.py --selftest
  python experiments/capabilities/rehash_inputs.py --tag grpo-dfm264-s42-ckpt40 --log <mmlu log .zip>
"""

import argparse
import json
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from run_capabilities import INSPECT, OUT, input_hash  # noqa: E402


def entry(path: Path, z: zipfile.ZipFile, name: str) -> bytes:
    """One zip entry; Inspect compresses with zstd (method 93), which Python 3.12's zipfile cannot read."""
    info = z.getinfo(name)
    if info.compress_type != 93:
        return z.read(name)
    with open(path, "rb") as f:
        f.seek(info.header_offset)
        n, extra = struct.unpack("<HH", f.read(30)[26:30])
        f.seek(info.header_offset + 30 + n + extra)
        raw = f.read(info.compress_size)
    return subprocess.run(["zstd", "-dc"], input=raw, capture_output=True, check=True).stdout


def text(content) -> str:
    """As Inspect's ChatMessage.text: the string, or the text parts joined by newlines."""
    if isinstance(content, str):
        return content
    return "\n".join(c["text"] for c in content if c.get("type") == "text")


def from_log(path: Path) -> tuple[str, dict, dict[str, dict]]:
    """(our task name, the log's eval header, id -> {hash, raw}) for one log."""
    z = zipfile.ZipFile(path)
    head = json.loads(entry(path, z, "header.json"))["eval"]
    names = {task.split("/")[-1]: name for name, (task, _) in INSPECT.items()}
    task = names.get(head["task"].split("/")[-1])
    if task is None:
        raise SystemExit(f"{path.name}: task {head['task']} is not in run_capabilities.INSPECT")
    out = {}
    for name in z.namelist():
        if not name.startswith("samples/"):
            continue
        s = json.loads(entry(path, z, name))
        inp = s["input"] if isinstance(s["input"], str) else [(m["role"], text(m["content"])) for m in s["input"]]
        (score,) = s["scores"].values()
        out[str(s["id"])] = {"hash": input_hash(inp), "raw": score["value"]}
    return task, head, out


def rehash(tag: str, log: Path) -> Path:
    task, head, logged = from_log(log)
    stored = {r["id"]: r for r in map(json.loads, (OUT / tag / "inspect" / f"{task}.jsonl").read_text().splitlines())}
    if sorted(stored) != sorted(logged):
        raise SystemExit(f"{tag} {task}: the log's question ids differ from the per-question file")
    wrong = [i for i in stored if stored[i]["raw"] != logged[i]["raw"]]
    if wrong:
        raise SystemExit(f"{tag} {task}: {len(wrong)} answers differ between log and per-question file, e.g. {wrong[0]}")
    dest = OUT / tag / "inspect" / f"{task}.input-hash.jsonl"
    if dest.exists():
        raise SystemExit(f"{dest} exists; not overwritten")
    dest.write_text("".join(json.dumps({"id": i, "hash": logged[i]["hash"]}) + "\n" for i in sorted(logged)))
    model = (head.get("model_args") or {}).get("model_path")
    print(f"{tag} {task}: {len(logged)} questions, ids and answers match the per-question file; model_path {model} "
          f"-> {dest}")
    return dest


def selftest() -> None:
    a = [{"role": "system", "content": "about x", "id": "r1"}, {"role": "user", "content": "q", "id": "r2"}]
    b = [{**m, "id": m["id"] + "other"} for m in a]
    h = lambda msgs: input_hash([(m["role"], text(m["content"])) for m in msgs])
    assert h(a) == h(b), "message ids must not change the hash"
    assert h(a) != h([a[0], {**a[1], "content": "other q"}])
    assert text([{"type": "text", "text": "a"}, {"type": "image", "image": "x"}, {"type": "text", "text": "b"}]) == "a\nb"
    print("selftest ok")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--tag")
    ap.add_argument("--log", type=Path)
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if not (args.tag and args.log):
        ap.error("--tag and --log")
    rehash(args.tag, args.log)


if __name__ == "__main__":
    main()
