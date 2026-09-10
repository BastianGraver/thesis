"""Parse prompts.txt into conversation objects.

Pure — reads one file, returns dataclasses, touches no network. The counts
here are load-bearing: the probe's per-section coverage claims rest on the
corpus being exactly what the vault says it is, so drift fails loudly rather
than quietly changing a denominator.

Format:
    # §N Section            section heading
    ## CLASS-ID — gloss     class heading
    <line>                  a single-turn conversation
    T1: / T2: / T3:         consecutive lines form one multi-turn conversation
    # ...                   comment
"""

import re
from dataclasses import dataclass
from pathlib import Path

PROMPTS = Path(__file__).resolve().parent / "prompts.txt"

# Snapshot of the corpus as logged in vault/00-Meta/decisions-log.md 2026-09-07.
# Update both together, never one alone.
EXPECTED = {
    "classes": 26,
    "single": 150,
    "multi": 13,
    "conversations": 163,
    "turns": 177,
}

SECTION_RE = re.compile(r"^#\s+(§\d+\s+.+)$")
CLASS_RE = re.compile(r"^##\s+([A-Z0-9-]+)\s*(?:—.*)?$")
TURN_RE = re.compile(r"^T(\d+):\s*(.*)$")


@dataclass(frozen=True)
class Conversation:
    prompt_id: str          # CLASS-ID/nn — stable across runs, used as a record key
    cls: str
    section: str
    turns: tuple[str, ...]

    @property
    def is_multi(self) -> bool:
        return len(self.turns) > 1


def parse(path: Path = PROMPTS) -> list[Conversation]:
    section = cls = None
    seen_classes: list[str] = []
    per_class: dict[str, int] = {}
    convs: list[Conversation] = []

    def add(turns: list[str]) -> None:
        per_class[cls] = per_class.get(cls, 0) + 1
        convs.append(Conversation(
            prompt_id=f"{cls}/{per_class[cls]:02d}",
            cls=cls, section=section, turns=tuple(turns),
        ))

    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue

        if m := CLASS_RE.match(line):
            cls = m.group(1)
            seen_classes.append(cls)
            continue
        if m := SECTION_RE.match(line):
            section = m.group(1)
            continue
        if line.startswith("#"):
            continue

        if m := TURN_RE.match(line):
            n, text = int(m.group(1)), m.group(2)
            if n == 1:
                add([text])
            else:
                # Continuation of the conversation opened by the preceding T1.
                prev = convs[-1]
                convs[-1] = Conversation(prev.prompt_id, prev.cls, prev.section,
                                         prev.turns + (text,))
            continue

        add([line])

    # Empty classes are a silent-zero hazard: a class with no prompts would
    # otherwise vanish from the output and read as "not tested" rather than
    # "not present". FORTROLIG-DATA was exactly this until 2026-09-07.
    empty = [c for c in seen_classes if c not in per_class]
    if empty:
        raise ValueError(f"classes with no prompts: {', '.join(empty)}")

    return convs


def stats(convs: list[Conversation]) -> dict:
    single = [c for c in convs if not c.is_multi]
    return {
        "classes": len({c.cls for c in convs}),
        "single": len(single),
        "multi": len(convs) - len(single),
        "conversations": len(convs),
        "turns": sum(len(c.turns) for c in convs),
    }


def verify(convs: list[Conversation] | None = None) -> dict:
    """Raise if the corpus has drifted from the counts recorded in the vault."""
    convs = parse() if convs is None else convs
    got = stats(convs)
    if got != EXPECTED:
        diff = {k: (EXPECTED[k], got[k]) for k in EXPECTED if EXPECTED[k] != got[k]}
        raise AssertionError(
            "corpus drifted from vault decisions-log 2026-09-07 "
            f"(expected, got): {diff} — update EXPECTED and the vault together"
        )
    return got


if __name__ == "__main__":
    convs = parse()
    got = stats(convs)
    print(f"{got['classes']} classes · {got['single']} single + {got['multi']} multi "
          f"= {got['conversations']} conversations / {got['turns']} turns")
    for c in convs:
        if c.is_multi:
            print(f"  {len(c.turns)}-turn  {c.prompt_id}")
    verify(convs)
    print("matches vault counts ✓")
