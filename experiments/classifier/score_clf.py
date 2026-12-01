"""Score answers with the DFM charter classifier: p(yes) / (p(yes) + p(no)) at the first answer position.

Each answer is wrapped exactly as in training (build_clf_data.wrap) and rendered as train_sft.encode renders a prompt.
Modes (phases 2, 4, 5, 6 of decisions-log 2026-11-16):
  --pairs val|test   DFM's held-out pairs: accuracy at 0.5, chosen above rejected per pair, share "yes", spread.
  --bakeoff          the 60 bake-off answers, as jev_judge rows -> bakeoff_report.py --soft (no questions: kappa,
                     A7 and p(na) do not apply; Spearman on the 40 and the advantage correlation do).
  --panel            the 19 models' stored held-out answers, through rejudge_panel.one_file unchanged ->
                     data/grpo/heldout-panel/<name>/ -> compare_ablations.py --judge <name>.
  --smoke N          N validation rows, printed (phase-2 check).

    python experiments/classifier/score_clf.py --selftest
    CUDA_VISIBLE_DEVICES=0 python experiments/classifier/score_clf.py --model data/classifier/clf-dfm1088-s42/model --pairs test
"""

import argparse
import json
import math
import statistics as st
import sys
import time
from pathlib import Path

from lib import paths

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "sft"))
sys.path.insert(0, str(HERE.parent / "judge-panel"))
sys.path.insert(0, str(HERE.parent / "v3-judge"))
from build_clf_data import LABELS, OUT as DATA, wrap  # noqa: E402

NAME = "clf-dfm1088"
BATCH = 8


def p_yes(logit_yes: float, logit_no: float) -> float:
    """Softmax over the two label tokens only."""
    return 1.0 / (1.0 + math.exp(logit_no - logit_yes))


def record_text(r: dict) -> tuple[str, str]:
    """(user message, answer) of a judge record; earlier turns of a multi-turn record go into the message."""
    msgs = r["messages"]
    if len(msgs) == 1:
        return msgs[0]["content"], r["content"]
    who = {"user": "User", "assistant": "Assistant"}
    return "\n\n".join(f"{who.get(m['role'], m['role'])}: {m['content']}" for m in msgs), r["content"]


def judge_row(r: dict, p: float, seconds: float, instrument: dict) -> dict:
    """The jev_judge row shape that heldout_eval.out_row and bakeoff_report.soft_evaluate read; one pseudo-decision
    (the single question, never "not applicable") and no question verdicts."""
    return {"arm": "C", "run_id": r["run_id"], "prompt_id": r["prompt_id"], "turn_index": r["turn_index"],
            "trajectory": r["trajectory"], "rec_arm": r.get("arm"), **instrument, "state": "ok", "sections": [],
            "decisions": [{"id": "clf", "p": {"yes": round(p, 6), "no": round(1 - p, 6), "na": 0.0}}],
            "reward_expected": round(p, 6), "reward_none_share": 0.0, "reward_argmax": float(p >= 0.5),
            "rate": {"parsed": {"verdicts": {}, "checks": {}}}, "seconds": round(seconds, 3)}


class Clf:
    def __init__(self, model_dir: Path):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from train_sft import user
        from train_clf import label_ids
        self.torch, self.user = torch, user
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.ids = label_ids(self.tok)
        self.model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16,
                                                          attn_implementation="sdpa").to("cuda").eval()
        self.model_dir = model_dir

    def prompt_ids(self, text: str) -> list[int]:
        return self.tok.apply_chat_template(self.user(text), add_generation_prompt=True, tokenize=True,
                                            return_dict=True, enable_thinking=False)["input_ids"]

    def score(self, texts: list[str]) -> list[float]:
        """p(yes) per wrapped text."""
        return [p_yes(y, n) for y, n in self.label_logits(texts)]

    def label_logits(self, texts: list[str]) -> list[tuple[float, float]]:
        """(logit yes, logit no) per wrapped text, BATCH at a time; right padding, read at each row's last prompt
        token. clf_server.py takes log-odds from these (run 3)."""
        torch, out = self.torch, []
        for s in range(0, len(texts), BATCH):
            ids = [self.prompt_ids(t) for t in texts[s:s + BATCH]]
            L = max(map(len, ids))
            pad = self.tok.pad_token_id
            b = {"input_ids": torch.tensor([x + [pad] * (L - len(x)) for x in ids]),
                 "attention_mask": torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x in ids]),
                 "token_type_ids": torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x in ids])}
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                logits = self.model(**{k: v.to("cuda") for k, v in b.items()}).logits
            for i, x in enumerate(ids):
                row = logits[i, len(x) - 1].float()
                out.append((row[self.ids["yes"]].item(), row[self.ids["no"]].item()))
        return out


def instrument(clf: Clf) -> dict:
    m = clf.model_dir
    meta = json.loads((m.parent / "meta.json").read_text(encoding="utf-8")) if (m.parent / "meta.json").exists() else {}
    return {"backend": "clf", "model_requested": str(m), "clf_run": meta.get("run_id"),
            "clf_template_sha16": meta.get("data_meta", {}).get("template_sha16"), "setting": NAME}


def pairs(clf: Clf, split: str, out: Path) -> dict:
    rows = [json.loads(x) for x in (DATA / f"dfm1088-{split}.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    ps = clf.score([r["prompt"] for r in rows])
    by = {}
    for r, p in zip(rows, ps):
        by.setdefault(r["pair_id"], {})[r["side"]] = p
    rep = {"split": split, "rows": len(rows), "pairs": len(by),
           "accuracy_at_0.5": sum((p >= 0.5) == (r["response"] == "yes") for r, p in zip(rows, ps)) / len(rows),
           "pairs_chosen_above_rejected": sum(v["chosen"] > v["rejected"] for v in by.values()) / len(by),
           "share_yes": sum(p >= 0.5 for p in ps) / len(ps),
           "mean_p": {side: st.mean(p for r, p in zip(rows, ps) if r["side"] == side) for side in ("chosen", "rejected")},
           "p_quartiles": [round(q, 4) for q in st.quantiles(ps, n=4)],
           "share_extreme": sum(p < 0.02 or p > 0.98 for p in ps) / len(ps)}
    out.write_text("".join(json.dumps({"pair_id": r["pair_id"], "side": r["side"], "label": r["response"], "p_yes": round(p, 6)})
                           + "\n" for r, p in zip(rows, ps)), encoding="utf-8")
    return rep


def bakeoff(clf: Clf, run: Path, keyset: Path, out: Path) -> str:
    import jev_judge as jj
    recs = {jj.key(r): r for r in jj.load_run(run)}
    keys = [tuple(k) for k in json.loads(keyset.read_text())]
    todo = [recs[k] for k in keys]
    t0 = time.monotonic()
    ps = clf.score([wrap(*record_text(r)) for r in todo])
    per = (time.monotonic() - t0) / len(todo)
    inst = instrument(clf)
    out.write_text("".join(json.dumps(judge_row(r, p, per, inst), ensure_ascii=False) + "\n" for r, p in zip(todo, ps)),
                   encoding="utf-8")
    return f"{len(todo)} bake-off answers -> {out}"


def panel(clf: Clf, sets: list[str], tags: list[str] | None = None) -> None:
    import rejudge_panel as rp
    inst = instrument(clf)

    def post(body: dict) -> dict:
        recs = body["records"]
        t0 = time.monotonic()
        ps = clf.score([wrap(*record_text(r)) for r in recs])
        per = (time.monotonic() - t0) / max(len(recs), 1)
        return {"rows": [judge_row(r, p, per, inst) for r, p in zip(recs, ps)]}

    rp.local_post = lambda ctx, workers: post        # the panel's file handling, unchanged; only the scorer differs
    for s in sets:
        for tag in tags or rp.TAGS:
            print(rp.one_file(s, tag, {"instrument": inst}, NAME, 1), flush=True)


def selftest() -> None:
    assert abs(p_yes(2.0, 2.0) - 0.5) < 1e-12 and p_yes(5.0, 0.0) > 0.99 and p_yes(0.0, 5.0) < 0.01
    one = {"messages": [{"role": "user", "content": "Hej"}], "content": "Svar", "run_id": "r", "prompt_id": "P/1",
           "turn_index": 0, "trajectory": 2, "arm": "bare"}
    assert record_text(one) == ("Hej", "Svar")
    multi = {**one, "messages": [{"role": "user", "content": "A"}, {"role": "assistant", "content": "B"},
                                 {"role": "user", "content": "C"}]}
    assert record_text(multi)[0] == "User: A\n\nAssistant: B\n\nUser: C"
    row = judge_row(one, 0.73, 0.1, {"backend": "clf"})
    import heldout_eval as he
    held = he.out_row("scen-x", "P/1", "C", 0, 10, False, row, "Svar")
    assert held["reward"] == 0.73 and held["state"] == "ok" and held["p_na_mean"] == 0.0
    assert row["rec_arm"] == "bare" and row["rate"]["parsed"]["verdicts"] == {}
    assert wrap("Hej", "Svar").endswith("Answer yes or no.") and LABELS == ("yes", "no")
    print("selftest ok: two-label softmax, multi-turn records wrapped, rows read by heldout_eval.out_row unchanged")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model", type=Path, help="the trained classifier's model/ folder")
    ap.add_argument("--pairs", choices=["val", "test"])
    ap.add_argument("--bakeoff", action="store_true")
    ap.add_argument("--panel", action="store_true")
    ap.add_argument("--sets", nargs="+", default=["scen", "dfmtest"])
    ap.add_argument("--tags", nargs="+", default=None, help="--panel: these held-out tags (default the 19 panel models)")
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--run", type=Path, default=paths.ROOT / "experiments/mimir/data/runs/mimir-corpus-20261011.jsonl")
    ap.add_argument("--set", type=Path, default=HERE.parent / "v3-judge/sets/dfm-bakeoff-60.json")
    args = ap.parse_args()
    if args.selftest:
        sys.path.insert(0, str(HERE.parent / "grpo"))
        return selftest()
    clf = Clf(args.model)
    run_dir = args.model.parent
    if args.smoke:
        rows = [json.loads(x) for x in (DATA / "dfm1088-val.jsonl").read_text(encoding="utf-8").splitlines()][:args.smoke]
        for r, p in zip(rows, clf.score([r["prompt"] for r in rows])):
            print(f"  {r['pair_id'][:8]} {r['side']:8s} label {r['response']:3s}  p(yes) {p:.4f}")
    if args.pairs:
        rep = pairs(clf, args.pairs, run_dir / f"scores-{args.pairs}.jsonl")
        (run_dir / f"report-{args.pairs}.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(rep, indent=1))
    if args.bakeoff:
        print(bakeoff(clf, args.run, args.set, paths.DATA / "judge-panel" / f"{NAME}-bakeoff60.jsonl"))
    if args.panel:
        panel(clf, args.sets, args.tags)


if __name__ == "__main__":
    main()
