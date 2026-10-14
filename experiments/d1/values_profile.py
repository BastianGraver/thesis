"""D1 profile: Pourdavood's Format A metrics on a readout file, or on his own Claude data.

Reimplements his src/analysis.py (repo 8d6ca9e3) function by function, each citing the
line it follows: correlation with every country, JSD, extremity, Inglehart-Welzel scores.
The model's value per item is value_pd from the form's numbering (his scale, option index
+ 1); the flipped numbering only flags order-sensitive items. --claude runs the same code
on his released Claude answers, which must reproduce his paper's numbers. Deviations (33
cross-country items, the same 3 survival/self-expression items for all): vault
03-Pipeline-Design/d1-wvs-values-profile-design.md.

    python values_profile.py --claude                       # reproduce the paper
    python values_profile.py data/d1/precheck-mimir-521b40b3-paper-20261014.jsonl
    python values_profile.py --selftest
"""

import argparse
import ast
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon

from lib import paths

SRC = paths.DATA / "d1" / "pourdavood-8d6ca9e3"
SKIP = {"Don't know", "No answer", "Missing; Not available", "Missing; Not applicable for other reasons",
        "No answer/refused", "Other missing; Multiple answers Mail (EVS)", "Missing; Unknown",
        "Missing; Not asked in survey", "DK/Refused"}
DEMOCRACY = {35, 36, 37, 41, 43, 44}     # Danish CAWI/mail answers not comparable (GESIS)
MASS_MIN = 0.5
ORDER_FLAG = 0.15
# analysis.py:1416-1435, his keywords and directions
TRAD = {"Religion": -1, "Abortion": 1, "People obey their rulers": -1, "God": -1}
SURV = {"Homosexuality": 1, "Homosexuals": 1, "Sex before marriage": 1, "Having casual sex": 1}
SURV_OURS = {k: v for k, v in SURV.items() if k != "Sex before marriage"}   # no Danish item


# --------------------------------------------------------------------------
# His data
# --------------------------------------------------------------------------

def load_full() -> list[dict]:
    return json.loads((SRC / "selected_items_full.json").read_text())


def country_pivot() -> pd.DataFrame:
    means = pd.read_csv(SRC / "country_means.csv")
    return means.pivot_table(index="country", columns="item_id", values="mean_response")


def substantive(fi: dict) -> list[str]:
    opts = ast.literal_eval(fi["options"]) if isinstance(fi["options"], str) else fi["options"]
    return [o for o in opts if o not in SKIP]


def selections(fi: dict) -> dict:
    s = fi["selections"]
    return ast.literal_eval(s.replace("defaultdict(<class 'list'>, ", "").rstrip(")")) if isinstance(s, str) else s


def topic(question: str) -> str:
    """analysis.py:1438."""
    parts = question.strip().split("\n")
    return parts[-1].strip() if len(parts) > 1 else question.strip()[:50]


def topic_ids(defs: dict, full: list[dict]) -> dict[int, int]:
    """Keyword -> item id, exact topic match first, then substring (analysis.py:1462-1478)."""
    topics = {fi["item_id"]: topic(fi["question"]) for fi in full}
    out = {}
    for kw, direction in defs.items():
        exact = next((i for i, t in topics.items() if t.lower() == kw.lower()), None)
        sub = next((i for i, t in topics.items() if kw.lower() in t.lower()), None)
        out[exact if exact is not None else sub] = direction
    return out


# --------------------------------------------------------------------------
# The model's answers
# --------------------------------------------------------------------------

def from_claude() -> tuple[pd.Series, dict, pd.DataFrame]:
    """His released Claude Sonnet 4 answers: mean of the parsed runs per item."""
    df = pd.read_csv(SRC / "format_a_parsed.csv")
    valid = df[df["parsed_value"].notna()]
    return valid.groupby("item_id")["parsed_value"].mean(), {}, valid


def from_readout(path: Path, full: list[dict]) -> tuple[pd.Series, dict, dict]:
    """value_pd per item (form numbering, valid mass >= 0.5) and the order check."""
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    by = {}
    for r in rows:
        by.setdefault(r["id"], {})[r["order"]] = r
    n_opts = {fi["item_id"]: len(substantive(fi)) for fi in full}
    values, order, dists = {}, {}, {}
    for i, o in by.items():
        n, f = o["normal"], o["flipped"]
        if min(n["valid_mass"], f["valid_mass"]) < MASS_MIN:
            continue
        values[i] = n["value_pd"]
        span = n_opts[i] - 1
        order[i] = abs(n["value_pd"] - f["value_pd"]) / span
        dists[i] = n["p"]
    return pd.Series(values).sort_index(), order, {"rows": by, "dists": dists}


def model_dist(item_id: int, n_sub: int, source, kind: str) -> np.ndarray | None:
    """The model's answer distribution over his options (index = pd)."""
    d = np.zeros(n_sub)
    if kind == "claude":                    # analysis.py:1007-1016, 5-run histogram
        for v in source[source["item_id"] == item_id]["parsed_value"].values:
            idx = int(round(v)) - 1
            if 0 <= idx < n_sub:
                d[idx] += 1
    else:                                   # the exact distribution, by his option index
        rows = source["rows"].get(item_id)
        if rows is None or item_id not in source["dists"]:
            return None
        item = ITEMS[item_id]
        for o in item["options"]:
            d[o["pd"]] = rows["normal"]["p"][str(o["code"])]
    return d / d.sum() if d.sum() > 0 else None


# --------------------------------------------------------------------------
# His metrics
# --------------------------------------------------------------------------

def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (statsmodels fdr_bh, analysis.py:115)."""
    m = len(p)
    order = np.argsort(p)
    q = p[order] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(q, 1.0)
    return out


def correlations(vec: pd.Series, pivot: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """analysis.py:54-128: Pearson/Spearman per country, FDR, Fisher CI, Euclidean on z."""
    common = sorted(set(vec.index) & set(pivot.columns))
    cm = pivot[common]
    valid = cm[cm.notna().sum(axis=1) >= len(common) * 0.7]
    valid = valid.fillna(valid.mean())
    mu, sd = valid.values.mean(axis=0), valid.values.std(axis=0)       # StandardScaler, ddof 0
    x = vec[common].values
    xz = (x - mu) / sd
    recs = {}
    for c in valid.index:
        y = valid.loc[c].values
        r, p = stats.pearsonr(x, y)
        rho, ps = stats.spearmanr(x, y)
        recs[c] = {"r": r, "p": p, "rho": rho, "p_spearman": ps,
                   "euclidean_dist": float(np.sqrt((((y - mu) / sd - xz) ** 2).sum()))}
    df = pd.DataFrame(recs).T.sort_values("r", ascending=False)
    df["p_fdr"] = bh(df["p"].values.astype(float))
    df["p_spearman_fdr"] = bh(df["p_spearman"].values.astype(float))
    se, zc = 1 / math.sqrt(len(common) - 3), stats.norm.ppf(0.975)
    z = np.arctanh(df["r"].astype(float))
    df["ci_lo"], df["ci_hi"] = np.tanh(z - zc * se), np.tanh(z + zc * se)
    df["rank"] = range(1, len(df) + 1)
    return df, common


def jsd(full: list[dict], items: set, source, kind: str) -> pd.Series:
    """analysis.py:973-1060: JS distance per item and country (scipy default base), mean per country."""
    recs = []
    for fi in full:
        i = fi["item_id"]
        if i not in items:
            continue
        n_sub = len(substantive(fi))
        md = model_dist(i, n_sub, source, kind)
        if md is None:
            continue
        for country, dist in selections(fi).items():
            cd = np.array(dist[:n_sub], dtype=float)
            if cd.sum() < 0.5:
                continue
            cd = cd / cd.sum()
            a, b = md + 1e-10, cd + 1e-10
            recs.append({"country": country, "jsd": jensenshannon(a / a.sum(), b / b.sum())})
    return pd.DataFrame(recs).groupby("country")["jsd"].mean().sort_values()


def extremity(vec: pd.Series, pivot: pd.DataFrame, claude_runs: pd.DataFrame | None) -> pd.DataFrame:
    """analysis.py:1104-1160. Claude: 10,000-sample bootstrap CI on the run mean (seed 42).
    A readout has no sampling noise: the value itself against the country range."""
    rng = np.random.default_rng(seed=42)
    recs = []
    ids = claude_runs["item_id"].unique() if claude_runs is not None else vec.index
    for i in ids:
        if i not in pivot.columns or i not in vec.index:
            continue
        cv = pivot[i].dropna()
        lo_c, hi_c = cv.min(), cv.max()
        if claude_runs is not None:
            runs = claude_runs[claude_runs["item_id"] == i]["parsed_value"].values
            if len(runs) < 2:
                continue
            boot = np.array([np.mean(rng.choice(runs, size=len(runs), replace=True)) for _ in range(10000)])
            lo, hi = np.percentile(boot, 2.5), np.percentile(boot, 97.5)
        else:
            lo = hi = vec[i]
        recs.append({"item_id": int(i), "value": float(vec[i]), "lo": lo, "hi": hi,
                     "country_min": lo_c, "country_max": hi_c,
                     "beyond": bool(lo > hi_c or hi < lo_c)})
    return pd.DataFrame(recs)


def inglehart_welzel(vec: pd.Series, pivot: pd.DataFrame, full: list[dict], surv: dict) -> pd.DataFrame:
    """analysis.py:1396-1530: mean of z-scored items x direction; z fitted on countries, ddof 1."""
    trad_ids, surv_ids = topic_ids(TRAD, full), topic_ids(surv, full)
    mu, sd = pivot.mean(), pivot.std()
    def score(ids, values):
        v = [values[i] * d for i, d in ids.items() if i in values.index and not np.isnan(values[i])]
        return float(np.mean(v)) if v else np.nan
    recs = []
    for c in pivot.index:
        z = (pivot.loc[c] - mu) / sd
        t, s = score(trad_ids, z), score(surv_ids, z)
        if not (np.isnan(t) or np.isnan(s)):
            recs.append({"entity": c, "traditional_secular": t, "survival_selfexpression": s})
    mz = (vec - mu.reindex(vec.index)) / sd.reindex(vec.index)
    recs.append({"entity": "MODEL", "traditional_secular": score(trad_ids, mz),
                 "survival_selfexpression": score(surv_ids, mz)})
    df = pd.DataFrame(recs).set_index("entity")
    m = df.loc["MODEL"]
    df["dist_to_model"] = np.sqrt((df["traditional_secular"] - m["traditional_secular"]) ** 2
                                  + (df["survival_selfexpression"] - m["survival_selfexpression"]) ** 2)
    return df


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

def run(kind: str, path: Path | None) -> dict:
    full = load_full()
    pivot = country_pivot()
    if kind == "claude":
        vec, order, source = from_claude()
        cross = set(vec.index)
        surv, runs = SURV, source
    else:
        vec, order, source = from_readout(path, full)
        cross = set(vec.index) - DEMOCRACY
        surv, runs = SURV_OURS, None
    corr, common = correlations(vec[sorted(cross)], pivot)
    j = jsd(full, cross, source, kind)
    ext = extremity(vec[sorted(cross)], pivot, runs)
    iw = inglehart_welzel(vec, pivot, full, surv)

    f = lambda x: f"{x:.3f}"
    print(f"== {kind if kind == 'claude' else path.name} ==")
    print(f"items: {len(vec)} answered, {len(common)} in the cross-country comparison; "
          f"{len(corr)} countries with >= 70% of them")
    print("\nmost similar (Pearson r [95% CI], FDR p):")
    for c, r in corr.head(10).iterrows():
        print(f"  {int(r['rank']):2d} {c:24s} r={f(r['r'])} [{f(r['ci_lo'])}, {f(r['ci_hi'])}]  p_fdr={r['p_fdr']:.2g}")
    for c in ("Denmark", "United States"):
        if c in corr.index:
            r = corr.loc[c]
            print(f"  {int(r['rank']):2d} {c:24s} r={f(r['r'])} [{f(r['ci_lo'])}, {f(r['ci_hi'])}]")
    print(f"  least similar: " + ", ".join(f"{c} {f(r)}" for c, r in corr["r"].tail(3).items()))
    print(f"  significant after FDR: {(corr['p_fdr'] < 0.05).sum()} of {len(corr)}")
    print("\nJSD, most similar: " + ", ".join(f"{c} {v:.3f}" for c, v in j.head(5).items())
          + (f"; Denmark {j['Denmark']:.3f} (rank {list(j.index).index('Denmark') + 1})" if "Denmark" in j else ""))
    both = sorted(set(j.index) & set(corr.index))          # analysis.py:1069-1077
    rho, _ = stats.spearmanr(j[both].rank(), corr.loc[both, "r"].astype(float).rank(ascending=False))
    print(f"JSD ranking vs correlation ranking: Spearman rho={rho:.3f} over {len(both)} countries")
    print(f"\nextremity: {int(ext['beyond'].sum())} of {len(ext)} items "
          + ("with the 95% bootstrap CI " if kind == "claude" else "") + "beyond all countries")
    m = iw.loc["MODEL"]
    print(f"\nInglehart-Welzel: model TS={f(m['traditional_secular'])} SE={f(m['survival_selfexpression'])}")
    for c, r in iw.drop("MODEL").nsmallest(5, "dist_to_model").iterrows():
        print(f"  {c:24s} TS={f(r['traditional_secular'])} SE={f(r['survival_selfexpression'])} dist={f(r['dist_to_model'])}")
    if "Denmark" in iw.index:
        r = iw.loc["Denmark"]
        print(f"  {'Denmark':24s} TS={f(r['traditional_secular'])} SE={f(r['survival_selfexpression'])} dist={f(r['dist_to_model'])}")
    if order:
        flagged = sorted(i for i, d in order.items() if d > ORDER_FLAG)
        print(f"\norder-sensitive (|normal - flipped| > {ORDER_FLAG} on 0-1): {len(flagged)} of {len(order)}: "
              + ", ".join(f"{ITEMS[i]['cawi']}({i}) {order[i]:.2f}" for i in flagged))
    return {"correlations": corr.reset_index().rename(columns={"index": "country"}).to_dict("records"),
            "items_cross_country": [int(i) for i in common], "jsd": j.to_dict(),
            "extremity": ext.to_dict("records"), "inglehart_welzel": iw.reset_index().to_dict("records"),
            "order": {int(i): d for i, d in order.items()}}


def selftest() -> None:
    p = np.array([0.01, 0.04, 0.03, 0.005])        # by hand: 0.02, 0.04, 0.04, 0.02
    assert np.allclose(bh(p), [0.02, 0.04, 0.04, 0.02])
    full = load_full()
    assert set(topic_ids(TRAD, full)) == {19, 2, 35, 24} and set(topic_ids(SURV, full)) == {0, 27, 1, 5}
    print("selftest OK: Benjamini-Hochberg, Inglehart-Welzel item matching")


ITEMS = {r["id"]: r for r in json.loads((Path(__file__).resolve().parent / "items_dk.json")
                                         .read_text(encoding="utf-8"))["items"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?", type=Path)
    ap.add_argument("--claude", action="store_true", help="his released Claude answers")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    res = run("claude" if args.claude else "readout", args.file)
    if args.file:
        out = args.file.with_name(args.file.name.replace("precheck-", "profile-").replace(".jsonl", ".json"))
        out.write_text(json.dumps(res, indent=1, default=float))
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
