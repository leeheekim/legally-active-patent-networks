# -*- coding: utf-8 -*-
"""Every number reported in the revision, and nothing else.

Four results, in the order they are argued:

  1  invariance      what the change of snapshot definition does not disturb
  2  expiration      whether the loss of rights is spread evenly over the
                     technology space
  3  merges          areas that lose their identity under the other definition,
                     in both directions, and how they relate to expiration
  4  movers          centrality shifts among areas present under both

Inputs are the outputs of s1-s5 for the `paper` and `filing` runs. Nothing here
recomputes the pipeline; if a stage is re-run, re-run this afterwards.

    python src/compare_constructions.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

FINAL = 2022
RIGHTS, FILING = "paper", "filing"

# Permutation test reported alongside the standardised statistic.
NPERM = 5000
SEED = 20260816

# One correspondence rule for the whole section. An area of one run is the
# counterpart of an area of the other when at least half of each falls into the
# other. The merge analysis and the centrality comparison both use it, so the
# manuscript never has to explain two notions of "the same area".
FATE_CUT = 0.5


# --------------------------------------------------------------------------
# shared loaders
# --------------------------------------------------------------------------

def assignment(mode: str, year: int = FINAL) -> pd.DataFrame:
    return pd.read_csv(common.resolve(f"runs/{mode}/topics/{year}_assignment.csv"),
                       encoding="utf-8-sig")[["번호", "Topic"]]


def patent_sets(mode: str, year: int = FINAL) -> dict[int, set]:
    a = assignment(mode, year)
    return {int(t): set(g["번호"]) for t, g in a.groupby("Topic") if int(t) != -1}


def labels(mode: str, year: int = FINAL) -> dict[int, str]:
    """LLM labels; the paper run carries them in the topic info file."""
    info = pd.read_csv(common.resolve(f"runs/{mode}/topics/{year}_info.csv"),
                       encoding="utf-8-sig")
    p = Path(common.resolve(f"runs/{mode}/labels/{year}_labels.csv"))
    if p.exists():
        lab = pd.read_csv(p, encoding="utf-8-sig")
        return dict(zip(lab["Topic"], lab["Name"]))
    return dict(zip(info["Topic"], info["Name"]))


def master() -> pd.DataFrame:
    """Patent table with the expiration flag. Alive_year 0 means still in force."""
    m = pd.read_csv(common.resolve(f"runs/{FILING}/snapshots/master.csv"),
                    encoding="utf-8-sig", low_memory=False)
    m["dead"] = ((m["Alive_year"] != 0) & (m["Alive_year"] <= FINAL)).astype(int)
    return m[["번호", "year", "Alive_year", "dead"]]


def centrality(mode: str, layer: str, year: int = FINAL) -> pd.DataFrame:
    """Nodes of one layer with a percentile position, 0 = most central."""
    c = pd.read_csv(common.resolve(f"runs/{mode}/network/centrality_{year}.csv"),
                    encoding="utf-8-sig")
    c = c[c["layer"] == layer].dropna(subset=["node"])
    if layer == "technology":
        # node ids are '<year>_<topic>'; keep this year's real clusters
        ex = c["node"].str.extract(r"^(\d{4})_(-?\d+)(?:\.0)?$")
        c = c.assign(y=ex[0], t=pd.to_numeric(ex[1], errors="coerce"))
        c = c[(c["y"] == str(year)) & (c["t"] >= 0)]
        c["key"] = c["t"].astype(int)
    else:
        c["key"] = c["node"]
    c = c.sort_values("cpr", ascending=False).reset_index(drop=True)
    c["pct"] = 100 * c.index / max(len(c) - 1, 1)
    return c[["key", "cpr", "pct"]]


def fates(home: str, away: str, cut: float = FATE_CUT) -> pd.DataFrame:
    """What becomes of each `home` area when the other definition is used.

        same       a distinct counterpart exists
        absorbed   patents stay together inside a larger cluster
        fragmented patents split across clusters
        noise-only over half are unclustered in the other run

    containment is taken over the patents the other run actually clusters, so
    an area is not called fragmented merely because the other run treats its
    patents as noise; that is counted separately.
    """
    ah, aa = assignment(home), assignment(away)
    m = ah.merge(aa, on="번호", suffixes=("_h", "_a"))
    away_size = aa[aa["Topic"] != -1]["Topic"].value_counts().to_dict()
    nm_h, nm_a = labels(home), labels(away)

    rows = []
    for t, g in m[m["Topic_h"] != -1].groupby("Topic_h"):
        n = len(g)
        placed = g[g["Topic_a"] != -1]["Topic_a"]
        noise = 1 - len(placed) / n
        if not len(placed):
            rows.append({"topic": int(t), "n": n, "noise": noise, "dest": None,
                         "containment": 0.0, "reciprocity": 0.0,
                         "fate": "noise-only", "name": nm_h.get(int(t), "?"),
                         "dest_name": ""})
            continue
        w = placed.value_counts()
        d = int(w.idxmax())
        containment = w.max() / len(placed)
        reciprocity = w.max() / away_size.get(d, w.max())
        if containment >= cut and reciprocity >= cut:
            fate = "same"
        elif containment >= cut:
            fate = "absorbed"
        elif noise >= 0.5:
            fate = "noise-only"
        else:
            fate = "fragmented"
        rows.append({"topic": int(t), "n": n, "noise": noise, "dest": d,
                     "containment": containment, "reciprocity": reciprocity,
                     "fate": fate, "name": nm_h.get(int(t), "?"),
                     "dest_name": nm_a.get(d, "?")})
    return pd.DataFrame(rows)


def counterparts(home: str = RIGHTS, away: str = FILING) -> pd.DataFrame:
    """Areas of `home` that keep a counterpart in `away`, by the rule above.
    Labels are never used; two runs word the same cluster differently and
    different clusters the same."""
    d = fates(home, away)
    d = d[d["fate"] == "same"]
    return (d[["topic", "dest", "n"]]
            .rename(columns={"topic": "a", "dest": "b"})
            .astype({"a": int, "b": int, "n": int})
            .reset_index(drop=True))


# --------------------------------------------------------------------------
# 1  invariance
# --------------------------------------------------------------------------

def matched_percentiles(mg: pd.DataFrame) -> pd.DataFrame:
    """Percentiles recomputed inside the matched set, 0 = most central.

    Entities without a counterpart occupy the lower ranks of each run and would
    otherwise impose a constant offset, so every comparison in this file ranks
    only the pairs it actually compares.
    """
    out = mg.copy()
    for side in ("r", "f"):
        rk = out[f"cpr_{side}"].rank(ascending=False, method="first")
        out[f"p_{side}"] = 100 * (rk - 1) / (len(out) - 1)
    return out


def invariance(say) -> None:
    say("=" * 78)
    say("1  What the change of definition does not disturb")
    say("=" * 78)
    say("Firms and countries are the same entities in both runs and are paired")
    say("by name. Technology areas have no stable identity across runs and are")
    say("paired by the correspondence rule, the same one the merge analysis uses.")
    say("")
    say("Percentiles are recomputed inside each matched set.")
    say("")
    say(f"  {'layer':<12}{'pairs':>8}{'Spearman':>11}{'median |shift|':>16}")

    for layer in ("country", "firm"):
        a, b = centrality(RIGHTS, layer), centrality(FILING, layer)
        mg = matched_percentiles(a.merge(b, on="key", suffixes=("_r", "_f")))
        rho = stats.spearmanr(mg["p_r"], mg["p_f"]).statistic
        shift = (mg["p_r"] - mg["p_f"]).abs()
        say(f"  {layer:<12}{len(mg):>8}{rho:>11.3f}{shift.median():>15.1f}p")

    mt = counterparts()
    a, b = centrality(RIGHTS, "technology"), centrality(FILING, "technology")
    mg = matched_percentiles(
        mt.merge(a, left_on="a", right_on="key")
          .merge(b, left_on="b", right_on="key", suffixes=("_r", "_f")))
    rho = stats.spearmanr(mg["p_r"], mg["p_f"]).statistic
    shift = (mg["p_r"] - mg["p_f"]).abs()
    say(f"  {'technology':<12}{len(mg):>8}{rho:>11.3f}{shift.median():>15.1f}p")
    say(f"\n  (technology: {len(mg)} of {len(patent_sets(RIGHTS))} rights-based areas "
        f"have a counterpart at this threshold)")



def permutation_test(year: int = FINAL, nperm: int = NPERM):
    """Within-year shuffle of the expiration flags.

    Expiration status is reassigned among the patents filed in the same year,
    so every cluster keeps its cohort mix and only the association between
    cluster and expiration is broken. The statistic is the uncontrolled
    dispersion, compared with the distribution the shuffles produce.
    Returns (observed, null maximum, how many shuffles reached the observed).
    """
    m = master()
    a = assignment(FILING, year).merge(m, on="번호", how="left")
    a = a[a["Topic"] != -1].copy()
    a["dead"] = ((a["Alive_year"] != 0) & (a["Alive_year"] <= year)).astype(int)

    codes, _ = pd.factorize(a["Topic"].to_numpy())
    k = int(codes.max()) + 1
    n = np.bincount(codes, minlength=k).astype(float)
    flags = a["dead"].to_numpy()

    def dispersion(f):
        s = np.bincount(codes, weights=f, minlength=k)
        p = f.sum() / len(f)
        return float(np.sum((s - n * p) ** 2 / (n * p * (1 - p))))

    observed = dispersion(flags)
    ycode, _ = pd.factorize(a["year"].to_numpy())
    groups = [np.where(ycode == u)[0] for u in range(int(ycode.max()) + 1)]
    rng = np.random.default_rng(SEED)
    sims = np.empty(nperm)
    for i in range(nperm):
        f = flags.copy()
        for idx in groups:
            f[idx] = rng.permutation(f[idx])
        sims[i] = dispersion(f)
    return observed, float(sims.max()), int((sims >= observed).sum())


# --------------------------------------------------------------------------
# 2  heterogeneity of expiration
# --------------------------------------------------------------------------

def expiration(say) -> None:
    say("\n" + "=" * 78)
    say("2  Is expiration spread evenly over the technology space?")
    say("=" * 78)
    say("Unit: filing-based clusters. A patent counts as expired if its right")
    say("had ended by the snapshot year; the statutory term cannot run out in a")
    say("2013-2022 filing window. Older cohorts have had longer to expire, so")
    say("expected counts are standardised on each cluster's filing-year mix.")
    say("")
    say(f"  {'year':>6}{'k':>6}{'N':>9}{'pooled p':>10}{'raw':>7}{'adj':>7}"
        f"{'adj p':>11}{'explained':>11}")

    m = master()
    for year in range(2013, FINAL + 1):
        a = assignment(FILING, year).merge(m, on="번호", how="left")
        a = a[a["Topic"] != -1].copy()
        a["dead"] = ((a["Alive_year"] != 0) & (a["Alive_year"] <= year)).astype(int)
        g = a.groupby("Topic")["dead"].agg(["size", "sum"])
        n, dead = g["size"].to_numpy(float), g["sum"].to_numpy(float)
        p, k = dead.sum() / n.sum(), len(g)
        if p <= 0:
            # nothing has expired yet, so the statistic is undefined
            say(f"  {year:>6}{k:>6}{len(a):>9,}{p:>10.4f}{'-':>7}{'-':>7}"
                f"{'-':>11}{'-':>11}")
            continue
        raw = float(np.sum((dead - n * p) ** 2 / (n * p * (1 - p)))) / (k - 1)

        yr = a.groupby("year")["dead"].mean()
        tb = a.pivot_table(index="Topic", columns="year", values="dead",
                           aggfunc="size", fill_value=0)
        pv = yr.reindex(tb.columns).to_numpy(float)
        exp = (tb.to_numpy(float) * pv).sum(axis=1)
        var = (tb.to_numpy(float) * pv * (1 - pv)).sum(axis=1)
        keep = var > 0
        obs = a.groupby("Topic")["dead"].sum().reindex(tb.index).to_numpy(float)
        c2 = float(np.sum((obs[keep] - exp[keep]) ** 2 / var[keep]))
        dfa = int(keep.sum()) - 1
        adj = c2 / dfa
        expl = 100 * (1 - (adj - 1) / (raw - 1)) if raw > 1 else float("nan")
        say(f"  {year:>6}{k:>6}{len(a):>9,}{p:>10.4f}{raw:>7.2f}{adj:>7.2f}"
            f"{stats.chi2.sf(c2, dfa):>11.1e}{expl:>10.0f}%")

    say("\n  raw = uncontrolled dispersion relative to the binomial expectation")
    say("  adj = after standardising on filing year")
    say("  explained = share of the excess dispersion the cohort mix accounts for")

    obs, null_max, reached = permutation_test()
    say(f"\n  permutation test on {FINAL}, {NPERM:,} within-year shuffles")
    say(f"    observed dispersion {obs:,.1f}   largest under the null "
        f"{null_max:,.1f}   shuffles reaching it {reached}")


# --------------------------------------------------------------------------
# 3  merges
# --------------------------------------------------------------------------

def merges(say) -> None:
    say("\n" + "=" * 78)
    say("3  Areas that lose their identity under the other definition")
    say("=" * 78)

    m = master()
    af = assignment(FILING).merge(m, on="번호", how="left")
    att_f = af[af["Topic"] != -1].groupby("Topic")["dead"].mean() * 100

    # --- filing areas absorbed under the rights definition
    d = fates(FILING, RIGHTS)
    d["att"] = d["topic"].map(att_f)
    say("\n  [filing-based areas, seen under the rights-based definition]")
    say(f"    {'fate':<12}{'k':>5}{'patents':>9}{'expired':>11}")
    for f in ("same", "absorbed", "fragmented", "noise-only"):
        s = d[d["fate"] == f]
        if len(s):
            say(f"    {f:<12}{len(s):>5}{int(s['n'].sum()):>9}"
                f"{(s['att'] * s['n']).sum() / s['n'].sum():>10.1f}%")
    a = d[d["fate"] == "absorbed"]["att"].dropna()
    b = d[d["fate"] == "same"]["att"].dropna()
    say(f"\n    absorbed vs same: medians {a.median():.1f}% vs {b.median():.1f}%, "
        f"Mann-Whitney p = {stats.mannwhitneyu(a, b).pvalue:.4f}")
    say("    Areas whose separateness rests on patents that were not maintained.")
    say("\n    largest absorbed areas with a high expiration rate:")
    top = d[(d["fate"] == "absorbed") & (d["n"] >= 40)].nlargest(5, "att")
    for r in top.itertuples():
        say(f"      {r.att:5.1f}%  n={int(r.n):<4} {str(r.name)[:42]:<42} "
            f"-> {str(r.dest_name)[:30]}")

    # --- rights areas absorbed under the filing definition
    d2 = fates(RIGHTS, FILING)
    say("\n  [rights-based areas, seen under the filing-based definition]")
    say(f"    {'fate':<12}{'k':>5}{'patents':>9}")
    for f in ("same", "absorbed", "fragmented", "noise-only"):
        s = d2[d2["fate"] == f]
        if len(s):
            say(f"    {f:<12}{len(s):>5}{int(s['n'].sum()):>9}")

    ab = d2[d2["fate"] == "absorbed"]
    vc = ab.groupby("dest_name").agg(k=("topic", "size"), pat=("n", "sum"))
    vc = vc.sort_values("k", ascending=False)
    say(f"\n    {len(ab)} absorbed into {len(vc)} destinations; the largest:")
    big = vc.index[0]
    say(f"      {int(vc['k'].iloc[0])} areas ({int(vc['pat'].iloc[0])} patents) "
        f"-> {str(big)[:48]}")
    for r in ab[ab["dest_name"] == big].sort_values("n", ascending=False).itertuples():
        say(f"        n={int(r.n):<5} containment {100 * r.containment:5.1f}%  "
            f"{str(r.name)[:44]}")
    say("    These are the categories the field's own process taxonomy separates.")

    d.to_csv(common.resolve("runs/comparison/merges_filing.csv"),
             index=False, encoding="utf-8-sig")
    d2.to_csv(common.resolve("runs/comparison/merges_rights.csv"),
              index=False, encoding="utf-8-sig")


# --------------------------------------------------------------------------
# 4  movers
# --------------------------------------------------------------------------

def movers(say) -> None:
    say("\n" + "=" * 78)
    say("4  Centrality shifts among areas present under both definitions")
    say("=" * 78)
    say("Percentiles are recomputed inside the matched set: the unmatched areas")
    say("occupy the lower ranks of each run and would otherwise impose a")
    say("constant offset on the comparison.")

    mt = counterparts()
    a, b = centrality(RIGHTS, "technology"), centrality(FILING, "technology")
    mg = matched_percentiles(
        mt.merge(a, left_on="a", right_on="key")
          .merge(b, left_on="b", right_on="key", suffixes=("_r", "_f")))
    mg["delta"] = mg["p_f"] - mg["p_r"]        # + = more central under rights
    nm_r, nm_f = labels(RIGHTS), labels(FILING)
    mg["name_rights"] = mg["a"].map(nm_r)
    mg["name_filing"] = mg["b"].map(nm_f)

    say(f"\n  matched areas: {len(mg)}   Spearman "
        f"{stats.spearmanr(mg['p_r'], mg['p_f']).statistic:.3f}")
    for th in (10, 20, 30):
        say(f"    |shift| >= {th:>2}p : {100 * (mg['delta'].abs() >= th).mean():4.1f}%")

    for tag, sub in (("more central under the rights definition",
                      mg[mg["n"] >= 50].nlargest(10, "delta")),
                     ("more central under the filing definition",
                      mg[mg["n"] >= 50].nsmallest(10, "delta"))):
        say(f"\n  [{tag}]   n >= 50")
        say(f"    {'filing':>8}{'rights':>8}{'shift':>8}{'n':>6}  area")
        for r in sub.itertuples():
            say(f"    {r.p_f:7.1f}%{r.p_r:7.1f}%{r.delta:+7.1f}p{int(r.n):>6}  "
                f"{str(r.name_rights)[:46]}")

    mg.to_csv(common.resolve("runs/comparison/movers.csv"),
              index=False, encoding="utf-8-sig")


def main() -> None:
    out = common.resolve("runs/comparison")
    out.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def say(s: str = "") -> None:
        print(s)
        lines.append(s)

    invariance(say)
    expiration(say)
    merges(say)
    movers(say)

    (out / "RESULTS.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
