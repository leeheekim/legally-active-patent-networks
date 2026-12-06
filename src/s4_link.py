# -*- coding: utf-8 -*-
"""s4 - Link topics across consecutive years and classify evolution patterns.

Two topics are linked when they share at least theta patents. Each topic is then
labelled Persistence / Expansion / Divergence / Contraction from how many links
it has and where they go.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

PATTERNS = ["Persistence", "Expansion", "Divergence", "Contraction"]
NONE = "None"  # patent absent from that year's snapshot
OUTLIER = -1   # HDBSCAN noise cluster


def load_assignments(cfg: dict) -> tuple[pd.DataFrame, list[int]]:
    """Wide table: one row per patent, one Topic_<year> column per year."""
    topics_dir = common.input_dir(cfg, "topics")
    files = sorted(topics_dir.glob("*_assignment.csv"))
    if not files:
        raise FileNotFoundError(f"no assignment files in {topics_dir}; run s2 first")

    wide, years = None, []
    for f in files:
        year = int(f.name.split("_")[0])
        years.append(year)
        a = pd.read_csv(f, encoding="utf-8-sig")[["번호", "Topic"]]
        a = a.rename(columns={"Topic": f"Topic_{year}"}).drop_duplicates("번호")
        wide = a if wide is None else wide.merge(a, on="번호", how="outer")
    return wide, sorted(years)


def theta_for(cfg: dict, y_from: int, y_to: int) -> int:
    t = cfg["link"]["theta"]
    return int(t.get(f"{y_from}-{y_to}", t["default"]))


def n_topics(wide: pd.DataFrame, year: int) -> int:
    vals = wide[f"Topic_{year}"].dropna().unique()
    return int(sum(1 for v in vals if int(v) != OUTLIER))


def transitions(wide: pd.DataFrame, y_from: int, y_to: int, theta: int) -> pd.DataFrame:
    a, b = f"Topic_{y_from}", f"Topic_{y_to}"
    d = wide[[a, b]].fillna(NONE)
    g = d.groupby([a, b]).size().reset_index(name="count")
    g = g[g["count"] >= theta]
    return g.rename(columns={a: "from_topic", b: "to_topic"}).reset_index(drop=True)


def shares(wide: pd.DataFrame, year: int) -> dict[int, float]:
    """Each topic's share of all patents in that year's snapshot (outliers included)."""
    col = wide[f"Topic_{year}"].dropna()
    return {int(t): c / len(col) for t, c in col.value_counts().items()}


def classify(targets: list, share_from: float, share_to: dict[int, float]) -> str:
    """Pattern for one source topic, given the topics it links to.

    share_from is the source topic's share of its snapshot; share_to maps each
    next-year topic to its share of the next snapshot.
    """
    n = len(targets)
    if n == 0:
        return NONE
    if n > 3:
        return "Divergence"
    if n == 3:
        return "Contraction" if (NONE in targets and OUTLIER in targets) else "Divergence"
    if n == 2:
        return "Contraction" if (NONE in targets or OUTLIER in targets) else "Divergence"

    target = targets[0]
    if target == NONE or target == OUTLIER:
        return "Contraction"
    # Single successor: a larger share of the snapshot means the topic grew
    # faster than the field as a whole.
    return "Expansion" if share_to[int(target)] > share_from else "Persistence"


def lineages(edges: list[tuple[str, str]]) -> pd.DataFrame:
    """Group linked topics into connected components (union-find)."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    rows = [{"node": n, "year": int(n.split("_")[0]), "topic": int(n.split("_")[1]),
             "lineage": find(n)} for n in sorted(parent)]
    return pd.DataFrame(rows).sort_values(["lineage", "year", "topic"])


def run(cfg: dict) -> pd.DataFrame:
    wide, years = load_assignments(cfg)
    out = common.stage_dir(cfg, "links")
    common.log(cfg, f"[s4] mode={cfg['run']['mode']} years={years[0]}-{years[-1]} "
                    f"patents={len(wide):,}")

    table, edges = {}, []
    for y_from, y_to in zip(years, years[1:]):
        theta = theta_for(cfg, y_from, y_to)
        tr = transitions(wide, y_from, y_to, theta)
        tr.to_csv(out / f"transitions_{y_from}_{y_to}.csv",
                  index=False, encoding="utf-8-sig")

        nx_ = n_topics(wide, y_from)
        sh_from, sh_to = shares(wide, y_from), shares(wide, y_to)
        rows = []
        for i in range(nx_):
            targets = tr.loc[tr["from_topic"] == i, "to_topic"].tolist()
            targets = [t if t == NONE else int(t) for t in targets]
            rows.append({"year": y_from, "topic": i, "n_links": len(targets),
                         "pattern": classify(targets, sh_from[i], sh_to)})
            for t in targets:
                if t != NONE and t != OUTLIER:
                    edges.append((f"{y_from}_{i}", f"{y_to}_{t}"))

        pat = pd.DataFrame(rows)
        pat.to_csv(out / f"patterns_{y_from}.csv", index=False, encoding="utf-8-sig")

        counts = pat["pattern"].value_counts()
        table[y_from] = {p: int(counts.get(p, 0)) for p in PATTERNS}
        table[y_from]["Total"] = nx_
        common.log(cfg, f"[s4] {y_from}->{y_to} theta={theta:<3} topics={nx_:<4} "
                        + "  ".join(f"{p[:4]}={table[y_from][p]}" for p in PATTERNS))

    table4 = pd.DataFrame(table).reindex(PATTERNS + ["Total"])
    table4.index.name = "pattern"
    table4.to_csv(out / "table4.csv", encoding="utf-8-sig")

    traj = lineages(edges)
    traj.to_csv(out / "trajectories.csv", index=False, encoding="utf-8-sig")
    common.log(cfg, f"[s4] {len(edges)} edges -> {traj['lineage'].nunique()} lineages")

    common.record(cfg, "s4_link", {
        "theta": cfg["link"]["theta"],
        "years": years,
        "table4": {int(y): v for y, v in table.items()},
        "n_edges": len(edges),
        "n_lineages": int(traj["lineage"].nunique()),
    })
    common.log(cfg, f"[s4] written to {out}")
    common.log(cfg)
    return table4


def main() -> None:
    ap = argparse.ArgumentParser(description="s4 topic linking and patterns")
    ap.add_argument("--config", default=None)
    ap.add_argument("--mode", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--from", dest="source", default=None,
                    help="run directory to read inputs from")
    ap.add_argument("--theta", type=int, default=None,
                    help="apply this theta uniformly to every transition (sensitivity runs)")
    args = ap.parse_args()

    cfg = common.load_config(args.config, mode=args.mode, tag=args.tag,
                             source=args.source)
    if args.theta is not None:
        # Sensitivity runs apply one threshold to every transition, including
        # the early years the baseline relaxes, so that the parameter under
        # study is the only thing that differs from the baseline.
        cfg["link"]["theta"] = {"default": args.theta}
    run(cfg)


if __name__ == "__main__":
    main()
