# -*- coding: utf-8 -*-
"""Figure 12 - Strategic repositioning of one firm's core technology paths.

Port of cells 122 / 130 of 260325_analysis_BERTopic_bk.ipynb. Two changes:
  * the retention weight is w(y) = 1/(y - base), so longer-held patents
    weigh more, matching Figure 11 and the unified specification;
  * max_branches defaults to every child that passes theta, instead of 4.

    python notebooks/fig12.py --run paper --max-branches 99
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import common  # noqa: E402
import s4_link  # noqa: E402

try:
    from adjustText import adjust_text
except ImportError:  # optional; labels are simply not de-overlapped
    adjust_text = None

ID_COL = "번호"

STRATEGY_STYLES = {
    "aggressive_exploration": {"color": "#D62728", "label": "Aggressive Exploration"},
    "protective_exploitation": {"color": "#1F77B4", "label": "Protective Exploitation"},
    "declining_focus": {"color": "#7F7F7F", "label": "Declining Focus"},
    "balanced_expansion": {"color": "#2CA02C", "label": "Balanced Expansion"},
    "origin": {"color": "#FF7F0E", "label": "Origin"},
}


def classify_movement(dx: float, dy: float) -> str:
    if dx > 0 and dy < 0:
        return "aggressive_exploration"
    if dx < 0 and dy > 0:
        return "protective_exploitation"
    if dx < 0 and dy < 0:
        return "declining_focus"
    return "balanced_expansion"


# --------------------------------------------------------------------------- #
# Ratios (cell 122, with the unified weight)
# --------------------------------------------------------------------------- #
def compute_ratios(df: pd.DataFrame, topic_col: str, base_year: int,
                   cfg: dict) -> pd.DataFrame:
    d = df[[ID_COL, "year", topic_col]].copy()
    d = d[d[topic_col] != "None"]
    d[topic_col] = pd.to_numeric(d[topic_col], errors="coerce")
    d = d[d[topic_col].notna() & (d[topic_col] != -1)]
    d[topic_col] = d[topic_col].astype(int)
    d["year"] = d["year"].astype(int)

    rows = []
    for topic, g in d.groupby(topic_col):
        total = len(g)
        new_ratio = (g["year"] == base_year).sum() / total if total else 0.0
        weighted = common.retention_ratio(g["year"], base_year, cfg)
        rows.append({"Topic": int(topic), "Total": total,
                     "New_Ratio": round(new_ratio, 4),
                     "Weighted_Ratio": round(weighted, 4)})
    return pd.DataFrame(rows)


def clean_mapping(mapping_df: pd.DataFrame, col_from: str, col_to: str) -> pd.DataFrame:
    df = mapping_df.copy()
    for col in (col_from, col_to):
        df[col] = pd.to_numeric(df[col].replace("None", np.nan), errors="coerce")
    df = df.dropna(subset=[col_from, col_to])
    df[col_from] = df[col_from].astype(int)
    df[col_to] = df[col_to].astype(int)
    return df[(df[col_from] != -1) & (df[col_to] != -1)]


# --------------------------------------------------------------------------- #
# Path search (cell 130)
# --------------------------------------------------------------------------- #
def build_family_paths(start_topic, year_configs, mappings, year_positions,
                       max_branches=99):
    def _recurse(topic, year_idx):
        year = year_configs[year_idx]["year"]
        if topic not in year_positions.get(year, {}):
            return []
        x, y, total = year_positions[year][topic]
        node = {"year": year, "topic": topic, "x": x, "y": y, "total": total}
        if year_idx >= len(year_configs) - 1:
            return [[node]]

        key = (year, year_configs[year_idx + 1]["year"])
        to_year = key[1]
        all_paths = []
        if key in mappings:
            mdf = mappings[key]
            nxt = mdf[mdf["from_topic"] == topic]
            candidates = [(int(r.to_topic), year_positions[to_year][int(r.to_topic)][2])
                          for r in nxt.itertuples()
                          if int(r.to_topic) in year_positions.get(to_year, {})]
            candidates.sort(key=lambda t: t[1], reverse=True)
            for nt, _ in candidates[:max_branches]:
                for sp in _recurse(nt, year_idx + 1):
                    all_paths.append([node] + sp)
        if not all_paths:
            all_paths.append([node])
        return all_paths

    return _recurse(start_topic, 0)


def plot_family_panel(ax, paths, family_color, panel_title, fs=1.0):
    auto_colors = {}
    for path in paths:
        auto_colors[(path[0]["year"], path[0]["topic"])] = STRATEGY_STYLES["origin"]["color"]
        for i in range(len(path) - 1):
            p0, p1 = path[i], path[i + 1]
            key = (p1["year"], p1["topic"])
            strategy = classify_movement(p1["x"] - p0["x"], p1["y"] - p0["y"])
            auto_colors[key] = STRATEGY_STYLES[strategy]["color"]

    texts, drawn = [], set()
    for path in paths:
        for i in range(len(path) - 1):
            p0, p1 = path[i], path[i + 1]
            colour = auto_colors.get((p1["year"], p1["topic"]), family_color)
            ax.annotate("", xy=(p1["x"], p1["y"]), xytext=(p0["x"], p0["y"]),
                        arrowprops=dict(arrowstyle="->", color=colour, lw=1.6, alpha=0.75),
                        zorder=3)
        for p in path:
            key = (p["year"], p["topic"])
            colour = auto_colors.get(key, family_color)
            ax.scatter(p["x"], p["y"], s=max(p["total"] * 20, 80), color=colour,
                       edgecolors="black", linewidth=0.8, alpha=0.75, zorder=4)
            if key not in drawn:
                drawn.add(key)
                texts.append(ax.text(p["x"], p["y"], f"T{p['topic']}\n({p['year']})",
                                     fontsize=9*fs, fontweight="bold", color=colour,
                                     bbox=dict(boxstyle="round,pad=0.3", fc="white",
                                               ec=colour, alpha=0.9, linewidth=1.2),
                                     zorder=5))

    if adjust_text is not None and texts:
        adjust_text(texts, ax=ax,
                    arrowprops=dict(arrowstyle="-", color="gray", lw=0.4, alpha=0.3),
                    force_text=(0.8, 0.8), force_points=(0.5, 0.5),
                    expand_text=(1.2, 1.4))

    ax.set_title(panel_title, fontsize=12*fs, fontweight="bold", pad=12)
    ax.set_xlabel("Recency ratio", fontsize=13*fs, fontweight="bold",
                  fontname="Times New Roman")
    ax.set_ylabel("Retention ratio", fontsize=13*fs, fontweight="bold",
                  fontname="Times New Roman")
    ax.grid(True, alpha=0.15, linestyle="--")
    ax.tick_params(labelsize=10*fs)


# --------------------------------------------------------------------------- #
def build(run: str, firm: str, years: list[int], family_a: int, family_b: int,
          max_branches: int,
          figsize: tuple[float, float] = (16.0, 7.0),
          fs: float = 1.0, dpi: int = 300) -> Path:
    cfg = common.load_config(mode=run)
    wide, _ = s4_link.load_assignments(cfg)
    master = pd.read_csv(common.stage_dir(cfg, "snapshots", create=False) / "master.csv",
                         encoding="utf-8-sig", low_memory=False)
    master["firm"] = master["출원인대표명"].astype(str).str.split("|").str[0]
    result = wide.merge(master[[ID_COL, "year", "firm"]], on=ID_COL, how="left")
    topic_cols = [c for c in result.columns if c.startswith("Topic_")]
    result[topic_cols] = result[topic_cols].fillna("None")
    df = result[result["firm"] == firm].copy()

    year_configs = [{"year": y, "ratios_df": compute_ratios(df, f"Topic_{y}", y, cfg)}
                    for y in years]
    year_positions = {
        cfg_["year"]: {int(r.Topic): (r.New_Ratio, r.Weighted_Ratio, r.Total)
                       for r in cfg_["ratios_df"].itertuples() if int(r.Topic) != -1}
        for cfg_ in year_configs
    }

    links = common.stage_dir(cfg, "links", create=False)
    mappings = {}
    for y0, y1 in zip(years, years[1:]):
        f = links / f"transitions_{y0}_{y1}.csv"
        mappings[(y0, y1)] = clean_mapping(pd.read_csv(f, encoding="utf-8-sig"),
                                           "from_topic", "to_topic")

    paths_a = [p for p in build_family_paths(family_a, year_configs, mappings,
                                             year_positions, max_branches) if len(p) >= 2]
    paths_b = [p for p in build_family_paths(family_b, year_configs, mappings,
                                             year_positions, max_branches) if len(p) >= 2]

    xs = [p["x"] for paths in (paths_a, paths_b) for path in paths for p in path]
    ys = [p["y"] for paths in (paths_a, paths_b) for path in paths for p in path]
    xm, ym = (max(xs) - min(xs)) * 0.15, (max(ys) - min(ys)) * 0.15
    xlim, ylim = (min(xs) - xm, max(xs) + xm), (min(ys) - ym, max(ys) + ym)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, sharey=True)
    for ax, paths, colour, title in (
        (ax1, paths_a, "#FF7F0E", f"(a) T{family_a} Family ({years[0]}→):\nDivergent Repositioning"),
        (ax2, paths_b, "#1F77B4", f"(b) T{family_b} Family ({years[0]}→):\nStable Exploitation"),
    ):
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        plot_family_panel(ax, paths, colour, title, fs)

    handles = [plt.Line2D([0], [0], marker="o", color="w", markersize=13 * fs,
                          markerfacecolor=v["color"], label=v["label"])
               for k, v in STRATEGY_STYLES.items() if k != "origin"]
    plt.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=True,
               edgecolor="gray", fontsize=13 * fs)

    out = ROOT / "runs" / run / "figures"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"fig12_{firm.split()[0].lower()}_branches{max_branches}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"family A paths: {len(paths_a)}, family B paths: {len(paths_b)}")
    for y in years:
        print(f"  {y}: {len(year_positions[y])} topics with metrics")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description="Figure 12")
    ap.add_argument("--run", default="paper")
    ap.add_argument("--firm", default="HEWLETT PACKARD CO")
    ap.add_argument("--years", default="2016,2017,2018")
    ap.add_argument("--family-a", type=int, default=1)
    ap.add_argument("--family-b", type=int, default=4)
    ap.add_argument("--figsize-cm", dest="figsize_cm", default=None,
                    help="canvas width,height in centimetres (overrides --figsize)")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--font-scale", dest="fs", type=float, default=1.0,
                    help="multiply every font size")
    ap.add_argument("--figsize", default="16,7",
                    help="canvas width,height in inches")
    ap.add_argument("--max-branches", type=int, default=99,
                    help="4 reproduces the published figure")
    args = ap.parse_args()

    years = [int(y) for y in args.years.split(",")]
    if args.figsize_cm:
        w, h = (float(v) / 2.54 for v in args.figsize_cm.split(","))
    else:
        w, h = (float(v) for v in args.figsize.split(","))
    print("figure 12:", build(args.run, args.firm, years, args.family_a,
                              args.family_b, figsize=(w, h),
                              max_branches=args.max_branches, fs=args.fs, dpi=args.dpi))


if __name__ == "__main__":
    main()
