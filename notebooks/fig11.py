# -*- coding: utf-8 -*-
"""Figure 11 - Selected Roots Overlay (2 firms).

Port of cells 106 / 107 / 115 of 260325_analysis_BERTopic_bk.ipynb. Only the
data loading is changed: topic assignments and filing years come from a run
directory instead of in-notebook variables. Plotting is unchanged.

    python notebooks/fig11.py --run paper
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import common  # noqa: E402
import s4_link  # noqa: E402

ID_COL = "번호"
FILING_YEAR_COL = "year"

# Topics inspected per year (original hard-coded list).
ROUTE_TOPICS_BY_YEAR = {
    2014: [15],
    2015: [5, 13, 34],
    2016: [11, 37, 16, 35, 29],
    2017: [18, 41, 27, 57, 40],
    2018: [25, 90, 45, 20, 81, 55],
    2019: [25, 81, 46, 23, 86, 53],
    2020: [53, 70, 90, 40, 17, 98, 54],
    2021: [156, 160, 70, 99, 47, 11, 95, 62],
    2022: [133, 201, 77, 95, 40, 97, 106, 187, 99, 66],
}

ROUTES = [
    [5, 11, 18, 25, 25, 53],
    [5, 11, 18, 25, 25, 70],
    [5, 11, 18, 90, 81, 90],
]
YEARS = [2015, 2016, 2017, 2018, 2019, 2020]

SELECTED_FIRMS = ["GENERAL ELECTRIC CO", "BOEING CO"]
FIRM_COLORS = {"BOEING CO": "#d62728", "GENERAL ELECTRIC CO": "#9467bd"}
ABBR = {"BOEING CO": "BOEING", "GENERAL ELECTRIC CO": "GE"}


# --------------------------------------------------------------------------- #
# Metrics (cells 106 and 107)
# --------------------------------------------------------------------------- #
def new_entry_ratio(df: pd.DataFrame) -> pd.DataFrame:
    years = sorted(ROUTE_TOPICS_BY_YEAR.keys())
    topic_cols = [f"Topic_{y}" for y in years]

    long_df = df.melt(id_vars=[ID_COL], value_vars=topic_cols,
                      var_name="topic_year", value_name="topic_id")
    long_df["year"] = long_df["topic_year"].str.replace("Topic_", "", regex=False).astype(int)
    long_df = long_df[long_df["topic_id"] != "None"].copy()
    long_df["topic_id"] = pd.to_numeric(long_df["topic_id"], errors="coerce")
    long_df = long_df[long_df["topic_id"].notna()].copy()
    long_df = long_df[long_df["topic_id"] != -1].copy()

    # A patent is a new entry when it was absent from the previous year.
    prev_df = df.melt(id_vars=[ID_COL], value_vars=topic_cols,
                      var_name="topic_year", value_name="topic_raw")
    prev_df["year"] = prev_df["topic_year"].str.replace("Topic_", "", regex=False).astype(int)
    prev_df = prev_df.sort_values([ID_COL, "year"])
    prev_df["prev_raw"] = prev_df.groupby(ID_COL)["topic_raw"].shift(1)

    long_df = long_df.merge(prev_df[[ID_COL, "year", "prev_raw"]],
                            on=[ID_COL, "year"], how="left")
    long_df["is_new_entry"] = (long_df["prev_raw"] == "None")

    parts = [long_df[(long_df["year"] == y) & (long_df["topic_id"].isin(topics))]
             for y, topics in ROUTE_TOPICS_BY_YEAR.items()]
    route_long = pd.concat(parts, ignore_index=True)

    summary = (route_long.groupby(["year", "topic_id"], as_index=False)
               .agg(firm_topic_patents=(ID_COL, "count"),
                    new_entries=("is_new_entry", "sum")))
    summary["new_entry_ratio"] = summary["new_entries"] / summary["firm_topic_patents"]
    return summary.sort_values(["year", "topic_id"]).reset_index(drop=True)


def retention_metrics(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rows = []
    for t, topics in sorted(ROUTE_TOPICS_BY_YEAR.items()):
        col = f"Topic_{t}"
        if col not in df.columns:
            continue
        tmp = df[[ID_COL, FILING_YEAR_COL, col]].copy()
        tmp = tmp[tmp[col] != "None"]
        tmp["topic_id"] = pd.to_numeric(tmp[col], errors="coerce")
        tmp = tmp[tmp["topic_id"].notna() & (tmp["topic_id"] != -1)]
        tmp["topic_id"] = tmp["topic_id"].astype(int)
        tmp = tmp[tmp["topic_id"].isin(topics)]

        for topic_id, g in tmp.groupby("topic_id"):
            rows.append({"analysis_year": t, "topic_id": int(topic_id),
                         "n_patents": len(g),
                         "weighted_retention": common.retention_ratio(
                             g[FILING_YEAR_COL], t, cfg)})
    return pd.DataFrame(rows).sort_values(["analysis_year", "topic_id"]).reset_index(drop=True)


def build_firm_plot(run: str) -> dict[str, pd.DataFrame]:
    cfg = common.load_config(mode=run)
    wide, _ = s4_link.load_assignments(cfg)
    master = pd.read_csv(common.stage_dir(cfg, "snapshots", create=False) / "master.csv",
                         encoding="utf-8-sig", low_memory=False)
    master["firm"] = master["출원인대표명"].astype(str).str.split("|").str[0]
    result = wide.merge(master[[ID_COL, "year", "firm"]], on=ID_COL, how="left")

    # The original table marked absence with the string 'None', which is what
    # the new-entry test compares against.
    topic_cols = [c for c in result.columns if c.startswith("Topic_")]
    result[topic_cols] = result[topic_cols].fillna("None")

    route_points = {(YEARS[i], t) for route in ROUTES for i, t in enumerate(route)}

    firm_plot = {}
    for firm in SELECTED_FIRMS:
        df = result[result["firm"] == firm].copy()
        summary = new_entry_ratio(df)
        metric = retention_metrics(df, cfg)
        plot_df = summary.merge(
            metric, left_on=["year", "topic_id"],
            right_on=["analysis_year", "topic_id"], how="inner")
        plot_df = plot_df[[(r.analysis_year, r.topic_id) in route_points
                           for r in plot_df.itertuples()]]
        firm_plot[firm] = plot_df[["analysis_year", "topic_id", "new_entry_ratio",
                                   "weighted_retention", "firm_topic_patents"]]
    return firm_plot


# --------------------------------------------------------------------------- #
# Label placement and plot (cell 115, unchanged)
# --------------------------------------------------------------------------- #
BOX_W, BOX_H = 0.060, 0.013
LEFT_X_THRESH = 0.06
MIN_S, MAX_S, GAMMA = 35, 520, 0.90


def bbox_overlap(a, b):
    return not (a[1] < b[0] or a[0] > b[1] or a[3] < b[2] or a[2] > b[3])


def plot(firm_plot: dict[str, pd.DataFrame], path: Path,
         label_size: int = 9, axis_size: int | None = None) -> Path:
    # The box and offset constants below were tuned at 9 pt. Scale them with
    # the label size so the spacing between labels stays proportional.
    scale = label_size / 9.0
    box_w, box_h = BOX_W * scale, BOX_H * scale
    placed_boxes_global: list = []
    placed_boxes_left_by_firm = {f: [] for f in SELECTED_FIRMS}

    cand_offsets = []
    for r in [v * scale for v in (0.006, 0.009, 0.012, 0.016, 0.022)]:
        for a in np.deg2rad([30, 60, 90, 120, 150, 210, 240, 270, 300, 330]):
            cand_offsets.append((r * np.cos(a), r * np.sin(a)))

    def place_local(x, y):
        for dx, dy in cand_offsets:
            x0, y0 = x + dx, y + dy
            box = (x0, x0 + box_w, y0, y0 + box_h)
            if not any(bbox_overlap(box, pb) for pb in placed_boxes_global):
                placed_boxes_global.append(box)
                return x0, y0
        x0, y0 = x + 0.02 * scale, y + 0.02 * scale
        placed_boxes_global.append((x0, x0 + box_w, y0, y0 + box_h))
        return x0, y0

    def place_left_near(x, y, firm):
        boxes = placed_boxes_left_by_firm[firm]
        base_dx, base_dy, step, tries = 0.008 * scale, 0.004 * scale, 0.004 * scale, 22
        for k in range(tries):
            sign = 1 if (k % 2 == 0) else -1
            dy = base_dy + sign * (k // 2) * step
            x0, y0 = x + base_dx, y + dy
            box = (x0, x0 + box_w, y0, y0 + box_h)
            if not any(bbox_overlap(box, pb) for pb in boxes):
                boxes.append(box)
                return x0, y0
        x0, y0 = x + 0.012 * scale, y + 0.012 * scale
        boxes.append((x0, x0 + box_w, y0, y0 + box_h))
        return x0, y0

    plt.figure(figsize=(10, 7))
    all_n = np.concatenate([firm_plot[f]["firm_topic_patents"].values
                            for f in SELECTED_FIRMS]).astype(float)
    n_max = max(all_n.max(), 1.0)

    for firm in SELECTED_FIRMS:
        pdf = firm_plot[firm].copy()
        lc = FIRM_COLORS.get(firm, "black")

        for route in ROUTES:
            for i in range(len(route) - 1):
                y1, t1 = YEARS[i], int(route[i])
                y2, t2 = YEARS[i + 1], int(route[i + 1])
                p1 = pdf[(pdf["analysis_year"] == y1) & (pdf["topic_id"] == t1)]
                p2 = pdf[(pdf["analysis_year"] == y2) & (pdf["topic_id"] == t2)]
                if p1.empty or p2.empty:
                    continue
                x1, y1v = float(p1["new_entry_ratio"].iloc[0]), float(p1["weighted_retention"].iloc[0])
                x2, y2v = float(p2["new_entry_ratio"].iloc[0]), float(p2["weighted_retention"].iloc[0])
                # An arrow rather than a plain segment, so the direction of
                # movement from one year to the next is readable.
                plt.annotate("", xy=(x2, y2v), xytext=(x1, y1v),
                             arrowprops=dict(arrowstyle="-|>", color=lc,
                                             lw=2.6, alpha=0.85,
                                             shrinkA=6, shrinkB=6,
                                             mutation_scale=18),
                             zorder=2)

        n = pdf["firm_topic_patents"].values.astype(float)
        sizes = MIN_S + ((n / n_max) ** GAMMA) * (MAX_S - MIN_S)
        plt.scatter(pdf["new_entry_ratio"], pdf["weighted_retention"], s=sizes,
                    color=lc, alpha=0.92, edgecolor="white", linewidth=1.2, zorder=3)

        pdf_sorted = pdf.sort_values(["new_entry_ratio", "weighted_retention"]).reset_index(drop=True)
        for _, r in pdf_sorted.iterrows():
            x, y = float(r["new_entry_ratio"]), float(r["weighted_retention"])
            label = f"{ABBR.get(firm, firm)}:{int(r['analysis_year'])}-{int(r['topic_id'])}"
            x0, y0 = (place_left_near(x, y, firm) if x <= LEFT_X_THRESH else place_local(x, y))
            plt.annotate(label, xy=(x, y), xytext=(x0, y0), textcoords="data",
                         fontsize=label_size, color=lc,
                         bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.72),
                         arrowprops=dict(arrowstyle="-", color=lc, lw=0.8, alpha=0.22,
                                         shrinkA=2, shrinkB=2),
                         zorder=4)

    axis_pt = axis_size or label_size + 2
    plt.xlabel("Recency ratio", fontsize=axis_pt, fontweight="bold",
               fontname="Times New Roman")
    plt.ylabel("Retention ratio", fontsize=axis_pt, fontweight="bold",
               fontname="Times New Roman")
    plt.xticks(fontsize=axis_pt - 1)
    plt.yticks(fontsize=axis_pt - 1)
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description="Figure 11")
    ap.add_argument("--run", default="paper")
    ap.add_argument("--label-size", dest="label_size", type=int, default=9,
                    help="point size of the node labels (9 matches the notebook)")
    args = ap.parse_args()

    firm_plot = build_firm_plot(args.run)
    out = ROOT / "runs" / args.run / "figures"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for firm, pdf in firm_plot.items():
        print(f"{firm}: {len(pdf)} route points")
        d = pdf.copy()
        d.insert(0, "firm", firm)
        rows.append(d)
    table = pd.concat(rows, ignore_index=True).sort_values(
        ["firm", "analysis_year", "topic_id"])
    table.to_csv(out / "fig11_points.csv", index=False, encoding="utf-8-sig")

    print("points:", out / "fig11_points.csv")
    name = ("fig11_selected_roots.png" if args.label_size == 9
            else f"fig11_selected_roots_lbl{args.label_size}.png")
    print("figure 11:", plot(firm_plot, out / name, args.label_size))


if __name__ == "__main__":
    main()
