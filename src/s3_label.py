# -*- coding: utf-8 -*-
"""s3 - Name each topic with an LLM.

Reads the keywords and representative documents produced by s2 and asks the
model for a short label. Labels already present in the cache directory are
reused, and every year is written as soon as it finishes, so an interrupted
run costs nothing to resume.

The API key comes from the OPENAI_API_KEY environment variable; never put it
in the code or the config.

    put the key in .env, then:
    python src/s3_label.py --mode filing
"""
from __future__ import annotations

import argparse
import ast
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

PROMPT = """You have a topic described by the following keywords: {keywords}
The topic contains these documents: {documents}

Context:
- Topic domain: {domain}
- Focus: Identify the specific technology area or subfield within {domain}

Task:
Generate a {lo}-{hi} word label that identifies the technology area within {domain}

Requirements:
- Label must describe the specific technology field or application area
- Must be distinct from these existing labels: {excluding}
- Output ONLY the label text
- No explanations, punctuation, or additional text

Label:"""


def as_list(value) -> list:
    """Representation / Representative_Docs come back from csv as strings."""
    if isinstance(value, list):
        return value
    try:
        parsed = ast.literal_eval(str(value))
        return parsed if isinstance(parsed, list) else [str(value)]
    except (ValueError, SyntaxError):
        return [str(value)]


def load_cache(cfg: dict) -> dict[int, pd.DataFrame]:
    """Existing labels per year, kept as a frame so the cluster sizes can be
    checked before the labels are trusted."""
    cache_dir = cfg["label"].get("cache_dir")
    if not cache_dir:
        return {}
    path = common.resolve(cache_dir)
    if not path.exists():
        return {}

    cached: dict[int, pd.DataFrame] = {}
    for f in sorted(path.glob("*_labels.csv")) + sorted(path.glob("*_result_topic.xlsx")):
        year = int(f.name.split("_")[0])
        df = pd.read_csv(f, encoding="utf-8-sig") if f.suffix == ".csv" else pd.read_excel(f)
        if {"Topic", "Name"} <= set(df.columns):
            cached[year] = df
    return cached


def cache_matches(info: pd.DataFrame, cached: pd.DataFrame) -> bool:
    """Topic ids alone are not enough: the same number means a different cluster
    once the clustering is re-run. Require identical cluster sizes as well."""
    if "Count" not in info.columns or "Count" not in cached.columns:
        return False
    a = info.set_index("Topic")["Count"].sort_index()
    b = cached.set_index("Topic")["Count"].sort_index()
    return a.equals(b)


def make_client():
    common.load_env()
    key = os.environ.get("OPENAI_API_KEY")
    if not key or "REPLACE" in key:
        raise SystemExit("Set OPENAI_API_KEY in .env (or the shell) before running s3")
    from openai import OpenAI
    return OpenAI(api_key=key)


def label_year(cfg, client, info: pd.DataFrame, year: int) -> pd.DataFrame:
    lo, hi = cfg["label"]["words"]
    model = cfg["label"]["model"]
    # Some models (gpt-5) reject an explicit temperature; null means "omit it".
    temperature = cfg["label"].get("temperature")
    domain = cfg["label"].get("domain", "3D printing technology")

    rows, excluding = [], []
    for r in info.itertuples():
        topic = int(r.Topic)
        if topic == -1:
            rows.append({"Topic": topic, "Name": "Outlier"})
            continue

        prompt = PROMPT.format(
            keywords=", ".join(as_list(r.Representation)),
            documents=" ".join(as_list(getattr(r, "Representative_Docs", ""))[:3])[:2000],
            domain=domain, lo=lo, hi=hi,
            excluding=", ".join(excluding) if excluding else "(none yet)",
        )
        kwargs = {"model": model, "messages": [{"role": "user", "content": prompt}]}
        if temperature is not None:
            kwargs["temperature"] = temperature
        resp = client.chat.completions.create(**kwargs)
        name = resp.choices[0].message.content.strip().replace('"', "")
        excluding.append(name)
        rows.append({"Topic": topic, "Name": name})
        common.log(cfg, f"[s3] {year} T{topic}: {name}")

    return pd.DataFrame(rows)


def run(cfg: dict, years: list[int] | None = None) -> pd.DataFrame:
    topics_dir = common.input_dir(cfg, "topics")
    out = common.stage_dir(cfg, "labels")
    cache = load_cache(cfg)
    client = None

    files = sorted(topics_dir.glob("*_info.csv"))
    if not files:
        raise FileNotFoundError(f"no topic info in {topics_dir}; run s2 first")

    summary = []
    for f in files:
        year = int(f.name.split("_")[0])
        if years and year not in years:
            continue

        target = out / f"{year}_labels.csv"
        if target.exists():
            common.log(cfg, f"[s3] {year}: already written, skipped")
            continue

        info = pd.read_csv(f, encoding="utf-8-sig")
        if year in cache and cache_matches(info, cache[year]):
            names = dict(zip(cache[year]["Topic"], cache[year]["Name"]))
            labels = pd.DataFrame({"Topic": info["Topic"],
                                   "Name": info["Topic"].map(names)})
            source = "cache"
        else:
            client = client or make_client()
            labels = label_year(cfg, client, info, year)
            source = "generated"

        labels.to_csv(target, index=False, encoding="utf-8-sig")
        summary.append({"year": year, "topics": len(labels), "source": source})
        common.log(cfg, f"[s3] {year}: {len(labels)} labels ({source})")

    summary = pd.DataFrame(summary)
    common.record(cfg, "s3_label", {
        "model": cfg["label"]["model"],
        "domain": cfg["label"].get("domain", "3D printing technology"),
        "per_year": {int(r.year): {"topics": int(r.topics), "source": r.source}
                     for r in summary.itertuples()} if len(summary) else {},
    })
    common.log(cfg, f"[s3] written to {out}")
    common.log(cfg)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="s3 LLM topic labelling")
    ap.add_argument("--config", default=None)
    ap.add_argument("--mode", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--from", dest="source", default=None,
                    help="run directory to read inputs from")
    ap.add_argument("--years", default=None, help="e.g. 2013,2014")
    args = ap.parse_args()

    cfg = common.load_config(args.config, mode=args.mode, tag=args.tag,
                             source=args.source)
    years = [int(y) for y in args.years.split(",")] if args.years else None
    run(cfg, years)


if __name__ == "__main__":
    main()
