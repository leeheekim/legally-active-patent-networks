# -*- coding: utf-8 -*-
"""공통 유틸 — 모든 단계(s1~s6)가 import 합니다.

제공하는 것:
    load_config()  설정 읽기
    run_dir()      결과 폴더 경로 (runs/{mode}[_{tag}]/)
    log()          화면 + log.txt 동시 출력
    record()       manifest.json 에 단계별 입출력 건수 기록
    file_info()    입력 파일 크기/해시
"""
from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# 설정
# --------------------------------------------------------------------------- #
def load_config(path: str | Path | None = None, **overrides) -> dict:
    """config.yaml 을 읽고, 키워드 인자로 일부 값을 덮어씁니다.

    예: load_config(mode="filing", tag="theta15")
    """
    path = Path(path) if path else ROOT / "config.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key, value in overrides.items():
        if value is None:
            continue
        if key in ("mode", "tag", "source"):
            cfg["run"][key] = value
        else:
            cfg[key] = value
    cfg["_config_path"] = str(path)
    return cfg


def load_env(path: str | Path | None = None) -> None:
    """Read KEY=VALUE lines from .env into os.environ. Existing values win, so
    a shell variable always overrides the file."""
    import os

    env_file = Path(path) if path else ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def resolve(p: str | Path) -> Path:
    """상대경로를 pipeline/ 기준 절대경로로."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


# --------------------------------------------------------------------------- #
# 결과 폴더
# --------------------------------------------------------------------------- #
def run_dir(cfg: dict, create: bool = True) -> Path:
    """runs/{mode}[_{tag}]/  — 조건이 폴더 이름에 드러나게."""
    tag = (cfg["run"].get("tag") or "").strip()
    name = cfg["run"]["mode"] + (f"_{tag}" if tag else "")
    d = ROOT / "runs" / name
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def input_dir(cfg: dict, name: str) -> Path:
    """Where a stage reads from.

    A tagged run's own output wins when it exists, so a sensitivity run that
    changes an early stage feeds its own result to the later ones. Everything
    it did not itself produce falls back to the base run, so the tag directory
    only ever holds what the varied setting actually changed.
    """
    src = cfg["run"].get("source") or cfg["run"]["mode"]
    own = run_dir(cfg, create=False) / name
    if own.exists() and any(own.iterdir()):
        return own
    return ROOT / "runs" / src / name


def stage_dir(cfg: dict, name: str, create: bool = True) -> Path:
    d = run_dir(cfg, create=create) / name
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


# --------------------------------------------------------------------------- #
# 로그 / manifest
# --------------------------------------------------------------------------- #
def log(cfg: dict, msg: str = "") -> None:
    line = f"[{datetime.now():%m-%d %H:%M:%S}] {msg}" if msg else ""
    print(line, flush=True)
    with open(run_dir(cfg) / "log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def retention_ratio(filing_years, analysis_year: int, cfg: dict) -> float:
    """Weighted share of patents filed before the analysis year.

        w(y) = 1 / (y - weight_base_year)

    Longer-held patents weigh more. This is the only definition of the weight
    in the project; s6 and the figure scripts all call it so the three copies
    that used to drift apart cannot come back.
    """
    import pandas as pd

    base = int(cfg["portfolio"]["weight_base_year"])
    fy = pd.to_numeric(pd.Series(filing_years), errors="coerce").dropna().astype(int)
    if len(fy) == 0:
        return float("nan")
    past = fy[fy < analysis_year]
    if len(past) == 0:
        return 0.0
    return sum((cnt / len(fy)) * (1.0 / (y - base))
               for y, cnt in past.value_counts().items())


def record(cfg: dict, stage: str, info: dict) -> None:
    """단계별 입출력 건수를 manifest.json 에 누적 기록.

    '몇 건 넣어서 몇 건 나왔는지'가 남아야 나중에 숫자를 추적할 수 있습니다.
    """
    path = run_dir(cfg) / "manifest.json"
    m = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    m["config"] = {k: v for k, v in cfg.items() if not k.startswith("_")}
    m["env"] = env_info()
    m.setdefault("stages", {})
    m["stages"][stage] = {
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        **info,
    }
    path.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")


def file_info(path: str | Path) -> dict:
    """입력 파일이 바뀌었는지 알 수 있도록 크기 + md5 를 남깁니다."""
    path = Path(path)
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"name": path.name, "bytes": path.stat().st_size, "md5": h.hexdigest()}


def env_info(packages=("pandas", "numpy")) -> dict:
    """라이브러리 버전 — UMAP 등은 버전에 따라 결과가 달라지므로 기록해 둡니다."""
    versions = {}
    for name in packages:
        try:
            versions[name] = __import__(name).__version__
        except Exception:
            versions[name] = None
    return {"python": platform.python_version(), "packages": versions}
