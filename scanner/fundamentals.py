"""Fundamentals for the setup rating: Yahoo's current growth, margin, return on equity and debt figures.

Yahoo only gives the CURRENT figures (no history), so a fundamentals score can be shown for today's watchlist but cannot
be tested against the past: the study (`scanner/rating_study.py`) leaves it out. Figures are looked up for watchlist
names, stored in reference/fundamentals/<market>.csv (committed) and refreshed after `fund_stale_days`. A failed lookup
leaves the file alone and never stops a scan, exactly like the sector map.

Score (0-100), the average of the parts a name has (at least `min_fund_parts` of the five):
    revenue growth    min(max(g, 0) / rev_full, 1)           year-on-year, Yahoo's most recent quarter
    earnings growth   min(max(g, 0) / eps_full, 1)
    profit margin     min(max(m, 0) / margin_full, 1)
    return on equity  min(max(r, 0) / roe_full, 1)
    debt              min(max(1 - (D / E) / debt_zero, 0), 1)   D / E as a multiple (Yahoo quotes it in percent)
Negative growth, margin or return scores 0 for that part; a missing part is left out, not counted as 0.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from scanner.config import PROJECT_ROOT, RatingConfig

REFERENCE_DIR = PROJECT_ROOT / "reference" / "fundamentals"
NUMERIC = ["revenue_growth", "earnings_growth", "profit_margin", "roe", "debt_to_equity", "market_cap"]
MAP_COLUMNS = ["symbol"] + NUMERIC + ["as_of", "status"]
Fetch = Callable[[str], "dict | None"]


def map_path(market: str, directory: Path = REFERENCE_DIR) -> Path:
    return Path(directory) / f"{market}.csv"


def load_map(market: str, directory: Path = REFERENCE_DIR) -> pd.DataFrame:
    """The stored figures indexed by the symbol used in the price panels; empty (right columns) when there is no file."""
    path = map_path(market, directory)
    if not path.exists():
        return pd.DataFrame(columns=MAP_COLUMNS[1:], index=pd.Index([], name="symbol"))
    df = pd.read_csv(path, dtype=str, keep_default_na=False).set_index("symbol")[MAP_COLUMNS[1:]]
    df[NUMERIC] = df[NUMERIC].apply(pd.to_numeric, errors="coerce")
    return df


def save_map(df: pd.DataFrame, market: str, directory: Path = REFERENCE_DIR) -> Path:
    path = map_path(market, directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.reset_index().rename(columns={"index": "symbol"}).sort_values("symbol")[MAP_COLUMNS]
    tmp = path.with_suffix(".tmp")
    out.to_csv(tmp, index=False, float_format="%.6g")
    tmp.replace(path)
    return path


def yahoo_fetch(symbol: str) -> dict | None:
    """Yahoo's figures for one symbol, or None when it has none of the five. Network errors raise."""
    import yfinance as yf

    info = yf.Ticker(symbol).info
    got = {
        "revenue_growth": info.get("revenueGrowth"),
        "earnings_growth": info.get("earningsGrowth", info.get("earningsQuarterlyGrowth")),
        "profit_margin": info.get("profitMargins"),
        "roe": info.get("returnOnEquity"),
        "debt_to_equity": info.get("debtToEquity"),
        "market_cap": info.get("marketCap"),
    }
    clean = {k: float(v) for k, v in got.items() if isinstance(v, (int, float)) and np.isfinite(v)}
    return clean if any(k in clean for k in NUMERIC[:5]) else None


@dataclass
class UpdateStats:
    looked_up: int = 0
    with_figures: int = 0
    none: int = 0
    errors: int = 0
    stopped_early: bool = False
    skipped_for_cap: int = 0


def needs_lookup(row: pd.Series | None, today: date, rc: RatingConfig) -> bool:
    """Not stored; or stored with figures more than fund_stale_days ago; or without any more than fund_retry_days ago."""
    if row is None:
        return True
    try:
        age = (today - date.fromisoformat(row["as_of"])).days
    except (ValueError, TypeError):
        return True
    return age >= (rc.fund_stale_days if row["status"] == "ok" else rc.fund_retry_days)


def update_map(symbols: list[str], current: pd.DataFrame, rc: RatingConfig, fetch: Fetch = yahoo_fetch,
               today: date | None = None, pause: float = 0.0, max_consecutive_errors: int = 8,
               ) -> tuple[pd.DataFrame, UpdateStats]:
    """Look up the symbols whose figures are missing or stale, in the order given, at most fund_max_new_per_run.
    A network error leaves the symbol alone; `max_consecutive_errors` in a row means Yahoo is refusing us: stop for now."""
    today = today or date.today()
    out = current.copy()
    stats = UpdateStats()
    todo = [s for s in dict.fromkeys(symbols) if needs_lookup(out.loc[s] if s in out.index else None, today, rc)]
    stats.skipped_for_cap = max(0, len(todo) - rc.fund_max_new_per_run)
    streak = 0
    for s in todo[: rc.fund_max_new_per_run]:
        try:
            got = fetch(s)
        except Exception:  # noqa: BLE001 - any failure of the source is the same to us: try again next run
            stats.errors += 1
            streak += 1
            if streak >= max_consecutive_errors:
                stats.stopped_early = True
                break
            continue
        streak = 0
        stats.looked_up += 1
        row = {c: np.nan for c in NUMERIC}
        row.update(got or {})
        out.loc[s, NUMERIC + ["as_of", "status"]] = [row[c] for c in NUMERIC] + [today.isoformat(), "ok" if got else "none"]
        stats.with_figures += bool(got)
        stats.none += not got
        if pause:
            time.sleep(pause)
    out.index.name = "symbol"
    out[NUMERIC] = out[NUMERIC].apply(pd.to_numeric, errors="coerce")
    return out, stats


def score(figures: pd.DataFrame, rc: RatingConfig) -> pd.Series:
    """0-100 fundamentals score per row of `figures` (columns as NUMERIC), NaN with fewer than min_fund_parts figures."""
    f = figures
    parts = pd.DataFrame({
        "rev": (f["revenue_growth"].clip(lower=0) / rc.rev_full).clip(upper=1),
        "eps": (f["earnings_growth"].clip(lower=0) / rc.eps_full).clip(upper=1),
        "margin": (f["profit_margin"].clip(lower=0) / rc.margin_full).clip(upper=1),
        "roe": (f["roe"].clip(lower=0) / rc.roe_full).clip(upper=1),
        # Yahoo's debt/equity is in percent (154 = 1.54x): score 1 with no debt, 0 at debt_zero x equity or more
        "debt": (1 - (f["debt_to_equity"] / 100) / rc.debt_zero).clip(lower=0, upper=1),
    })
    n = parts.notna().sum(axis=1)
    return (100 * parts.mean(axis=1)).where(n >= rc.min_fund_parts)
