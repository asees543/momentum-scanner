"""Setup rating (0-100) for watchlist names: how good does the setup look, on five factors.

    momentum       average of the 3-month and 6-month return percentile among liquid names that session (0-100)
    trend          share of six trend-template tests passed x 100: close > 50-day SMA, close > 200-day SMA, 50 > 200,
                   200-day SMA higher than `rising_sessions` ago, close within `near_high_pct`% of the 52-week high,
                   close at least `above_low_ratio` x the 52-week low (Minervini's trend template, without the 150-day)
    volatility     100 x weighted mean of three scores in [0, 1]: ADR% (adr_zero -> 0, adr_full -> 1), tightness = average
                   range of the last 5 sessions / ADR (tight_zero -> 0, tight_full -> 1) and planned risk / ADR
                   (risk_zero -> 0, risk_full -> 1)
    multibagger    percentile (0-100) of the name's "lift" among past watchlist names: for six features the historical
                   rate of going on to double (see the lift table) is read off the feature's quintile; the name's lift
                   is the mean log(rate / base rate), ranked against the same figure for the events the table was fitted
                   on. Fitted on our own 2022-2026 history by `python -m scanner.rating_study`.
    fundamentals   Yahoo's current growth, margin, return on equity and debt (scanner/fundamentals.py)
    setup          100 x weighted mean of seven parts in [0, 1] that grade the kind of setup we are after, "a clean advance of
                   30% or more, then a clean consolidation" (see `setup_features` and `setup_score`)
    rating         weighted mean of the factors a name has (weights in config; fundamentals missing -> left out)

It is a ranking aid. Nothing here has been shown to beat taking the watchlist as it comes except what the study report says
about the history it was fitted on, and fundamentals could not be tested at all.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from scanner import fundamentals as fund
from scanner import indicators as ind
from scanner.config import PROJECT_ROOT, MarketConfig, RatingConfig, RatingWeights
from scanner.data.base import Panels

REFERENCE_DIR = PROJECT_ROOT / "reference" / "rating"
LIFT_FEATURES = ["rs6", "rs3", "trend_pct", "adr", "below_high", "tightness"]
FACTORS = ["momentum", "trend", "volatility", "multibagger", "fundamentals", "setup"]
SQ_KEYS = ["sq_advance", "sq_er", "sq_retrace", "sq_lows", "sq_volume", "sq_contract", "sq_days"]
SQ_RULES = ("higher_lows", "tight", "dryup")  # the day-to-day setup rules of scans.setup_frames
TREND_TESTS = 6


# --- features -------------------------------------------------------------------------------------------


def feature_frames(p: Panels, cfg: MarketConfig, liquid: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Date x symbol frames of every input the factors use (see the module docstring for the formulas).

    rs3 / rs6 = ind.rs_rank_pct of the 3 / 6-month return, ranked each session among the symbols liquid that session.
    trend_pct = 100 x (number of the six trend tests that hold) / 6; a test that cannot be computed (too little history)
    counts as failed. below_high = 100 x (1 - close / 52-week high). tightness = mean(100 x (high / low - 1) over the
    last 5 sessions) / ADR%. vol_ratio = volume / mean volume of the 20 sessions before."""
    rc = cfg.rating
    c, h, lo, v = p.close, p.high, p.low, p.volume
    w3, w6 = cfg.leaders.windows["3m"].lookback, cfg.leaders.windows["6m"].lookback
    ret3, ret6 = c / c.shift(w3) - 1, c / c.shift(w6) - 1
    sma50, sma200 = ind.sma(c, cfg.setup.sma_trend), ind.sma(c, rc.sma_long)
    hi = h.rolling(rc.high_window, min_periods=rc.high_window // 2).max()
    lw = lo.rolling(rc.high_window, min_periods=rc.high_window // 2).min()
    tests = [c > sma50, c > sma200, sma50 > sma200, sma200 > sma200.shift(rc.rising_sessions),
             c >= (1 - rc.near_high_pct / 100) * hi, c >= rc.above_low_ratio * lw]
    adr = ind.adr_pct(h, lo, cfg.liquidity.window)
    rng5 = (100 * (h / lo - 1)).rolling(5, min_periods=5).mean()
    return {
        "ret_3m": ret3, "ret_6m": ret6,
        "rs3": ind.rs_rank_pct(ret3.where(liquid)), "rs6": ind.rs_rank_pct(ret6.where(liquid)),
        "trend_pct": 100 * sum(t.astype(float) for t in tests) / TREND_TESTS,
        "adr": adr, "below_high": 100 * (1 - c / hi), "tightness": rng5 / adr,
        "vol_ratio": v / ind.prior_mean(v, 20),
    }


# --- setup quality ------------------------------------------------------------------------------------------


def sq_one(c: np.ndarray, h: np.ndarray, lo: np.ndarray, v: np.ndarray, t: int, rc: RatingConfig) -> dict:
    """Raw measures of the advance and the consolidation for one symbol on session `t` (arrays of close, high, low, volume
    over the whole history; only bars up to t are read). NaN where a measure cannot be made.

    Find the consolidation high p = the latest session of the highest high in the last `sq_peak_window` sessions up to t,
    and the base s = the session of the lowest low in the `sq_run_window` sessions up to p (at least 5 of them, s < p). Then
        sq_advance  = high_p / low_s - 1                                        the advance, base to high
        sq_er       = |ln(close_p / close_s)| / sum |ln(close_i / close_(i-1))|  efficiency ratio of the advance's daily
                      path over s..p: 1 = straight up, near 0 = a lot of up and down for little progress
        sq_retrace  = (high_p - lowest low after p) / (high_p - low_s)          the pullback since the high, as a share of
                      the advance (needs one session after p)
        sq_days     = sessions since the high (t - p): how long the consolidation has lasted, 0 when the high is today
    and, once the consolidation has `sq_min_base` sessions (those after p):
        sq_lows     = share of consecutive `sq_block`-session blocks (counted back from t, at most 6 of them) whose lowest
                      low is at or above the block before (needs two blocks)
        sq_volume   = mean volume after p / mean volume over s..p               volume drying up
        sq_contract = mean range% of the last 5 sessions / mean range% after p   the range tightening (needs 8 sessions)
    where range% = 100 x (high / low - 1)."""
    out = dict.fromkeys(SQ_KEYS, np.nan)
    w0 = max(0, t - rc.sq_peak_window + 1)
    seg = h[w0:t + 1]
    if not np.isfinite(seg).any():
        return out
    p = w0 + (len(seg) - 1 - int(np.nanargmax(seg[::-1])))
    s0 = max(0, p - rc.sq_run_window)
    if p - s0 < 5 or not np.isfinite(lo[s0:p + 1]).any():
        return out
    s = s0 + int(np.nanargmin(lo[s0:p + 1]))
    if s >= p or not (lo[s] > 0):
        return out
    out["sq_advance"] = h[p] / lo[s] - 1
    out["sq_days"] = float(t - p)
    path = c[s:p + 1]
    with np.errstate(all="ignore"):
        steps = np.abs(np.diff(np.log(path)))
        total = np.nansum(steps)
        if total > 0 and np.isfinite(path[0]) and np.isfinite(path[-1]):
            out["sq_er"] = abs(np.log(path[-1] / path[0])) / total
    run_vol = np.nanmean(v[s:p + 1]) if np.isfinite(v[s:p + 1]).any() else np.nan
    m = t - p
    gain = h[p] - lo[s]
    if m >= 1 and np.isfinite(lo[p + 1:t + 1]).any() and gain > 0:
        out["sq_retrace"] = max(0.0, (h[p] - np.nanmin(lo[p + 1:t + 1])) / gain)
    if m >= rc.sq_min_base:
        cons_lo = lo[p + 1:t + 1][-6 * rc.sq_block:]
        nb = len(cons_lo) // rc.sq_block
        if nb >= 2:
            block_low = np.nanmin(cons_lo[len(cons_lo) - nb * rc.sq_block:].reshape(nb, rc.sq_block), axis=1)
            out["sq_lows"] = float(np.mean(block_low[1:] >= block_low[:-1]))
        if run_vol and np.isfinite(run_vol) and run_vol > 0 and np.isfinite(v[p + 1:t + 1]).any():
            out["sq_volume"] = float(np.nanmean(v[p + 1:t + 1]) / run_vol)
        if m >= 8:
            with np.errstate(all="ignore"):
                rng = 100 * (h[p + 1:t + 1] / lo[p + 1:t + 1] - 1)
                if np.nanmean(rng) > 0:
                    out["sq_contract"] = float(np.nanmean(rng[-5:]) / np.nanmean(rng))
    return out


def setup_features(p: Panels, symbols, rc: RatingConfig, t: int | None = None) -> pd.DataFrame:
    """`sq_one` for each symbol on session row `t` of `p` (default: the last session); one row per symbol."""
    t = len(p.dates) - 1 if t is None else t
    arrs = [getattr(p, f)[list(symbols)].to_numpy(float) for f in ("close", "high", "low", "volume")]
    rows = [sq_one(*(a[:, j] for a in arrs), t, rc) for j in range(len(symbols))]
    return pd.DataFrame(rows, index=pd.Index(symbols), columns=SQ_KEYS)


def setup_score(feat: pd.DataFrame, rc: RatingConfig) -> pd.Series:
    """0-100 setup quality from the `sq_*` columns of `feat` plus `sq_rules` (the share of our three day-to-day setup rules, higher
    lows, tight range and volume dry-up, that hold today; see `SQ_RULES`).

        advance   0 under sq_min_advance; from there 0.5 rising linearly to 1 at sq_adv_full
        clean     efficiency ratio from sq_er_zero (0) to sq_er_full (1)
        retrace   pullback / advance from sq_retrace_zero (0) down to sq_retrace_full (1)
        lows      the share of blocks with a higher low
        volume    consolidation volume / advance volume from sq_vol_zero (0) down to sq_vol_full (1)
        contract  recent range / average range from sq_contract_zero (0) down to sq_contract_full (1)
        rules     the share of the three rules holding today
    A name whose high is under `sq_min_base` sessions old has no consolidation yet, so the four consolidation parts (retrace, lows,
    volume, contract) score 0 for it: a stock that has just made its high is not "advance, then a clean consolidation". Where a
    part is missing for lack of sessions (the higher-lows test needs two blocks, the range test eight sessions) or data, it is
    left out instead. The score is the weighted mean of the parts a name has (weights `sq_weights`), x 100, and x
    sq_no_run_penalty when the advance is under the minimum. No advance found (sq_advance missing): no score."""
    adv = feat["sq_advance"]
    a = (0.5 + 0.5 * _clip01((adv - rc.sq_min_advance) / (rc.sq_adv_full - rc.sq_min_advance))).where(adv >= rc.sq_min_advance, 0.0)
    parts = pd.DataFrame({
        "advance": a.where(adv.notna()),
        "clean": _clip01((feat["sq_er"] - rc.sq_er_zero) / (rc.sq_er_full - rc.sq_er_zero)),
        "retrace": _clip01((rc.sq_retrace_zero - feat["sq_retrace"]) / (rc.sq_retrace_zero - rc.sq_retrace_full)),
        "lows": feat["sq_lows"],
        "volume": _clip01((rc.sq_vol_zero - feat["sq_volume"]) / (rc.sq_vol_zero - rc.sq_vol_full)),
        "contract": _clip01((rc.sq_contract_zero - feat["sq_contract"]) / (rc.sq_contract_zero - rc.sq_contract_full)),
        "rules": feat["sq_rules"] if "sq_rules" in feat.columns else np.nan,
    })
    young = (feat["sq_days"] < rc.sq_min_base) if "sq_days" in feat.columns else pd.Series(False, index=feat.index)
    for k in ("retrace", "lows", "volume", "contract"):
        parts[k] = parts[k].mask(young & adv.notna(), 0.0)
    w = np.array([getattr(rc.sq_weights, k) for k in parts.columns])
    vals = parts.to_numpy(float)
    num, den = (np.nan_to_num(vals) * w).sum(axis=1), (~np.isnan(vals) * w).sum(axis=1)
    score = pd.Series(np.where(den > 0, 100 * num / np.where(den > 0, den, 1), np.nan), index=feat.index)
    score = score.where(~(adv < rc.sq_min_advance), score * rc.sq_no_run_penalty)
    return score.where(adv.notna())


# --- factor scores (all take and return Series aligned on the same index) -----------------------------------


def _clip01(x: pd.Series) -> pd.Series:
    return x.clip(lower=0, upper=1)


def momentum_score(rs3: pd.Series, rs6: pd.Series) -> pd.Series:
    """Mean of the two percentiles; if only one exists, that one."""
    return pd.concat([rs3, rs6], axis=1).mean(axis=1, skipna=True)


def volatility_score(adr: pd.Series, tightness: pd.Series, risk_vs_adr: pd.Series, rc: RatingConfig) -> pd.Series:
    """100 x weighted mean of the available sub-scores; a missing one (e.g. no planned risk yet) is left out."""
    a = _clip01((adr - rc.adr_zero) / (rc.adr_full - rc.adr_zero))
    t = _clip01((rc.tight_zero - tightness) / (rc.tight_zero - rc.tight_full))
    r = _clip01((rc.risk_zero - risk_vs_adr) / (rc.risk_zero - rc.risk_full))
    parts = pd.concat([a, t, r], axis=1).to_numpy(float)
    w = np.array([rc.adr_weight, rc.tight_weight, rc.risk_weight])
    num, den = (np.nan_to_num(parts) * w).sum(axis=1), (~np.isnan(parts) * w).sum(axis=1)
    return pd.Series(np.where(den > 0, 100 * num / np.where(den > 0, den, 1), np.nan), index=adr.index)


def combine(factors: pd.DataFrame, weights: RatingWeights) -> tuple[pd.Series, pd.Series]:
    """Weighted mean of the factors each row has (weights renormalised over those), and how many factors that was."""
    vals = factors[FACTORS].to_numpy(float)
    w = np.array([getattr(weights, f) for f in FACTORS])
    num, den = (np.nan_to_num(vals) * w).sum(axis=1), (~np.isnan(vals) * w).sum(axis=1)
    rating = pd.Series(np.where(den > 0, num / np.where(den > 0, den, 1), np.nan), index=factors.index)
    return rating, pd.Series((~np.isnan(vals)).sum(axis=1), index=factors.index)


# --- the multibagger lift table ---------------------------------------------------------------------------


def _bin(x: np.ndarray, edges: list[float]) -> np.ndarray:
    """Bin index 0..len(edges) of each value (a value equal to an edge goes up); -1 for NaN."""
    b = np.searchsorted(np.asarray(edges), x, side="right")
    return np.where(np.isnan(x), -1, b)


def fit_lift(events: pd.DataFrame, hit: pd.Series, rc: RatingConfig) -> dict:
    """Quintile edges and shrunk multibagger rates per feature, from `events` (one row per watchlist event, LIFT_FEATURES
    columns) and `hit` (True where the event went on to double).

        rate_bin = (k_bin + m x base) / (n_bin + m)      m = pseudo_count, base = overall hit rate
    so a bin with few events stays near the base rate instead of swinging on two or three names. The distribution of the
    raw lift over these events is stored so a name's lift can be turned into a percentile."""
    y = hit.to_numpy(float)
    base = float(y.mean())
    feats = {}
    for f in LIFT_FEATURES:
        x = events[f].to_numpy(float)
        edges = np.unique(np.nanquantile(x, np.linspace(0, 1, rc.bins + 1)[1:-1])).tolist()
        b = _bin(x, edges)
        rates = []
        for k in range(len(edges) + 1):
            m = b == k
            rates.append(float((y[m].sum() + rc.pseudo_count * base) / (m.sum() + rc.pseudo_count)))
        feats[f] = {"edges": edges, "rates": rates}
    lift = {"base_rate": base, "events": int(len(y)), "multibaggers": int(y.sum()), "features": feats}
    raw = lift_raw(events, lift)
    lift["raw_quantiles"] = np.nanquantile(raw, np.linspace(0, 1, 101)).tolist()
    return lift


def lift_raw(df: pd.DataFrame, lift: dict) -> np.ndarray:
    """Mean over the features a row has of log(bin rate / base rate); NaN when it has none."""
    base = lift["base_rate"]
    cols = []
    for f in LIFT_FEATURES:
        spec = lift["features"][f]
        x = df[f].to_numpy(float)
        b = _bin(x, spec["edges"])
        rate = np.asarray(spec["rates"])[np.clip(b, 0, None)]
        cols.append(np.where(b >= 0, np.log(rate / base), np.nan))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # "mean of empty slice" for a row with no feature at all: NaN is the answer
        return np.nanmean(np.vstack(cols), axis=0)


def lift_score(df: pd.DataFrame, lift: dict) -> pd.Series:
    """0-100 percentile of each row's raw lift among the events the table was fitted on."""
    raw = lift_raw(df, lift)
    q = np.asarray(lift["raw_quantiles"])
    return pd.Series(np.where(np.isnan(raw), np.nan, np.interp(raw, q, np.linspace(0, 100, len(q)))), index=df.index)


def lift_path(market: str, directory: Path = REFERENCE_DIR) -> Path:
    return Path(directory) / f"{market}.json"


def load_lift(market: str, directory: Path = REFERENCE_DIR) -> dict | None:
    path = lift_path(market, directory)
    return json.loads(path.read_text()) if path.exists() else None


def save_lift(lift: dict, market: str, directory: Path = REFERENCE_DIR) -> Path:
    path = lift_path(market, directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(lift, indent=1, sort_keys=True) + "\n")
    return path


# --- rating ------------------------------------------------------------------------------------------------


def factor_table(feat: pd.DataFrame, risk_pct: pd.Series | None, cfg: MarketConfig, lift: dict | None,
                 fundamentals: pd.DataFrame | None) -> pd.DataFrame:
    """The five factor scores (NaN where a factor cannot be given) for rows of `feat` (columns rs3, rs6, trend_pct, adr,
    tightness, below_high); `risk_pct` = planned risk in % (trigger to stop), aligned on feat's index, or None."""
    rc = cfg.rating
    risk_vs_adr = (risk_pct / feat["adr"]) if risk_pct is not None else pd.Series(np.nan, index=feat.index)
    out = pd.DataFrame(index=feat.index)
    out["momentum"] = momentum_score(feat["rs3"], feat["rs6"])
    out["setup"] = setup_score(feat, rc) if "sq_advance" in feat.columns else np.nan
    out["trend"] = feat["trend_pct"]
    out["volatility"] = volatility_score(feat["adr"], feat["tightness"], risk_vs_adr, rc)
    out["multibagger"] = lift_score(feat, lift) if lift else np.nan
    if fundamentals is not None and len(fundamentals):
        out["fundamentals"] = fund.score(fundamentals.reindex(feat.index), rc)
    else:
        out["fundamentals"] = np.nan
    return out


def rate(frames: dict[str, pd.DataFrame], watchlist: pd.DataFrame, cfg: MarketConfig, lift: dict | None,
         fundamentals: pd.DataFrame | None, setup_feat: pd.DataFrame | None = None) -> pd.DataFrame:
    """Ratings for the names on `watchlist` (its index; column risk_pct) on the last session of `frames`.
    `setup_feat` = `setup_features` plus an `sq_rules` column for the same names (none: no setup factor).
    Columns: momentum, trend, volatility, multibagger, fundamentals, setup, rating, n_factors; best rating first."""
    syms = watchlist.index
    feat = pd.DataFrame({k: frames[k].iloc[-1].reindex(syms) for k in
                         ("rs3", "rs6", "trend_pct", "adr", "tightness", "below_high")})
    if setup_feat is not None:
        feat = feat.join(setup_feat.reindex(syms))
    parts = factor_table(feat, watchlist["risk_pct"], cfg, lift, fundamentals)
    parts["rating"], parts["n_factors"] = combine(parts, cfg.rating.weights)
    return parts.sort_values("rating", ascending=False, kind="stable", na_position="last")
