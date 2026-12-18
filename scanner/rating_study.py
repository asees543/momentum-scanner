"""Does the rating mean anything? Fit the multibagger lift on our history and test the rating on the part it has not seen.

    uv run python -m scanner.rating_study --market us      # -> reference/rating/us.json and reports/rating-us.md

Events. One event = a name that JOINS the watchlist on a session (on it today, not yesterday), over all the cached history
from the first session with a full year of data. That is what an alert calls "new on watchlist", and it avoids counting the
same stock nine days running. For each event the features of `rating.feature_frames` are read on that session, together with
what happened next (from the watchlist day's close):
    fwd       return `forward_days` (60) sessions later
    hit       the close reached `multibagger_multiple` (2x) of the watchlist-day close within `multibagger_horizon` (252) sessions
Only events with that many sessions of future data get the outcome, so the newest events are unlabelled.

Fit and test. The labelled events are split by date: the earliest `train_fraction` (60%) fit the lift table, the rest test it.
The rating on the test events is the real check: Spearman correlation of the rating with fwd and with hit, and the same
outcomes by rating quintile. The table written for live use is refitted on all labelled events (more data, no test left).

Limits, repeated in the report: only stocks listed TODAY are in the data (survivorship: the delisted losers are missing, which
flatters every outcome and every rating); one short market regime; few multibaggers; fundamentals cannot be included because
Yahoo gives no history of them. The study can show the rating is no better than chance; it cannot show it works in future.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from scanner import backtest as bt
from scanner import rating
from scanner.config import PROJECT_ROOT, MarketConfig, load_config
from scanner.data.base import Panels
from scanner.scans import _watch_state

START_ROWS = 252  # a full year of history before the first event (52-week high and low, 200-day average and its slope)


def build_events(panels: Panels, cfg: MarketConfig, start_rows: int = START_ROWS, warmup: int | None = None) -> pd.DataFrame:
    """One row per watchlist-joining event with features, planned risk and outcomes (see the module docstring).
    `start_rows` / `warmup` shorten the history a session needs before it can hold an event (tests use short series)."""
    rc = cfg.rating
    hf = bt.history_frames(panels, cfg, warmup=warmup)
    ever = hf.liq.liquid.any(axis=0)
    cols = ever.index[ever]
    sub = Panels(*(getattr(panels, f)[cols] for f in ("open", "high", "low", "close", "volume")))
    frames = rating.feature_frames(sub, cfg, hf.liq.liquid[cols])
    close = hf.panels.close
    c = close[cols].to_numpy()
    low = hf.panels.low[cols].to_numpy()
    high_a, vol_a = hf.panels.high[cols].to_numpy(), hf.panels.volume[cols].to_numpy()
    col_pos = {s: i for i, s in enumerate(cols)}
    n = len(close.index)
    mem = cfg.breakout.watchlist_memory_sessions
    prev = pd.Series(False, index=close.columns)
    rows = []
    for t in range(max(hf.first_row, start_rows), n):
        st = _watch_state(hf.sf, close, t, mem)
        on = st["on_watchlist"].fillna(False).astype(bool)
        new = on & ~prev
        prev = on
        syms = [s for s in new.index[new] if s in col_pos]
        if not syms:
            continue
        j = np.array([col_pos[s] for s in syms])
        base_px = c[t, j]
        fwd = c[t + rc.forward_days, j] / base_px - 1 if t + rc.forward_days < n else np.full(len(j), np.nan)
        if t + rc.multibagger_horizon < n:
            peak = np.nanmax(c[t + 1: t + 1 + rc.multibagger_horizon, j], axis=0) / base_px
            labelled = np.ones(len(j), dtype=bool)
        else:
            peak, labelled = np.full(len(j), np.nan), np.zeros(len(j), dtype=bool)
        trig = st.loc[syms, "trigger"].to_numpy(float)
        ev = pd.DataFrame({k: frames[k].iloc[t][syms].to_numpy() for k in
                           ("rs3", "rs6", "trend_pct", "adr", "tightness", "below_high", "vol_ratio", "ret_3m", "ret_6m")},
                          index=pd.RangeIndex(len(syms)))
        sq = pd.DataFrame([rating.sq_one(c[:, k], high_a[:, k], low[:, k], vol_a[:, k], t, rc) for k in j], columns=rating.SQ_KEYS)
        for k in rating.SQ_KEYS:
            ev[k] = sq[k].to_numpy()
        # share of our three day-to-day setup rules that hold on the watchlist day
        rules = np.vstack([hf.sf.conditions[r].iloc[t][syms].astype(float).to_numpy() for r in rating.SQ_RULES])
        ev["sq_rules"] = rules.mean(axis=0)
        ev["symbol"], ev["row"], ev["date"] = syms, t, close.index[t]
        ev["risk_pct"] = 100 * (trig - low[t, j]) / trig
        ev["fwd"], ev["peak"], ev["labelled"] = fwd, peak, labelled
        rows.append(ev)
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["symbol", "row", "date", "risk_pct", "fwd", "peak", "labelled"])
    out["hit"] = out["peak"] >= rc.multibagger_multiple
    return out


def split_events(events: pd.DataFrame, rc) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Labelled events by date: the earliest train_fraction fit the table, the rest test it."""
    lab = events[events["labelled"]].sort_values(["row", "symbol"], kind="stable")
    cut = int(len(lab) * rc.train_fraction)
    return lab.iloc[:cut], lab.iloc[cut:]


def rating_of(events: pd.DataFrame, cfg: MarketConfig, lift: dict | None) -> pd.Series:
    """The rating the live code would give these events (no fundamentals), from rating.factor_table and rating.combine."""
    parts = rating.factor_table(events, events["risk_pct"], cfg, lift, None)
    return rating.combine(parts, cfg.rating.weights)[0]


def quintiles(df: pd.DataFrame, score: pd.Series, q: int = 5) -> pd.DataFrame:
    """Outcomes by score quintile (1 = lowest scores): events, mean and median fwd, share positive, multibagger rate."""
    d = df.assign(score=score).dropna(subset=["score"])
    d["q"] = pd.qcut(d["score"].rank(method="first"), q, labels=range(1, q + 1))
    g = d.groupby("q", observed=True)
    return pd.DataFrame({"events": g.size(), "mean_fwd": g["fwd"].mean(), "median_fwd": g["fwd"].median(),
                         "share_up": g["fwd"].apply(lambda s: (s.dropna() > 0).mean()), "hit_rate": g["hit"].mean()})


def spearman(a: pd.Series, b: pd.Series) -> float:
    """Spearman rank correlation = Pearson correlation of the ranks (ties share their average rank); NaN below 11 pairs."""
    d = pd.concat([a, b.astype(float)], axis=1).dropna()
    if len(d) < 11:
        return float("nan")
    r = d.rank()
    return float(r.iloc[:, 0].corr(r.iloc[:, 1]))


def evaluate(train: pd.DataFrame, test: pd.DataFrame, cfg: MarketConfig) -> dict:
    """Fit on `train`, rate `test`, and measure (see the module docstring). Returns plain numbers for the report."""
    lift = rating.fit_lift(train, train["hit"], cfg.rating)
    score = rating_of(test, cfg, lift)
    parts = rating.factor_table(test, test["risk_pct"], cfg, lift, None)
    ic = {name: {"fwd": spearman(parts[name], test["fwd"]), "hit": spearman(parts[name], test["hit"])} for name in
          ("momentum", "trend", "volatility", "multibagger", "setup")}
    ic["rating"] = {"fwd": spearman(score, test["fwd"]), "hit": spearman(score, test["hit"])}
    return {"lift": lift, "ic": ic, "quintiles": quintiles(test, score), "train": len(train), "test": len(test),
            "test_base_hit": float(test["hit"].mean()), "test_mean_fwd": float(test["fwd"].mean()),
            "test_hits": int(test["hit"].sum())}


def report(market: str, cfg: MarketConfig, events: pd.DataFrame, ev: dict, first: str, last: str) -> str:
    rc = cfg.rating
    q = ev["quintiles"]
    ic = ev["ic"]
    f = lambda x, d=3: "n/a" if pd.isna(x) else f"{x:+.{d}f}"
    lab = int(events["labelled"].sum())
    lines = [
        f"# Setup rating study · {market.upper()}",
        "",
        f"Generated {date.today():%Y-%m-%d} by `python -m scanner.rating_study --market {market}`. **Information only, not investment advice.**",
        "",
        "## What was tested",
        "",
        f"- **Events:** {len(events):,} names that joined the watchlist between {first} and {last} ({lab:,} with a full "
        f"{rc.multibagger_horizon}-session future). Outcome: **fwd** = return {rc.forward_days} sessions later; **hit** = the close "
        f"reached {rc.multibagger_multiple:g}x of the watchlist-day close within {rc.multibagger_horizon} sessions.",
        f"- **Split by date:** the earliest {int(rc.train_fraction * 100)}% of the labelled events ({ev['train']:,}) fitted the multibagger "
        f"lift table; the remaining **{ev['test']:,}** were rated with it and are what is shown below. Overall in the test part: "
        f"{ev['test_hits']} hits ({100 * ev['test_base_hit']:.1f}%), mean fwd {100 * ev['test_mean_fwd']:+.1f}%.",
        "- **Not tested:** fundamentals (Yahoo has no history, so they cannot be rated for the past).",
        "",
        "## Read this first",
        "",
        "- **Survivorship.** Only stocks listed today are in the data. Names that were delisted or collapsed are missing, so hit rates and "
        "returns are higher than a real-time list would have seen.",
        "- **One short regime** and **few hits**: a difference of a few events between quintiles is noise.",
        "- The lift table and every score were built on and tested with the same market data; passing here says the rating ranked the "
        "past, not that it will rank the future.",
        "",
        "## Rank correlation with outcomes (test events, Spearman)",
        "",
        "| Score | with fwd | with hit |",
        "|---|---|---|",
    ]
    for name in ("momentum", "trend", "volatility", "multibagger", "setup", "rating"):
        lines.append(f"| {name}{' (without fundamentals)' if name == 'rating' else ''} | {f(ic[name]['fwd'])} | {f(ic[name]['hit'])} |")
    lines += ["", "Zero means no relationship; +0.05 to +0.10 is a weak one in this kind of data.", "",
              "## Outcomes by rating quintile (test events; 1 = lowest rated)", "",
              "| Quintile | Events | Mean fwd | Median fwd | Share up | Multibagger rate |", "|---|---|---|---|---|---|"]
    for k, r in q.iterrows():
        lines.append(f"| {k} | {int(r['events'])} | {100 * r['mean_fwd']:+.1f}% | {100 * r['median_fwd']:+.1f}% | "
                     f"{100 * r['share_up']:.0f}% | {100 * r['hit_rate']:.1f}% |")
    top, bot = q.iloc[-1], q.iloc[0]
    lines += ["", f"Top minus bottom quintile: mean fwd {100 * (top['mean_fwd'] - bot['mean_fwd']):+.1f} points, "
              f"multibagger rate {100 * (top['hit_rate'] - bot['hit_rate']):+.1f} points.", "",
              "## The multibagger lift table (fitted on all labelled events, used by the live rating)", ""]
    live = ev["live_lift"]
    lines += [f"{live['events']:,} events, {live['multibaggers']} hits, base rate {100 * live['base_rate']:.1f}%. Hit rate by quintile of each feature "
              "(lowest to highest values):", "", "| Feature | Edges | Hit rate by bin |", "|---|---|---|"]
    for name, spec in live["features"].items():
        lines.append(f"| {name} | {', '.join(f'{e:.3g}' for e in spec['edges'])} | {', '.join(f'{100 * r:.1f}%' for r in spec['rates'])} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    from scanner.data.cache import PriceCache

    ap = argparse.ArgumentParser(prog="python -m scanner.rating_study", description="Fit and test the setup rating on cached history")
    ap.add_argument("--market", default="us", choices=["us", "india"])
    ap.add_argument("--out", default=str(PROJECT_ROOT / "reports"))
    args = ap.parse_args(argv)
    cfg = load_config(args.market)
    cache = PriceCache(cfg.data.cache_path())
    if not cache.prices_path.exists():
        print("No cached prices. Run `python -m scanner.run --market", args.market, "` first.", file=sys.stderr)
        return 1
    universe = pd.read_csv(cache.universe_path, dtype=str, keep_default_na=False)
    prices = cache.load()
    panels = Panels.from_long(prices[prices["symbol"].isin(universe["symbol"])])
    events = build_events(panels, cfg)
    train, test = split_events(events, cfg.rating)
    ev = evaluate(train, test, cfg)
    lab = events[events["labelled"]]
    ev["live_lift"] = rating.fit_lift(lab, lab["hit"], cfg.rating)          # refitted on everything for live use
    summary = {k: {"fwd": v["fwd"], "hit": v["hit"]} for k, v in ev["ic"].items()}
    q = ev["quintiles"]
    ev["live_lift"]["validation"] = {
        "market": args.market, "generated": f"{date.today():%Y-%m-%d}", "test_events": ev["test"], "test_hits": ev["test_hits"],
        "ic": summary, "top_minus_bottom_fwd": float(q.iloc[-1]["mean_fwd"] - q.iloc[0]["mean_fwd"]),
        "top_minus_bottom_hit": float(q.iloc[-1]["hit_rate"] - q.iloc[0]["hit_rate"]),
        "first": f"{events['date'].min():%Y-%m-%d}", "last": f"{events['date'].max():%Y-%m-%d}",
    }
    rating.save_lift(ev["live_lift"], args.market)
    text = report(args.market, cfg, events, ev, ev["live_lift"]["validation"]["first"], ev["live_lift"]["validation"]["last"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"rating-{args.market}.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
