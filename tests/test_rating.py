"""Setup rating: features, factor scores, the multibagger lift table, fundamentals, the study and the dashboard column."""

import dataclasses
import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from scanner import fundamentals as fu
from scanner import rating as rt
from scanner import rating_study as rs
from scanner import run as run_mod
from scanner import scans
from scanner.config import RatingConfig, load_config
from scanner.dashboard import build_site, snapshot, write_snapshot
from scanner.data.us_loader import chart_url
from tests.synth import Bars, panels_from, textbook, us_cfg

RC = load_config("us").rating
TODAY = date(2026, 12, 17)


# --- factor scores ------------------------------------------------------------------------------------------


def test_momentum_is_the_mean_of_the_two_percentiles_or_the_one_there_is():
    s = rt.momentum_score(pd.Series([80.0, 50.0, np.nan]), pd.Series([60.0, np.nan, np.nan]))
    assert s.iloc[0] == pytest.approx(70) and s.iloc[1] == pytest.approx(50) and np.isnan(s.iloc[2])


def test_volatility_score_hand_checked_with_a_missing_part_left_out():
    # ADR 8 -> 1, tightness 1.0 -> 0, risk/ADR 0.7 -> 1: 100 x (0.4 x 1 + 0.3 x 0 + 0.3 x 1) = 70
    full = rt.volatility_score(pd.Series([8.0]), pd.Series([1.0]), pd.Series([0.7]), RC)
    assert full.iloc[0] == pytest.approx(70)
    # no planned risk yet: the other two are re-weighted, 100 x 0.4 / 0.7
    assert rt.volatility_score(pd.Series([8.0]), pd.Series([1.0]), pd.Series([np.nan]), RC).iloc[0] == pytest.approx(100 * 0.4 / 0.7)
    # the scales are clipped at 0 and 1: ADR 1 scores 0, tightness 0.3 and risk 0.2 score 1
    assert rt.volatility_score(pd.Series([1.0]), pd.Series([0.3]), pd.Series([0.2]), RC).iloc[0] == pytest.approx(60)
    assert np.isnan(rt.volatility_score(pd.Series([np.nan]), pd.Series([np.nan]), pd.Series([np.nan]), RC).iloc[0])


def test_combine_renormalises_over_the_factors_a_name_has():
    f = pd.DataFrame({"momentum": [80, 80], "trend": [60, 60], "volatility": [40, 40], "multibagger": [20, 20],
                      "fundamentals": [100, np.nan], "setup": [50, 50]}, dtype=float)
    rating, n = rt.combine(f, RC.weights)
    w = RC.weights
    core = 80 * w.momentum + 60 * w.trend + 40 * w.volatility + 20 * w.multibagger + 50 * w.setup
    assert rating.iloc[0] == pytest.approx(core + 100 * w.fundamentals)
    assert rating.iloc[1] == pytest.approx(core / (1 - w.fundamentals))
    assert n.tolist() == [6, 5]
    assert np.isnan(rt.combine(pd.DataFrame({k: [np.nan] for k in rt.FACTORS}), RC.weights)[0].iloc[0])


# --- features -----------------------------------------------------------------------------------------------

N = 300


def features() -> dict:
    up = Bars.from_close(50 + 0.5 * np.arange(N), 3.0, 1_000_000.0)                  # steady uptrend, 3% ranges
    down = Bars.from_close(300 - 0.6 * np.arange(N), 3.0, 1_000_000.0)               # steady downtrend
    flat = Bars.from_close(np.full(N, 100.0), 3.0, 1_000_000.0)
    surge = Bars.from_close(np.r_[np.full(N - 130, 100.0), np.linspace(100, 300, 130)], 3.0, 1_000_000.0)
    p = panels_from({"UP": up, "DOWN": down, "FLAT": flat, "SURGE": surge})
    cfg = us_cfg()
    liquid = pd.DataFrame(True, index=p.close.index, columns=p.close.columns)
    return rt.feature_frames(p, cfg, liquid), p


def test_trend_template_counts_the_six_tests():
    f, p = features()
    last = {k: v.iloc[-1] for k, v in f.items()}
    assert last["trend_pct"]["UP"] == pytest.approx(100)          # above both averages, 50 > 200, 200 rising, at its high, far above its low
    assert last["trend_pct"]["DOWN"] == pytest.approx(0)          # fails all six
    # FLAT: not above the averages (equal, not greater), 50 not above 200, 200 not rising, but at its high and not 30% above its low: 1 of 6
    assert last["trend_pct"]["FLAT"] == pytest.approx(100 / 6)
    assert last["below_high"]["UP"] == pytest.approx(100 * (1 - p.close["UP"].iloc[-1] / p.high["UP"].iloc[-252:].max()))


def test_ranks_adr_tightness_and_short_history():
    f, p = features()
    last = {k: v.iloc[-1] for k, v in f.items()}
    assert last["adr"]["UP"] == pytest.approx(3.0) and last["tightness"]["UP"] == pytest.approx(1.0)   # 3% ranges every day
    # 6-month returns: UP +~56%, DOWN negative, FLAT 0, SURGE largest -> percentiles 75, 25, 50, 100 (ties share the top rank)
    ret = {s: p.close[s].iloc[-1] / p.close[s].iloc[-1 - 126] - 1 for s in p.close.columns}
    order = sorted(ret, key=ret.get)
    assert [last["rs6"][s] for s in order] == pytest.approx([25, 50, 75, 100])
    assert order[0] == "DOWN" and order[-1] == "SURGE"
    short = rt.feature_frames(panels_from({"S": Bars.from_close(np.linspace(50, 60, 100), 3.0, 1e6)}), us_cfg(),
                              pd.DataFrame(True, index=pd.bdate_range("2026-03-02", periods=100), columns=["S"]))
    assert short["trend_pct"].iloc[-1]["S"] < 100 and np.isnan(short["ret_6m"].iloc[-1]["S"])   # 100 bars: no 200-day average, no 6M return


# --- the multibagger lift table -----------------------------------------------------------------------------


def events(n=2000, seed=3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({f: rng.normal(size=n) for f in rt.LIFT_FEATURES})
    return df


def test_lift_follows_the_data_and_is_shrunk_when_a_bin_is_small():
    ev = events()
    p_hit = 1 / (1 + np.exp(-(1.5 * ev["adr"] - 1.5)))                              # the higher the ADR, the likelier a hit
    hit = pd.Series(np.random.default_rng(4).random(len(ev)) < p_hit)
    cfg = dataclasses.replace  # (config models are frozen: build the no-shrinkage variant through model_copy)
    lift = rt.fit_lift(ev, hit, RC.model_copy(update={"pseudo_count": 0}))
    rates = lift["features"]["adr"]["rates"]
    assert rates == sorted(rates) and rates[-1] > 2 * rates[0]                       # monotone, strong
    assert lift["base_rate"] == pytest.approx(hit.mean()) and lift["multibaggers"] == int(hit.sum())
    # the exact bin rate with no shrinkage is the raw frequency
    edges = lift["features"]["adr"]["edges"]
    top = ev["adr"] >= edges[-1]
    assert rates[-1] == pytest.approx(hit[top].mean())
    # shrinkage pulls a small bin toward the base rate: 3 events, all hits, with 20 pseudo events
    small = ev.iloc[:3]
    sh = rt.fit_lift(pd.concat([ev, small]), pd.concat([hit, pd.Series([True] * 3)]), RC.model_copy(update={"pseudo_count": 20}))
    assert all(r < 0.95 for r in sh["features"]["adr"]["rates"])
    # a higher-ADR row scores higher; the score is a percentile in [0, 100]
    s = rt.lift_score(pd.DataFrame({f: [0.0, 0.0] for f in rt.LIFT_FEATURES} | {"adr": [-2.0, 2.0]}), lift)
    assert s.iloc[1] > s.iloc[0] and 0 <= s.min() and s.max() <= 100


def test_lift_handles_missing_and_constant_features():
    ev = events(500)
    ev["tightness"] = 1.0                                                            # constant: one bin
    ev.loc[:50, "rs6"] = np.nan
    hit = pd.Series(np.random.default_rng(5).random(500) < 0.2)
    lift = rt.fit_lift(ev, hit, RC)
    # a constant feature has one edge, so one empty bin (rate = base rate) and one holding everything (also about the base rate)
    assert lift["features"]["tightness"]["rates"] == pytest.approx([lift["base_rate"]] * 2, abs=0.01) and len(lift["raw_quantiles"]) == 101
    row = pd.DataFrame({f: [np.nan] for f in rt.LIFT_FEATURES})
    assert np.isnan(rt.lift_score(row, lift).iloc[0])                               # no feature at all -> no score
    assert not np.isnan(rt.lift_score(ev.iloc[:3], lift)).any()


def test_lift_table_round_trips_through_json(tmp_path):
    lift = rt.fit_lift(events(300), pd.Series(np.random.default_rng(6).random(300) < 0.3), RC)
    path = rt.save_lift(lift, "us", tmp_path)
    assert json.loads(path.read_text())["events"] == 300 and rt.load_lift("us", tmp_path) == lift
    assert rt.load_lift("india", tmp_path) is None


# --- fundamentals ---------------------------------------------------------------------------------------------


def figs(**kw) -> pd.DataFrame:
    base = dict(revenue_growth=np.nan, earnings_growth=np.nan, profit_margin=np.nan, roe=np.nan, debt_to_equity=np.nan)
    return pd.DataFrame([{**base, **kw}], index=["X"])


def test_fundamentals_score_hand_checked():
    # revenue 25% -> 1, earnings 12.5% -> 0.5, margin 7.5% -> 0.5, ROE 34% -> 1 (capped), debt 100% = 1x of 2x -> 0.5
    s = fu.score(figs(revenue_growth=0.25, earnings_growth=0.125, profit_margin=0.075, roe=0.34, debt_to_equity=100.0), RC)
    assert s.iloc[0] == pytest.approx(100 * (1 + 0.5 + 0.5 + 1 + 0.5) / 5)
    # negative growth and margin score 0; a missing part is left out, not zero; one part alone is not enough
    assert fu.score(figs(revenue_growth=-0.2, profit_margin=-0.1, roe=0.17), RC).iloc[0] == pytest.approx(100 * (0 + 0 + 1) / 3)
    assert np.isnan(fu.score(figs(revenue_growth=0.5), RC).iloc[0])
    assert fu.score(figs(revenue_growth=0.25, debt_to_equity=0.0), RC).iloc[0] == pytest.approx(100)    # no debt scores 1
    assert fu.score(figs(revenue_growth=0.25, debt_to_equity=400.0), RC).iloc[0] == pytest.approx(50)    # 4x equity scores 0


def test_fundamentals_map_round_trip_and_lookup_rules(tmp_path):
    assert fu.load_map("us", tmp_path).empty
    cur = fu.update_map(["B", "A"], fu.load_map("us", tmp_path), RC,
                        lambda s: None if s == "A" else {"revenue_growth": 0.3, "roe": 0.2, "market_cap": 1e9}, today=TODAY)[0]
    path = fu.save_map(cur, "us", tmp_path)
    assert path.read_text().splitlines()[1].startswith("A,")
    back = fu.load_map("us", tmp_path)
    assert back.loc["B", "revenue_growth"] == pytest.approx(0.3) and np.isnan(back.loc["B", "profit_margin"])
    assert back.loc["A", "status"] == "none" and back.loc["B", "status"] == "ok"
    row = lambda d, s="ok": pd.Series({"as_of": d, "status": s})
    assert fu.needs_lookup(None, TODAY, RC) and not fu.needs_lookup(row("2026-12-01"), TODAY, RC)
    assert fu.needs_lookup(row("2026-11-01"), TODAY, RC)                                        # older than 30 days
    assert not fu.needs_lookup(row("2026-12-10", "none"), TODAY, RC) and fu.needs_lookup(row("2026-11-20", "none"), TODAY, RC)


def test_fundamentals_update_is_capped_and_survives_a_refusing_source():
    rc = RC.model_copy(update={"fund_max_new_per_run": 2})
    calls = []
    new, st = fu.update_map(["A", "B", "C"], fu.load_map("zz"), rc, lambda s: calls.append(s) or {"roe": 0.1, "revenue_growth": 0.1}, today=TODAY)
    assert calls == ["A", "B"] and st.skipped_for_cap == 1 and list(new.index) == ["A", "B"]

    def refusing(s):
        raise RuntimeError("429")

    new, st = fu.update_map([f"S{i}" for i in range(20)], fu.load_map("zz"), RC, refusing, today=TODAY, max_consecutive_errors=3)
    assert st.stopped_early and st.errors == 3 and new.empty
    cfg = us_cfg()
    cur = fu.load_map("zz")
    orig = run_mod.fundamentals_mod.update_map
    run_mod.fundamentals_mod.update_map = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    try:
        assert run_mod.update_fundamentals(["A"], cfg, cur, "us") is cur
    finally:
        run_mod.fundamentals_mod.update_map = orig


def test_yahoo_figures_are_picked_and_cleaned(monkeypatch):
    class T:
        def __init__(self, s): self.info = {"revenueGrowth": 0.3, "earningsQuarterlyGrowth": 0.5, "profitMargins": float("nan"),
                                            "returnOnEquity": 0.2, "debtToEquity": 55.0, "marketCap": 2e9}

    import types, sys
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(Ticker=T))
    got = fu.yahoo_fetch("X")
    assert got == {"revenue_growth": 0.3, "earnings_growth": 0.5, "roe": 0.2, "debt_to_equity": 55.0, "market_cap": 2e9}   # NaN dropped
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(Ticker=lambda s: types.SimpleNamespace(info={"marketCap": 1e9})))
    assert fu.yahoo_fetch("X") is None                                                       # market cap alone is not a figure


# --- the study -----------------------------------------------------------------------------------------------


def test_spearman_and_quintiles_hand_checked():
    a = pd.Series(range(20), dtype=float)
    assert rs.spearman(a, a * 2 + 1) == pytest.approx(1) and rs.spearman(a, -a) == pytest.approx(-1)
    assert np.isnan(rs.spearman(a.iloc[:5], a.iloc[:5]))                                      # too few pairs
    df = pd.DataFrame({"fwd": np.r_[np.full(10, 0.1), np.full(10, -0.1)], "hit": [True] * 5 + [False] * 15})
    q = rs.quintiles(df, pd.Series(np.arange(20.0)[::-1]), q=2)                              # highest scores first half of rows
    assert q.loc[2, "mean_fwd"] == pytest.approx(0.1) and q.loc[1, "mean_fwd"] == pytest.approx(-0.1)
    assert q.loc[2, "hit_rate"] == pytest.approx(0.5) and q.loc[1, "hit_rate"] == 0 and q["events"].tolist() == [10, 10]


def test_events_on_the_textbook_setup_with_hand_checked_outcomes():
    b = textbook()
    for close in np.linspace(31.6, 35.0, 12):                      # the base then drifts up for 12 sessions
        b.append(close, close * 1.01, close * 0.99, 700_000)
    p = panels_from({"X": b})
    cfg = us_cfg(rating={"forward_days": 5, "multibagger_horizon": 10, "multibagger_multiple": 1.08})
    ev = rs.build_events(p, cfg, start_rows=100, warmup=100)
    # the textbook name qualifies from bar 150 and stays on the watchlist to bar 164: ONE event, the day it joined
    assert len(ev) == 1
    first = ev.iloc[0]
    assert first["symbol"] == "X" and first["row"] == 150 and bool(first["labelled"])        # 12 bars of future after the 10 needed
    c = p.close["X"].to_numpy()
    assert first["fwd"] == pytest.approx(c[155] / c[150] - 1)                                # 5 sessions later
    assert first["peak"] == pytest.approx(c[151:161].max() / c[150])                         # best close in the next 10 sessions
    assert bool(first["hit"]) == (c[151:161].max() / c[150] >= 1.08)
    trigger = p.high["X"].iloc[141:151].max()                                                # highest high of 10 bars up to the setup day
    assert first["risk_pct"] == pytest.approx(100 * (trigger - p.low["X"].iloc[150]) / trigger)
    sq = rt.setup_features(p, ["X"], cfg.rating, t=150).iloc[0]
    assert all(first[k] == pytest.approx(sq[k], nan_ok=True) for k in rt.SQ_KEYS) and 0 <= first["sq_rules"] <= 1
    # outcomes are None-labelled when there is not enough future: shorten the data to the setup day plus 3 bars
    short = rs.build_events(p.as_of(p.dates[153]), cfg, start_rows=100, warmup=100)
    assert not short["labelled"].any() and short["fwd"].isna().all() and not short["hit"].any()


def test_split_is_by_date_and_only_labelled_events():
    ev = pd.DataFrame({"row": [5, 1, 3, 2, 4, 6], "symbol": list("ABCDEF"), "labelled": [True, True, True, True, False, True],
                       "hit": False, "fwd": 0.0})
    tr, te = rs.split_events(ev, RC.model_copy(update={"train_fraction": 0.6}))
    assert list(tr["row"]) == [1, 2, 3] and list(te["row"]) == [5, 6]                       # 5 labelled: 60% = 3 earliest to fit


# --- watchlist ratings through run_scans and the dashboard ----------------------------------------------------


def textbook_cfg():
    return us_cfg()


def test_run_scans_rates_the_watchlist_only_when_asked():
    cfg = textbook_cfg()
    p = panels_from({"X": textbook()})
    assert scans.run_scans(p, cfg).ratings is None
    res = scans.run_scans(p, cfg, rate=True)
    assert list(res.ratings.index) == list(res.watchlist.table.index) == ["X"]
    r = res.ratings.loc["X"]
    assert set(res.ratings.columns) == set(rt.FACTORS) | {"rating", "n_factors"}
    assert np.isnan(r["fundamentals"]) and np.isnan(r["multibagger"]) and r["n_factors"] == 4      # momentum, trend, volatility, setup
    assert 0 <= r["setup"] <= 100
    figs_ = pd.DataFrame({"revenue_growth": [0.5], "earnings_growth": [0.5], "profit_margin": [0.3], "roe": [0.3], "debt_to_equity": [0.0],
                          "market_cap": [1e9], "as_of": ["2026-12-17"], "status": ["ok"]}, index=["X"])
    lift = rt.fit_lift(events(300), pd.Series(np.random.default_rng(7).random(300) < 0.3), RC) | {"validation": {"x": 1}}
    res2 = scans.run_scans(p, cfg, rate=True, fundamentals=figs_, lift=lift)
    assert res2.ratings.loc["X", "fundamentals"] == pytest.approx(100) and res2.ratings.loc["X", "n_factors"] == 6
    assert res2.rating_meta == {"x": 1}


def two_name_results():
    cfg = textbook_cfg()
    res = scans.run_scans(panels_from({"X": textbook()}), cfg, rate=True)
    # a second watchlist name Y with a lower rating, closer to its trigger
    wl = pd.concat([res.watchlist.table, res.watchlist.table.rename(index={"X": "Y"}).assign(to_trigger_pct=0.1)])
    ratings = pd.DataFrame({"momentum": [90.0, 40.0], "trend": [100.0, 50.0], "volatility": [70.0, 30.0], "multibagger": [80.0, np.nan],
                            "fundamentals": [np.nan, 20.0], "setup": [85.0, 35.0], "rating": [88.0, 40.0], "n_factors": [5, 5]}, index=["X", "Y"])
    validation = {"first": "2022-11-21", "last": "2026-11-13", "test_events": 1913, "test_hits": 133, "ic": {"rating": {"fwd": -0.052, "hit": -0.02}},
                  "top_minus_bottom_fwd": -0.019, "top_minus_bottom_hit": 0.003}
    return cfg, dataclasses.replace(res, watchlist=dataclasses.replace(res.watchlist, table=wl), ratings=ratings, rating_meta=validation)


def test_dashboard_lists_the_watchlist_best_rated_first_with_the_history_check(tmp_path):
    cfg, res = two_name_results()
    uni = pd.DataFrame({"symbol": ["X", "Y"], "source_symbol": ["X", "Y"], "name": ["X Corp", "Y Corp"], "exchange": ["NASDAQ"] * 2})
    snap = snapshot(res, cfg, uni, chart_url)
    assert [w["symbol"] for w in snap["watchlist"]] == ["X", "Y"]                  # by rating, although Y is closer to its trigger
    assert snap["watchlist"][0]["rating"] == {"score": 88.0, "momentum": 90.0, "trend": 100.0, "volatility": 70.0, "multibagger": 80.0, "fundamentals": None, "setup": 85.0}
    assert snap["rating_note"]["with_fundamentals"] == 1 and snap["rating_note"]["rated"] == 2
    data, reports, out = tmp_path / "data", tmp_path / "reports", tmp_path / "site"
    reports.mkdir()
    write_snapshot(snap, data)
    build_site(out, data, reports)
    page = (out / "index.html").read_text()
    assert "<th>Rating" in page.replace("<th aria-sort", "<th") or ">Rating<" in page
    assert "best rated first" in page and "<b>88</b>" in page and "<b>40</b>" in page
    assert "History check" in page and "1,913 later names" in page and "1.9 points below the bottom-rated fifth" in page
    assert "It did not rank outcomes in that sample." in page and "2 of 2" not in page and "1 of 2 names have them" in page
    assert "Full study" not in page                                                  # no study report in this folder
    (reports / "rating-us.md").write_text("# Setup rating study · US\n\n| a | b |\n|---|---|\n| 1 | 2 |\n")
    written = build_site(out, data, reports)
    assert "rating-us.html" in {w.name for w in written} and 'href="rating-us.html">Full study</a>' in (out / "index.html").read_text()
    assert "Setup rating study" in (out / "rating-us.html").read_text()
    (reports / "rating-us.md").unlink()
    # a snapshot saved before the setup factor existed (rating dicts without "setup"): still builds, the Setup cell is a dash
    prior = json.loads((data / "us.json").read_text())
    for w in prior["watchlist"]:
        w["rating"].pop("setup")
    (data / "us.json").write_text(json.dumps(prior))
    build_site(out, data, reports)
    page = (out / "index.html").read_text()
    assert "<b>88</b>" in page and '<td data-v="-1">–</td>' in page and "<b>40</b>" in page
    # no ratings (an old snapshot or an unrated run): the table has no rating columns and keeps the closest-to-trigger order
    old = json.loads((data / "us.json").read_text())
    for w in old["watchlist"]:
        w.pop("rating")
    old.pop("rating_note")
    (data / "us.json").write_text(json.dumps(old))
    build_site(out, data, reports)
    page = (out / "index.html").read_text()
    assert ">Rating<" not in page and "History check" not in page and "closest to their trigger first" in page


def test_both_markets_configure_the_rating():
    for market in ("us", "india"):
        rc = load_config(market).rating
        assert sum(rc.weights.model_dump().values()) == pytest.approx(1.0) and rc.weights.setup > 0
        assert sum(rc.sq_weights.model_dump().values()) == pytest.approx(1.0) and rc.sq_min_advance == pytest.approx(0.30)
        assert rc.adr_zero < rc.adr_full and rc.tight_full < rc.tight_zero and rc.risk_full < rc.risk_zero
        assert (rc.sma_long, rc.high_window, rc.bins) == (200, 252, 5)


# --- setup quality ---------------------------------------------------------------------------------------------


def consolidating_series():
    """100 sessions, t = 99. Flat at 100 (bars 0-29), a straight climb of 2 a session to 160 (30-59), then a 40-session
    consolidation: lows rising by 1 every 5 sessions from 146 to 151, one early dip to 140, volume drying up, range halving."""
    n = 100
    c, h, lo, v = (np.full(n, 100.0), np.full(n, 101.0), np.full(n, 99.0), np.full(n, 1000.0))
    for i in range(30, 60):
        c[i] = 100 + 2 * (i - 29)
        h[i], lo[i], v[i] = c[i] + 1, c[i] - 1, 2000.0
    for i in range(60, 100):
        blk = min((i - 70) // 5, 5) if i >= 70 else 0
        lo[i] = 146 + blk
        c[i] = lo[i] + 1.5
        h[i] = lo[i] + (1.5 if i >= 95 else 3.0)
        v[i] = 900.0
    lo[62] = 140.0
    return c, h, lo, v


def test_advance_and_consolidation_measures_are_hand_checked():
    c, h, lo, v = consolidating_series()
    m = rt.sq_one(c, h, lo, v, 99, RC)
    assert m["sq_advance"] == pytest.approx(161 / 99 - 1)                       # the peak high 161 on bar 59, the lowest low 99 on bar 0
    assert m["sq_er"] == pytest.approx(1.0)                                     # the path 0..59 only ever steps up
    assert m["sq_retrace"] == pytest.approx((161 - 140) / (161 - 99))           # the dip to 140 after the high, 21 of a 62-point advance
    assert m["sq_lows"] == pytest.approx(1.0)                                   # the six 5-session blocks' lows 146..151 never fall
    assert m["sq_volume"] == pytest.approx(900 / 1500)                          # run-up volume: 30 sessions of 1000 and 30 of 2000
    rng = 100 * (h[60:100] / lo[60:100] - 1)
    assert m["sq_contract"] == pytest.approx(rng[-5:].mean() / rng.mean())


def three_days(c, h, lo, v) -> float:
    return rt.sq_one(c, h, lo, v, 62, RC)["sq_days"]


def test_measures_that_need_a_longer_consolidation_stay_missing_until_it_is_long_enough():
    c, h, lo, v = consolidating_series()
    today = rt.sq_one(c, h, lo, v, 59, RC)                                       # the high is today: no consolidation yet
    assert today["sq_advance"] == pytest.approx(161 / 99 - 1) and today["sq_days"] == 0
    assert all(np.isnan(today[k]) for k in ("sq_retrace", "sq_lows", "sq_volume", "sq_contract"))
    assert rt.sq_one(c, h, lo, v, 99, RC)["sq_days"] == 40 and three_days(c, h, lo, v) == 3
    three = rt.sq_one(c, h, lo, v, 62, RC)                                       # 3 sessions after the high: only the pullback
    assert three["sq_retrace"] == pytest.approx((161 - 140) / 62) and np.isnan(three["sq_volume"])
    six = rt.sq_one(c, h, lo, v, 65, RC)                                         # 6: volume can be judged; two blocks (10) and 8 sessions of range cannot
    assert six["sq_volume"] == pytest.approx(900 / 1500) and np.isnan(six["sq_lows"]) and np.isnan(six["sq_contract"])
    ten = rt.sq_one(c, h, lo, v, 69, RC)                                         # 10: two blocks and enough range sessions
    assert not np.isnan(ten["sq_lows"]) and not np.isnan(ten["sq_contract"])


def test_the_latest_of_two_equal_highs_is_the_consolidation_high_and_bad_history_is_not_graded():
    c, h, lo, v = consolidating_series()
    h[80] = 161.0                                                                # equal to the peak on bar 59: the later one counts
    m = rt.sq_one(c, h, lo, v, 99, RC)
    assert m["sq_advance"] == pytest.approx(161 / 99 - 1)                       # the base is still the low of 99: within 67 sessions of bar 80
    assert m["sq_retrace"] == pytest.approx((161 - lo[81:100].min()) / (161 - 99))   # the pullback is measured after bar 80 only
    assert all(np.isnan(x) for x in rt.sq_one(c[:4], h[:4], lo[:4], v[:4], 3, RC).values())     # under 5 sessions before the high: no base to find
    nan = np.full(100, np.nan)
    assert all(np.isnan(x) for x in rt.sq_one(nan, nan, nan, nan, 99, RC).values())


def sq_row(**kw) -> pd.DataFrame:
    base = dict(sq_advance=0.65, sq_er=0.25, sq_retrace=0.375, sq_lows=0.5, sq_volume=0.8, sq_contract=0.85, sq_days=20, sq_rules=2 / 3)
    return pd.DataFrame([{**base, **kw}], index=["X"])


def test_setup_score_hand_checked_with_missing_parts_and_the_no_advance_penalty():
    # advance 0.65 -> 0.5 + 0.5 x (0.35 / 0.70) = 0.75; every other part lands on 0.5 except rules 2/3
    s = rt.setup_score(sq_row(), RC)
    assert s.iloc[0] == pytest.approx(100 * (0.25 * 0.75 + 0.10 * 0.5 + 0.15 * 0.5 + 0.15 * 0.5 + 0.10 * 0.5 + 0.10 * 0.5 + 0.15 * 2 / 3))
    # two parts missing: re-weighted over the rest (weights 0.25 + 0.10 + 0.15 + 0.10 + 0.15 = 0.75)
    s2 = rt.setup_score(sq_row(sq_lows=np.nan, sq_contract=np.nan), RC)
    assert s2.iloc[0] == pytest.approx(100 * (0.25 * 0.75 + 0.10 * 0.5 + 0.15 * 0.5 + 0.10 * 0.5 + 0.15 * 2 / 3) / 0.75)
    # an advance under +30% earns nothing for the advance part and halves the whole factor
    s3 = rt.setup_score(sq_row(sq_advance=0.20), RC)
    assert s3.iloc[0] == pytest.approx(0.5 * 100 * (0.10 * 0.5 + 0.15 * 0.5 + 0.15 * 0.5 + 0.10 * 0.5 + 0.10 * 0.5 + 0.15 * 2 / 3))
    # +100% or more scores the full advance mark; the scales clip: a straight climb, a tiny pullback, falling volume, a tight range
    top = rt.setup_score(sq_row(sq_advance=1.5, sq_er=0.9, sq_retrace=0.0, sq_lows=1.0, sq_volume=0.3, sq_contract=0.4, sq_rules=1.0), RC)
    assert top.iloc[0] == pytest.approx(100)
    assert np.isnan(rt.setup_score(sq_row(sq_advance=np.nan), RC).iloc[0])                    # no advance found: no score
    # a high only 2 sessions old: no consolidation yet, so the four consolidation parts score 0 (the missing measures are not skipped)
    young = rt.setup_score(sq_row(sq_days=2, sq_retrace=np.nan, sq_lows=np.nan, sq_volume=np.nan, sq_contract=np.nan), RC)
    assert young.iloc[0] == pytest.approx(100 * (0.25 * 0.75 + 0.10 * 0.5 + 0.15 * 2 / 3))
    # 7 sessions old: graded, but the parts that need more sessions are missing and left out, not zero
    mid = rt.setup_score(sq_row(sq_days=7, sq_lows=np.nan, sq_contract=np.nan), RC)
    assert mid.iloc[0] == pytest.approx(s2.iloc[0])
    # a consolidating name beats one that has pulled back hard on heavy volume
    bad = rt.setup_score(sq_row(sq_retrace=0.6, sq_volume=1.3, sq_lows=0.0, sq_contract=1.2, sq_rules=0.0), RC)
    assert bad.iloc[0] < s.iloc[0] < top.iloc[0]
