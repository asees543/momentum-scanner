"""Load and validate per-market YAML config (config/<market>.yaml).

Every threshold the scans use comes from these models. Unknown keys are rejected so a typo in the
YAML fails loudly instead of silently falling back to a default.
"""

from __future__ import annotations

import re
from datetime import time
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"


class ConfigError(Exception):
    """Raised when a config file is missing or invalid."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DataConfig(_Strict):
    provider: Literal["yfinance"] = "yfinance"
    history_years: int = Field(5, ge=1, le=30)
    adjustment: Literal["split"] = "split"
    cache_dir: str
    batch_size: int = Field(100, ge=1, le=1000)
    batch_pause_seconds: float = Field(1.0, ge=0)
    max_retries: int = Field(3, ge=0)
    incremental_overlap_bars: int = Field(10, ge=2)
    revision_tolerance_pct: float = Field(0.5, gt=0)
    universe_max_age_hours: float = Field(20, gt=0)
    timezone: str
    market_close: str
    close_buffer_minutes: int = Field(30, ge=0)
    # When the price provider has not published the newest sessions yet, fill them from another
    # source. "nse_bhavcopy" = NSE's official end-of-day file (India). "none" = wait for the provider.
    latest_day_fallback: Literal["none", "nse_bhavcopy"] = "none"
    fallback_max_days: int = Field(5, ge=1)  # look back at most this many calendar days for missing sessions

    @field_validator("timezone")
    @classmethod
    def _valid_tz(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except ZoneInfoNotFoundError as e:
            raise ValueError(f"unknown timezone {v!r}") from e
        return v

    @field_validator("market_close")
    @classmethod
    def _valid_close(cls, v: str) -> str:
        time.fromisoformat(v)  # raises ValueError on bad format
        return v

    @property
    def close_time(self) -> time:
        return time.fromisoformat(self.market_close)

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)

    def cache_path(self, root: Path = PROJECT_ROOT) -> Path:
        p = Path(self.cache_dir)
        return p if p.is_absolute() else root / p


class UniverseConfig(_Strict):
    exchanges: list[Literal["NASDAQ", "NYSE", "NYSE_AMERICAN", "NSE"]] = Field(min_length=1)
    series: list[str] = []  # NSE only: series to keep (e.g. EQ); empty = not applicable
    exclude_etfs: bool = True
    exclude_test_issues: bool = True
    exclude_symbol_patterns: list[str] = []
    exclude_name_patterns: list[str] = []

    @field_validator("exclude_symbol_patterns", "exclude_name_patterns")
    @classmethod
    def _valid_regex(cls, v: list[str]) -> list[str]:
        for pat in v:
            try:
                re.compile(pat)
            except re.error as e:
                raise ValueError(f"bad regex {pat!r}: {e}") from e
        return v


class LiquidityConfig(_Strict):
    min_price: float = Field(ge=0)
    # Average of close x volume over `window` days, in the market's currency:
    # "dollar volume" in the US, "turnover" in India.
    min_avg_traded_value: float = Field(ge=0)
    min_adr_pct: float = Field(ge=0)
    window: int = Field(20, ge=1)
    # Circuit-limit lock (SPEC India): a day "locked" at a price band traded in a range of at most
    # circuit_lock_max_range_pct while closing at least circuit_lock_min_move_pct from the prior close.
    # A stock locked on circuit_lock_consecutive_days consecutive sessions within the last
    # circuit_lock_lookback sessions fails Stage 1.
    exclude_circuit_locked: bool = False
    circuit_lock_min_move_pct: float = Field(1.9, gt=0)
    circuit_lock_max_range_pct: float = Field(0.1, ge=0)
    circuit_lock_consecutive_days: int = Field(2, ge=1)
    circuit_lock_lookback: int = Field(10, ge=1)


class WindowConfig(_Strict):
    lookback: int = Field(ge=1)  # bars back, e.g. 22 for ~1 month
    min_multiple: float = Field(gt=0)  # fixed mode: close >= min_multiple x close[lookback bars ago]


class LeadersConfig(_Strict):
    mode: Literal["fixed", "rank"]
    rank_top_pct: float = Field(gt=0, le=100)
    windows: dict[str, WindowConfig] = Field(min_length=1)
    target_count: tuple[int, int] = (25, 75)
    sort_by: str  # window name whose return orders rows (after number of scans passed)
    flag_day_move_multiple: float = Field(3.0, gt=1)  # data-quality flag, see us.yaml
    # Per-window lists (1M / 3M / 6M, each ranked by its own gain) only include names whose LAST session's
    # close x volume is above this. 0 = no floor. It does not change the leaders table or any other scan.
    min_day_value: float = Field(0, ge=0)

    @model_validator(mode="after")
    def _check(self) -> LeadersConfig:
        lo, hi = self.target_count
        if lo > hi:
            raise ValueError(f"target_count low ({lo}) > high ({hi})")
        if self.sort_by not in self.windows:
            raise ValueError(f"sort_by {self.sort_by!r} is not one of the windows {list(self.windows)}")
        return self


class SetupConfig(_Strict):
    """Stage 3: orderly consolidation (builds the watchlist). See us.yaml for each rule."""

    leader_lookback_sessions: int = Field(20, ge=1)
    require_liquid_today: bool = True  # Stage 1 must also pass on the setup / watchlist day
    sma_trend: int = Field(50, ge=1)
    sma_fast: int = Field(10, ge=1)
    sma_slow: int = Field(20, ge=1)
    high_window: int = Field(20, ge=1)
    max_below_high_pct: float = Field(15, ge=0, lt=100)
    higher_lows_bars: int = Field(5, ge=1)
    tight_min_days: int = Field(3, ge=1)
    tight_max_days: int = Field(5, ge=1)
    tight_vs_adr: float = Field(1.0, gt=0)
    dryup_max_volume_ratio: float = Field(0.70, gt=0)
    volume_avg_window: int = Field(20, ge=1)
    trigger_bars: int = Field(10, ge=1)

    @model_validator(mode="after")
    def _check(self) -> SetupConfig:
        if self.tight_min_days > self.tight_max_days:
            raise ValueError("tight_min_days must be <= tight_max_days")
        if self.sma_fast >= self.sma_slow:
            raise ValueError("sma_fast must be shorter than sma_slow")
        return self


class BreakoutConfig(_Strict):
    """Stage 4: breakout trigger on a recent watchlist name."""

    watchlist_memory_sessions: int = Field(5, ge=1)
    min_volume_ratio: float = Field(1.5, gt=0)
    max_risk_vs_adr: float = Field(1.0, gt=0)


class AlertsConfig(_Strict):
    """Phase 3 alerting: what counts as new, and when not to trust a run."""

    min_active_ratio: float = Field(0.9, gt=0, le=1)  # data-health guard, see us.yaml
    baseline_first_run: bool = True  # first run records the watchlist instead of alerting all of it
    list_wide_breakouts: bool = True  # also name breakouts whose stop is wider than ADR (own section)
    catch_up_max_sessions: int = Field(5, ge=0)  # report breakouts of up to this many missed sessions


class BacktestConfig(_Strict):
    """Phase 5 point-in-time backtest. See config/<market>.yaml for which values are assumptions."""

    benchmark: str  # Yahoo symbol: SPY (S&P 500) / ^NSEI (Nifty 50)
    cost_pct_per_side: float = Field(0.05, ge=0)  # commissions, fees, taxes per buy or sell, in %
    slippage_pct_per_side: float = Field(0.10, ge=0)  # in %
    forward_days: list[int] = Field(default_factory=lambda: [5, 10, 20], min_length=1)
    # SPEC exits: stop at the breakout-day low; sell a fraction after N days; trail the rest below an SMA.
    partial_fractions: list[float] = Field(default_factory=lambda: [1 / 3, 1 / 2], min_length=1)
    partial_after_days: list[int] = Field(default_factory=lambda: [3, 5], min_length=1)
    trail_sma: list[int] = Field(default_factory=lambda: [10, 20], min_length=1)
    headline_partial_fraction: float
    headline_partial_after_days: int
    headline_trail_sma: int
    risk_per_trade_pct: float = Field(0.5, gt=0)  # equity curve: % of equity risked per trade
    max_position_pct: float = Field(25, gt=0)  # equity curve: cap on one position's size, % of equity
    max_positions: int = Field(10, ge=1)  # equity curve: concurrent open trades
    min_risk_pct: float = Field(1.0, gt=0)  # stops closer than this are treated as this far for R and sizing
    # Market filter test: only take a trade if the benchmark closed above its n-day SMA on the session
    # before entry (the last close known when the order is placed). None = not tested.
    market_filter_sma: int | None = Field(None, ge=2)

    @model_validator(mode="after")
    def _check(self) -> BacktestConfig:
        if not any(abs(self.headline_partial_fraction - f) < 1e-6 for f in self.partial_fractions):
            raise ValueError("headline_partial_fraction must be one of partial_fractions")
        if self.headline_partial_after_days not in self.partial_after_days:
            raise ValueError("headline_partial_after_days must be one of partial_after_days")
        if self.headline_trail_sma not in self.trail_sma:
            raise ValueError("headline_trail_sma must be one of trail_sma")
        if any(not 0 < f < 1 for f in self.partial_fractions):
            raise ValueError("partial_fractions must be between 0 and 1")
        return self


class StudyConfig(_Strict):
    """Study set of past trigger touches (python -m scanner.study). Every value here is an assumption:
    they only decide which past examples are shown and how much of the chart, not any trading rule."""

    winners: int = Field(60, ge=0)  # biggest winners: top N trigger touches by trade return (headline exit)
    failures: int = Field(60, ge=0)  # random triggers that failed to confirm by the close
    confirmed_losers: int = Field(40, ge=0)  # random confirmed breakouts that still lost money
    random: int = Field(100, ge=0)  # random sample of ALL trigger touches: the realistic mix
    bars_before: int = Field(130, ge=20)  # sessions charted before the trigger day
    bars_after: int = Field(60, ge=5)  # sessions charted from the trigger day on (more if the exit is later)
    min_bars_after: int = Field(20, ge=1)  # skip triggers with fewer sessions of data after them
    winner_spacing: int = Field(20, ge=0)  # biggest winners: one card per symbol within this many sessions
    seed: int = 7  # fixed, so the same cards come out until the data changes


class JackConfig(_Strict):
    """Jack Corsellis's screener filters, copied from the user's screenshot of it (2026-11-20): close above
    the 21-day EMA, 50-day SMA and 200-day SMA, 20-day ADR above a floor, 50-day average dollar volume
    above a floor. A name "passes both screens" when it is on our leaders list, watchlist or breakouts
    AND passes these. Every comparison is strict (above, not at-or-above), as the screener words it."""

    ema_fast: int = Field(ge=2)  # close > this EMA
    sma_mid: int = Field(ge=2)  # close > this SMA
    sma_long: int = Field(ge=2)  # close > this SMA
    adr_window: int = Field(ge=2)  # ADR% averaging window
    min_adr_pct: float = Field(ge=0)  # ADR% above this
    adv_window: int = Field(ge=2)  # average dollar volume window
    min_avg_traded_value: float = Field(gt=0)  # 50-day average of close x volume above this (USD / INR)


class TriggerBarConfig(_Strict):
    """Trigger Bar scan: a tight daily bar sitting on a key moving average in an uptrend, so the NEXT session may
    break out through its high. Rules from the Blueprint Trading Course (Jack Corsellis), pages 36-37; the numbers
    marked (course) there are used as written, the rest are assumptions. See `scans.trigger_bars`."""

    min_adr_pct: float = Field(ge=0)  # 20-day ADR% at least this (the course's examples run from 1.6% to 6.9%)
    max_range_vs_adr: float = Field(gt=0)  # the bar's high-to-low % at most this x ADR% (course: 1/2 to 2/3 in better cases)
    near_ma_adr_mult: float = Field(ge=0)  # a key MA inside the bar, or within this x ADR% of it ("on or in proximity")
    ema_fast: int = Field(ge=2)  # key MAs: 10 EMA, 21 EMA, 50 SMA, 200 SMA (course)
    ema_mid: int = Field(ge=2)
    sma_mid: int = Field(ge=2)  # close must be above this SMA ("preferably above its 50-day": required here)
    sma_long: int = Field(ge=2)  # close must be above this SMA (required by the course)
    tightest_lookback: int = Field(ge=2)  # bonus: range no wider than any of the previous N bars
    volume_window: int = Field(ge=2)  # bonus: volume below its average of the N sessions before (course: 30-day)
    low_volume_ratio: float = Field(gt=0)  # "below average" = volume / that average under this
    strong_close: float = Field(ge=0, le=1)  # bonus: close in the upper part of the bar: (close - low) / (high - low) >=
    half_adr_mult: float = Field(gt=0)  # bonus: range at most this x ADR% (the tight end of the course's 1/2 to 2/3)
    min_confluence: int = Field(ge=1)  # bonus: at least this many key MAs near the bar
    stop_buffer: float = Field(ge=0)  # stop = bar low minus this many price units (course: $0.01)
    high_window: int = Field(ge=20)  # sessions behind the 52-week high shown as context (not a filter)
    message_max: int = Field(ge=0)  # names listed in the alert message (best first)
    max_listed: int = Field(ge=0)  # names kept on the dashboard (best first)


class SectorConfig(_Strict):
    """Sector and industry strength (python -m scanner.sectors fills the map; see scanner/sectors.py)."""

    min_names_sector: int = Field(ge=1)  # a sector needs at least this many liquid names to be ranked
    min_names_industry: int = Field(ge=1)  # same, for an industry
    change_sessions: int = Field(ge=1)  # "money flowing in": change in the share above the 50-day SMA over this many sessions
    sma: int = Field(ge=2)  # the average used for "share above its 50-day"
    message_sectors: int = Field(ge=0)  # sectors listed in the alert message
    message_industries: int = Field(ge=0)  # industries listed in the alert message
    dashboard_industries: int = Field(ge=0)  # industries kept on the dashboard
    max_new_per_run: int = Field(ge=0)  # unmapped liquid names looked up per run (--update-sectors)
    stale_days: int = Field(ge=1)  # a classified name is looked up again after this many days
    retry_days: int = Field(ge=1)  # a name Yahoo had no sector for is retried after this many days


class RatingWeights(_Strict):
    momentum: float = Field(ge=0)
    trend: float = Field(ge=0)
    volatility: float = Field(ge=0)
    multibagger: float = Field(ge=0)
    fundamentals: float = Field(ge=0)
    setup: float = Field(ge=0)  # setup quality: a clean advance of 30%+, then a clean consolidation


class SetupQualityWeights(_Strict):
    """How the setup-quality factor weighs its seven parts (renormalised over the parts a name has)."""

    advance: float = Field(ge=0)
    clean: float = Field(ge=0)
    retrace: float = Field(ge=0)
    lows: float = Field(ge=0)
    volume: float = Field(ge=0)
    contract: float = Field(ge=0)
    rules: float = Field(ge=0)


class RatingConfig(_Strict):
    """Setup rating for the watchlist (scanner/rating.py). Every number is an assumption unless the YAML says otherwise;
    the multibagger part is fitted on our own history by `python -m scanner.rating_study`."""

    weights: RatingWeights  # how much each factor counts (renormalised over the factors a name has)
    # momentum = average of the 3-month and 6-month return percentile among liquid names (no numbers needed)
    # trend: share of six tests passed (Minervini-style trend template)
    sma_long: int = Field(ge=2)  # the long average in the template (200)
    rising_sessions: int = Field(ge=1)  # "200-day average rising": above its own value this many sessions ago
    high_window: int = Field(ge=20)  # sessions behind the 52-week high and low
    near_high_pct: float = Field(gt=0)  # close within this % of the 52-week high
    above_low_ratio: float = Field(gt=1)  # close at least this multiple of the 52-week low
    # volatility: ADR, tightness (average range of the last 5 sessions / ADR) and planned risk / ADR
    adr_zero: float  # ADR% scoring 0 ...
    adr_full: float  # ... and ADR% scoring 1
    tight_full: float  # tightness at or below this scores 1 ...
    tight_zero: float  # ... and at or above this scores 0
    risk_full: float  # risk/ADR at or below this scores 1 ...
    risk_zero: float  # ... and at or above this scores 0
    adr_weight: float = Field(ge=0)
    tight_weight: float = Field(ge=0)
    risk_weight: float = Field(ge=0)
    # fundamentals (Yahoo, current snapshot only): each part scores min(value / full, 1)
    rev_full: float  # revenue growth (year on year) that scores 1
    eps_full: float  # earnings growth that scores 1
    margin_full: float  # profit margin that scores 1
    roe_full: float  # return on equity that scores 1
    debt_zero: float  # debt/equity (as a multiple) that scores 0
    min_fund_parts: int = Field(ge=1)  # parts needed before a fundamentals score is given
    fund_max_new_per_run: int = Field(ge=0)
    fund_stale_days: int = Field(ge=1)
    fund_retry_days: int = Field(ge=1)
    # study: what a "multibagger" is and how the lift table is fitted and tested
    multibagger_multiple: float = Field(gt=1)  # reaches this multiple of the watchlist-day close ...
    multibagger_horizon: int = Field(ge=20)  # ... within this many sessions
    forward_days: int = Field(ge=5)  # the shorter outcome: return this many sessions later
    train_fraction: float = Field(gt=0, lt=1)  # earliest share of labelled events used to fit when testing
    bins: int = Field(ge=2)  # quantile bins per feature
    pseudo_count: float = Field(ge=0)  # shrinks a sparse bin's rate toward the base rate
    # setup quality: the advance, then the consolidation (scanner/rating.py `setup_features`)
    sq_weights: SetupQualityWeights
    sq_peak_window: int = Field(ge=10)  # the consolidation high is the highest high of this many sessions
    sq_run_window: int = Field(ge=10)  # the advance starts at the lowest low this many sessions before that high
    sq_min_advance: float = Field(gt=0)  # advance needed for credit (0.30 = +30%)
    sq_adv_full: float = Field(gt=0)  # advance scoring the full mark
    sq_no_run_penalty: float = Field(ge=0, le=1)  # the factor is multiplied by this when the advance is under the minimum
    sq_er_zero: float  # efficiency ratio of the advance scoring 0 ...
    sq_er_full: float  # ... and 1
    sq_retrace_full: float  # pullback / advance at or below this scores 1 ...
    sq_retrace_zero: float  # ... and at or above this scores 0
    sq_vol_full: float  # consolidation volume / advance volume at or below this scores 1 ...
    sq_vol_zero: float  # ... and at or above this scores 0
    sq_contract_full: float  # last-5-sessions range / consolidation average range at or below this scores 1 ...
    sq_contract_zero: float  # ... and at or above this scores 0
    sq_min_base: int = Field(ge=1)  # sessions since the high needed to grade the consolidation at all
    sq_block: int = Field(ge=2)  # session blocks used to judge higher lows


class MarketConfig(_Strict):
    market: str
    currency: str
    data: DataConfig
    universe: UniverseConfig
    liquidity: LiquidityConfig
    leaders: LeadersConfig
    setup: SetupConfig
    breakout: BreakoutConfig
    alerts: AlertsConfig
    backtest: BacktestConfig
    study: StudyConfig
    jack: JackConfig
    trigger_bar: TriggerBarConfig
    sectors: SectorConfig
    rating: RatingConfig


def load_config(market: str, config_dir: Path = CONFIG_DIR) -> MarketConfig:
    """Read config/<market>.yaml and validate it. Raises ConfigError with a readable message."""
    path = Path(config_dir) / f"{market}.yaml"
    if not path.exists():
        raise ConfigError(f"No config for market {market!r}: {path} not found")
    try:
        raw = yaml.safe_load(path.read_text())
    except yaml.YAMLError as e:
        raise ConfigError(f"{path}: invalid YAML: {e}") from e
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: expected a mapping at top level")
    try:
        cfg = MarketConfig.model_validate(raw)
    except ValidationError as e:
        lines = [f"{path}: invalid config"]
        for err in e.errors():
            loc = ".".join(str(p) for p in err["loc"])
            lines.append(f"  {loc}: {err['msg']}")
        raise ConfigError("\n".join(lines)) from e
    if cfg.market != market:
        raise ConfigError(f"{path}: 'market' is {cfg.market!r}, expected {market!r}")
    return cfg
