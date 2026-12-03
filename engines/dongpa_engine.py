
# -*- coding: utf-8 -*-
"""
Dongpa Backtest Engine (LOC-only, Daily N-Tranche Buy)
- Integer share enforcement: buy_qty is an integer number of shares.
- Journal columns are in Korean.
"""
import math
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
import pandas as pd

# ---------------------- Indicators / Utils ----------------------

def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten yfinance MultiIndex columns (e.g. ('Close', 'SOXL')) to a
    single level ('Close', ...).

    Recent yfinance versions return MultiIndex columns even for a single
    ticker. When that happens, ``df['Close']`` is a DataFrame rather than a
    Series, so a mask like ``df[df['Close'].notna()]`` aligns on columns
    instead of filtering rows — silently letting NaN-close rows (e.g. the
    current, not-yet-closed trading day) slip through. Collapsing the ticker
    level keeps all downstream ``df['Close']`` / ``df.loc[d, 'Close']`` access
    scalar and correct.
    """
    if df is None:
        return df
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    return df

def wilder_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    roll_up = up.ewm(alpha=1/period, adjust=False).mean()
    roll_down = down.ewm(alpha=1/period, adjust=False).mean()
    rs = roll_up / roll_down.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50.0)

def to_weekly_close(df_daily: pd.DataFrame) -> pd.Series:
    return df_daily['Close'].resample('W-FRI').last().dropna()

def cross_up(prev: float, curr: float, level: float) -> bool:
    return prev < level and curr >= level

def cross_down(prev: float, curr: float, level: float) -> bool:
    return prev > level and curr <= level


def moving_average(series: pd.Series, period: int) -> pd.Series:
    """Calculate simple moving average."""
    return series.rolling(window=period, min_periods=1).mean()


def golden_cross(short_ma: pd.Series, long_ma: pd.Series) -> pd.Series:
    """Detect golden cross (short MA crosses above long MA)."""
    prev_short = short_ma.shift(1)
    prev_long = long_ma.shift(1)
    return (prev_short <= prev_long) & (short_ma > long_ma)


def death_cross(short_ma: pd.Series, long_ma: pd.Series) -> pd.Series:
    """Detect death cross (short MA crosses below long MA)."""
    prev_short = short_ma.shift(1)
    prev_long = long_ma.shift(1)
    return (prev_short >= prev_long) & (short_ma < long_ma)


def weekly_roc(series: pd.Series, period: int = 4) -> pd.Series:
    """N주 변화율 (Rate of Change). 양수=상승, 음수=하락."""
    shifted = series.shift(period)
    return (series - shifted) / shifted.replace(0, np.nan)


def hysteresis_state(enter: pd.Series, leave: pd.Series) -> pd.Series:
    """1.0 from the first True in ``enter``, 0.0 from the first True in ``leave``; days where
    neither fires hold the previous state (NaN before the first decisive day)."""
    raw = pd.Series(np.where(enter, 1.0, np.where(leave, 0.0, np.nan)), index=enter.index)
    return raw.ffill()

def _scalar(value):
    if isinstance(value, pd.Series):
        if value.empty:
            return float("nan")
        return value.iloc[0]
    return value

# Monetary rounding helpers (2 decimal places for trade calculations)
MONEY_QUANT = Decimal("0.01")
SHARES_QUANT = Decimal("0.00000001")  # 8 decimal places for fractional shares (crypto)
ONE = Decimal("1")
HUNDRED = Decimal("100")


def to_decimal(value) -> Decimal:
    if isinstance(value, Decimal):
        return value
    if value is None:
        return Decimal("0")
    if isinstance(value, (pd.Series, pd.Index, np.ndarray, list, tuple)):
        size = len(value)
        if size == 0:
            return Decimal("0")
        if size == 1:
            first = value.iloc[0] if hasattr(value, "iloc") else value[0]
            return to_decimal(first)
        raise ValueError(f"Expected scalar for money conversion, got container of size {size}")
    if isinstance(value, (int, np.integer)):
        return Decimal(int(value))
    if isinstance(value, (float, np.floating)):
        if math.isnan(value) or math.isinf(value):
            raise ValueError(f"Invalid numeric value for money: {value}")
        return Decimal(str(value))
    if isinstance(value, str):
        stripped = value.strip()
        if stripped == "":
            return Decimal("0")
        lower = stripped.lower()
        if lower in {"nan", "inf", "-inf", "+inf"}:
            raise ValueError(f"Invalid numeric value for money: {value}")
        return Decimal(stripped)
    try:
        if pd.isna(value):
            raise ValueError("Encountered NaN while converting to Decimal.")
    except TypeError:
        pass
    return Decimal(str(value))


def money(value) -> Decimal:
    return to_decimal(value).quantize(MONEY_QUANT, rounding=ROUND_HALF_UP)


def shares(value, allow_fractional: bool = False) -> Decimal:
    """Round share quantity - integer or fractional (8 decimal places)"""
    d = to_decimal(value)
    if allow_fractional:
        return d.quantize(SHARES_QUANT, rounding=ROUND_HALF_UP)
    else:
        return Decimal(int(d))


def shares_to_float(value, allow_fractional: bool = False) -> float | None:
    """Convert shares to float with appropriate precision"""
    if value is None:
        return None
    if allow_fractional:
        return round(float(value), 8)
    else:
        return float(int(value))


def shares_text(value, allow_fractional: bool = False) -> str:
    """표시용 수량 문자열. 정수 수량은 소수점 없이(23), 소수 수량은 필요한 자리까지만(23.5)"""
    number = shares_to_float(value, allow_fractional)
    if number is None:
        return "—"
    if float(number).is_integer():
        return f"{int(number)}"
    return f"{number:.8f}".rstrip("0").rstrip(".")


def money_to_float(value) -> float | None:
    if value is None:
        return None
    return round(float(value), 2)

# ---------------------- Config Models ----------------------

@dataclass(frozen=True)
class ModeParams:
    buy_cond_pct: float     # Buy condition (%) relative to previous close
    tp_pct: float           # Take profit (%)
    max_hold_days: int      # Max holding days
    slices: int             # N tranches (cash split by N)
    stop_loss_pct: float | None = None

@dataclass(frozen=True)
class CapitalParams:
    initial_cash: float
    # Broker costs, % of the filled amount (Meritz US: 0.07 commission both ways,
    # SEC fee 0.00206 on sells with a $0.01 minimum). With netting on, the broker
    # only fills the net shares, so a day's costs are charged on the net amounts.
    fee_pct: float = 0.0
    sec_fee_pct: float = 0.0
    # Deposits (+) / withdrawals (−) as (date, amount): applied before that session's
    # orders (a weekend date applies to the next session), and the tranche base resets
    # to the new cash. Dates before the first session apply on it.
    cash_flows: tuple[tuple[date, float], ...] = ()

@dataclass(frozen=True)
class StrategyParams:
    target_ticker: str
    momentum_ticker: str
    rsi_period: int = 14
    enable_netting: bool = True
    allow_fractional_shares: bool = False
    defense: ModeParams | None = None
    offense: ModeParams | None = None
    # Mode switching strategy: "rsi" or "ma_cross"
    mode_switch_strategy: str = "rsi"
    # RSI threshold parameters (for "rsi" strategy)
    rsi_high_threshold: float = 65.0  # Upper RSI threshold for defense mode
    rsi_mid_low: float = 40.0         # Lower bound of middle range
    rsi_mid_high: float = 60.0        # Upper bound of middle range
    rsi_low_threshold: float = 35.0   # Lower RSI threshold for offense mode
    rsi_neutral: float = 50.0         # Neutral line for crossover detection
    # Moving average parameters (for "ma_cross" strategy)
    ma_short_period: int = 5          # Short MA period (weeks for weekly data)
    ma_long_period: int = 20          # Long MA period (weeks for weekly data)
    # ROC parameters (for "roc" strategy)
    roc_period: int = 4               # N-week Rate of Change period
    # BTC overnight parameters (for "btc_overnight" strategy)
    btc_lookback_days: int = 1        # N calendar days for BTC return
    btc_threshold_pct: float = 0.0    # Min % return to trigger mode (0 = any positive)
    # Trend + VIX parameters (for "trend_vix" strategy). A strong market (momentum close above
    # its SMA band AND VIX calm) trades the "defense" params; anything else trades "offense",
    # i.e. buys weakness with bigger tranches. Both signals hold their state inside the band.
    trend_sma_days: int = 30          # Daily SMA length on the momentum ticker
    trend_band_pct: float = 4.0       # Up above SMA×(1+band), down below SMA×(1−band)
    vix_low: float = 26.0             # VIX below this → calm
    vix_high: float = 34.0            # VIX above this → stressed
    # Buy execution: use min(tranche_budget, cash) instead of skipping when cash < tranche_budget
    cash_limited_buy: bool = False
    # Step (spread) buy ladder, mirroring the order book's LOC orders.
    # None = legacy fill: buy floor(budget / close) shares whenever close <= limit.
    # int  = buy the base qty at the limit plus `spread_buy_step` shares for every
    #        lower step whose price is >= close. The order book's level count only
    #        limits how many rows it displays, so the backtest does not cap steps.
    spread_buy_step: int | None = None
    # Stop-loss streak breaker: sl_breaker_count stop-losses of offense lots within
    # sl_breaker_window sessions force defense for the next sl_breaker_days sessions.
    # The mode signal keeps its own state underneath, so it resumes untouched. 0 = off.
    # Only stops on or after sl_breaker_start count (None = the whole history), so turning
    # the breaker on for live accounts leaves the replayed ledger before that date as it was.
    sl_breaker_count: int = 0
    sl_breaker_window: int = 10
    sl_breaker_days: int = 5
    sl_breaker_start: pd.Timestamp | None = None

    def __post_init__(self):
        if self.defense is None or self.offense is None:
            raise ValueError("StrategyParams requires both 'defense' and 'offense' ModeParams")
        if self.sl_breaker_count > 0 and self.mode_switch_strategy == "btc_overnight":
            raise ValueError("sl_breaker needs a next-session mode signal; btc_overnight decides the same day")

# ---------------------- Step (spread) buy ladder ----------------------

SPREAD_MIN_DROP_PCT = Decimal("-50")
SPREAD_MAX_LEVELS = 400  # safety cap for a floor-bounded ladder


def _spread_step_price(budget: Decimal, ref_qty: Decimal, n: int, step: int) -> Decimal:
    """Price where ``budget`` buys ``ref_qty + n * step`` shares, rounded to the entered cent."""
    return money(budget / (ref_qty + Decimal(n * step)))


def spread_ladder(
    budget,
    ref_price,
    levels: int,
    step: int,
    allow_fractional: bool = False,
    floor_price=None,
) -> list[tuple[Decimal, Decimal]]:
    """Lower LOC buy steps below the base buy: [(price, qty), ...] high → low.

    Step ``n`` is placed at the price where ``budget`` would buy
    ``ref_qty + n * step`` shares. The backtest fills against the same
    prices via :func:`spread_fill_qty`. With ``floor_price`` the ladder runs
    down to that price (``levels`` is then only a safety cap).
    """
    budget = to_decimal(budget)
    ref_price = to_decimal(ref_price)
    if budget <= 0 or ref_price <= 0 or levels <= 0 or step <= 0:
        return []
    ref_qty = shares(budget / ref_price, allow_fractional)
    if ref_qty <= 0:
        return []
    floor = to_decimal(floor_price) if floor_price else None
    rows: list[tuple[Decimal, Decimal]] = []
    for n in range(1, levels + 1):
        price = _spread_step_price(budget, ref_qty, n, step)
        if (price / ref_price - ONE) * HUNDRED < SPREAD_MIN_DROP_PCT or price <= 0:
            break
        if floor is not None and price < floor:
            break
        rows.append((price, Decimal(step)))
    return rows


def spread_fill_qty(budget, ref_price, close, step: int, allow_fractional: bool = False) -> Decimal:
    """Shares filled by the steps below the base buy: ``step`` per step price >= close (no level cap)."""
    budget = to_decimal(budget)
    ref_price = to_decimal(ref_price)
    close = to_decimal(close)
    if budget <= 0 or ref_price <= 0 or close <= 0 or step <= 0:
        return Decimal("0")
    ref_qty = shares(budget / ref_price, allow_fractional)
    if ref_qty <= 0:
        return Decimal("0")
    n = 0
    while close <= _spread_step_price(budget, ref_qty, n + 1, step):
        n += 1
    return Decimal(n * step)


SEC_FEE_MIN = Decimal("0.01")


def buy_fee(amount: Decimal, fee_pct: float) -> Decimal:
    """Commission on a filled buy amount, rounded to the cent."""
    if amount <= 0 or not fee_pct:
        return Decimal("0")
    return money(amount * to_decimal(fee_pct) / HUNDRED)


def sell_fee(amount: Decimal, fee_pct: float, sec_fee_pct: float) -> Decimal:
    """Commission plus SEC fee (at least a cent) on a filled sell amount."""
    if amount <= 0:
        return Decimal("0")
    sec = max(SEC_FEE_MIN, money(amount * to_decimal(sec_fee_pct) / HUNDRED)) if sec_fee_pct else Decimal("0")
    return money(buy_fee(amount, fee_pct) + sec)


def net_fills(buy_qty: Decimal, buy_amt: Decimal, sell_qty: Decimal, sell_amt: Decimal, close: Decimal, netting: bool):
    """(net_buy_qty, net_buy_amt, net_sell_qty, net_sell_amt): what the broker fills once
    a same-close buy and sell offset each other (both fill at the close)."""
    if not netting or buy_qty <= 0 or sell_qty <= 0:
        return buy_qty, buy_amt, sell_qty, sell_amt
    offset_qty = min(buy_qty, sell_qty)
    offset_amt = money(offset_qty * close)
    return (
        buy_qty - offset_qty,
        money(max(Decimal("0"), buy_amt - offset_amt)),
        sell_qty - offset_qty,
        money(max(Decimal("0"), sell_amt - offset_amt)),
    )


def netting_floor_price(lots: list[dict], buy_limit: Decimal, buy_qty: Decimal | None = None) -> Decimal | None:
    """Order-book netting floor: cheapest sell order at or below the buy limit, minus a cent.

    Mirrors ``apply_netting``: the sell sheet holds each lot's TP at or below the
    buy limit, and the order book anchors its spread ladder one cent under the
    cheapest one the base buy nets against. A lot that expires today is an MOC sell:
    it needs no mirror buy and nets first, so when the expiring shares take the whole
    base buy (``buy_qty``) no TP is netted and there is no floor (2026-12-02).
    """
    prices = []
    expiring_qty = Decimal("0")
    for lot in lots:
        expiring = lot['max_hold'] > 0 and lot['days'] + 1 >= lot['max_hold']
        if expiring:
            expiring_qty += to_decimal(lot.get('qty', 0))
        elif lot['tp'] <= buy_limit:
            prices.append(lot['tp'])
    if not prices or (buy_qty is not None and expiring_qty >= buy_qty):
        return None
    return money(min(prices) - Decimal("0.01"))


# ---------------------- Indicator Data ----------------------

@dataclass(frozen=True)
class Indicators:
    """Pre-computed indicator series from compute_indicators()."""
    strategy: str  # "rsi" | "ma_cross" | "roc" | "btc_overnight" | "trend_vix"
    weekly_rsi: pd.Series | None = None
    weekly_rsi_delta: pd.Series | None = None
    daily_rsi: pd.Series | None = None
    daily_rsi_delta: pd.Series | None = None
    daily_prev_week: pd.Series | None = None
    weekly_ma_short: pd.Series | None = None
    weekly_ma_long: pd.Series | None = None
    daily_golden: pd.Series | None = None
    daily_death: pd.Series | None = None
    daily_ma_short: pd.Series | None = None
    daily_ma_long: pd.Series | None = None
    daily_roc: pd.Series | None = None
    daily_btc_signal: pd.Series | None = None
    trend_vix_state: pd.Series | None = None   # full history: "defense" (strong) / "offense" (weak) / None
    daily_trend_up: pd.Series | None = None     # 1.0 up / 0.0 down / NaN
    daily_vix_calm: pd.Series | None = None     # 1.0 calm / 0.0 stressed / NaN

# ---------------------- Backtest Result ----------------------

@dataclass(frozen=True)
class BacktestResult:
    equity: pd.Series
    journal: pd.DataFrame
    trade_log: pd.DataFrame
    cash_end: float
    open_positions: int

# ---------------------- Pure Functions: Indicators ----------------------

def compute_indicators(
    daily_target: pd.DataFrame,
    daily_momo: pd.DataFrame,
    params: StrategyParams,
    btc_data: pd.DataFrame | None = None,
    vix_data: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, Indicators]:
    """Pure: compute all indicator series from raw data.
    Returns (aligned_target_df, indicators)."""
    df = normalize_ohlcv(daily_target).copy().sort_index()
    momo = normalize_ohlcv(daily_momo).copy().sort_index()
    btc_data = normalize_ohlcv(btc_data)

    if 'Close' in df.columns:
        df = df[df['Close'].notna()].copy()
    if 'Close' in momo.columns:
        momo = momo[momo['Close'].notna()].copy()

    # Calculate indicators FIRST using full momo data (for proper warm-up)
    w_close = to_weekly_close(momo)

    ind_kwargs: dict = {"strategy": params.mode_switch_strategy}
    _btc_close = None  # for btc_overnight, used after alignment

    if params.mode_switch_strategy == "rsi":
        w_rsi = wilder_rsi(w_close, params.rsi_period)
        ind_kwargs["weekly_rsi"] = w_rsi
        ind_kwargs["weekly_rsi_delta"] = w_rsi.diff()
    elif params.mode_switch_strategy == "ma_cross":
        w_ma_short = moving_average(w_close, params.ma_short_period)
        w_ma_long = moving_average(w_close, params.ma_long_period)
        ind_kwargs["weekly_ma_short"] = w_ma_short
        ind_kwargs["weekly_ma_long"] = w_ma_long
    elif params.mode_switch_strategy == "roc":
        ind_kwargs["daily_roc"] = None  # placeholder, set after alignment
    elif params.mode_switch_strategy == "btc_overnight":
        if btc_data is None:
            raise ValueError("btc_data required for btc_overnight strategy")
        btc_close = btc_data['Close']
        if isinstance(btc_close, pd.DataFrame):
            btc_close = btc_close.iloc[:, 0]
        _btc_close = btc_close.sort_index()
    elif params.mode_switch_strategy == "trend_vix":
        if vix_data is None:
            raise ValueError("vix_data required for trend_vix strategy")
        vix_close = normalize_ohlcv(vix_data)['Close'].dropna().sort_index()
        m_close = momo['Close']
        ratio = m_close / m_close.rolling(params.trend_sma_days).mean()
        band = params.trend_band_pct / 100.0
        trend_up = hysteresis_state(ratio > 1 + band, ratio < 1 - band)
        vix_calm = hysteresis_state(vix_close < params.vix_low, vix_close > params.vix_high)
        union = trend_up.index.union(vix_calm.index)
        t_u, v_u = trend_up.reindex(union).ffill(), vix_calm.reindex(union).ffill()
        state = pd.Series(np.where((t_u == 1) & (v_u == 1), "defense", "offense"), index=union, dtype=object)
        state[t_u.isna() | v_u.isna()] = None
        ind_kwargs.update(trend_vix_state=state, _trend_up=trend_up, _vix_calm=vix_calm)
    else:
        raise ValueError(f"Unknown mode_switch_strategy: {params.mode_switch_strategy}")

    # THEN align df to common period (momo kept full for indicator lookback)
    common_start = max(df.index.min(), momo.index.min())
    common_end = min(df.index.max(), momo.index.max())
    df = df[(df.index >= common_start) & (df.index <= common_end)]

    # Reindex indicators to df's trading days
    if params.mode_switch_strategy == "rsi":
        ind_kwargs["daily_rsi"] = ind_kwargs["weekly_rsi"].reindex(df.index, method='ffill')
        ind_kwargs["daily_rsi_delta"] = ind_kwargs["weekly_rsi_delta"].reindex(df.index, method='ffill')
        ind_kwargs["daily_prev_week"] = ind_kwargs["weekly_rsi"].shift(1).reindex(df.index, method='ffill')
    elif params.mode_switch_strategy == "ma_cross":
        w_golden = golden_cross(ind_kwargs["weekly_ma_short"], ind_kwargs["weekly_ma_long"])
        w_death = death_cross(ind_kwargs["weekly_ma_short"], ind_kwargs["weekly_ma_long"])
        ind_kwargs["daily_ma_short"] = ind_kwargs["weekly_ma_short"].reindex(df.index, method='ffill')
        ind_kwargs["daily_ma_long"] = ind_kwargs["weekly_ma_long"].reindex(df.index, method='ffill')
        ind_kwargs["daily_golden"] = w_golden.reindex(df.index, method='ffill', fill_value=False)
        ind_kwargs["daily_death"] = w_death.reindex(df.index, method='ffill', fill_value=False)
    elif params.mode_switch_strategy == "roc":
        w_roc = weekly_roc(w_close, params.roc_period)
        ind_kwargs["daily_roc"] = w_roc.reindex(df.index, method='ffill')
    elif params.mode_switch_strategy == "btc_overnight":
        target_dates = df.index
        lookback = params.btc_lookback_days
        d1_dates = target_dates - pd.Timedelta(days=1)
        btc_d1 = _btc_close.reindex(d1_dates, method='ffill')
        dn_dates = target_dates - pd.Timedelta(days=1 + lookback)
        btc_dn = _btc_close.reindex(dn_dates, method='ffill')
        ind_kwargs["daily_btc_signal"] = pd.Series(
            (btc_d1.values / btc_dn.values) - 1,
            index=target_dates
        )
    elif params.mode_switch_strategy == "trend_vix":
        def _align(series: pd.Series) -> pd.Series:
            return series.reindex(series.index.union(df.index)).ffill().reindex(df.index)
        ind_kwargs["daily_trend_up"] = _align(ind_kwargs.pop("_trend_up"))
        ind_kwargs["daily_vix_calm"] = _align(ind_kwargs.pop("_vix_calm"))

    return df, Indicators(**ind_kwargs)

# ---------------------- Pure Functions: Mode Decisions ----------------------

def eval_rsi_conditions(rsi: float, prev_w: float, delta: float, params: StrategyParams) -> str | None:
    """Evaluate RSI conditions and return mode change, or None to keep current."""
    is_down = delta < 0
    is_up = delta > 0

    rsi_high = params.rsi_high_threshold
    rsi_mid_low = params.rsi_mid_low
    rsi_mid_high = params.rsi_mid_high
    rsi_low = params.rsi_low_threshold
    rsi_neutral = params.rsi_neutral

    cond_def = (is_down and (rsi >= rsi_high or (rsi_mid_low < rsi < rsi_neutral) or cross_down(prev_w, rsi, rsi_neutral)))
    cond_off = (is_up and (cross_up(prev_w, rsi, rsi_neutral) or (rsi_neutral < rsi < rsi_mid_high) or (rsi < rsi_low)))

    if cond_off and not cond_def:
        return "offense"
    if cond_def and not cond_off:
        return "defense"
    return None


def _decide_mode_rsi(idx, prev_mode: str, indicators: Indicators, params: StrategyParams) -> str:
    rsi_raw = _scalar(indicators.daily_rsi.loc[idx])
    if pd.isna(rsi_raw):
        return prev_mode or "defense"
    rsi = float(rsi_raw)

    prev_raw = _scalar(indicators.daily_prev_week.loc[idx])
    prev_w = float(prev_raw) if not pd.isna(prev_raw) else rsi

    delta_raw = _scalar(indicators.daily_rsi_delta.loc[idx])
    delta = float(delta_raw) if not pd.isna(delta_raw) else 0.0

    return eval_rsi_conditions(rsi, prev_w, delta, params) or prev_mode or "defense"


def _decide_mode_ma_cross(idx, prev_mode: str, indicators: Indicators) -> str:
    is_golden = _scalar(indicators.daily_golden.loc[idx])
    is_death = _scalar(indicators.daily_death.loc[idx])
    ma_short = _scalar(indicators.daily_ma_short.loc[idx])
    ma_long = _scalar(indicators.daily_ma_long.loc[idx])

    if pd.isna(ma_short) or pd.isna(ma_long):
        return prev_mode or "defense"

    if is_golden:
        return "offense"
    if is_death:
        return "defense"

    if ma_short > ma_long:
        return "offense"
    else:
        return "defense"


def _decide_mode_roc(idx, prev_mode: str, indicators: Indicators) -> str:
    roc_raw = _scalar(indicators.daily_roc.loc[idx])
    if pd.isna(roc_raw):
        return prev_mode or "defense"
    roc_val = float(roc_raw)
    if roc_val > 0:
        return "offense"
    elif roc_val < 0:
        return "defense"
    return prev_mode or "defense"


def _decide_mode_btc(idx, prev_mode: str, indicators: Indicators, params: StrategyParams) -> str:
    sig = _scalar(indicators.daily_btc_signal.loc[idx])
    if pd.isna(sig):
        return prev_mode or "defense"
    threshold = params.btc_threshold_pct / 100.0
    sig_val = float(sig)
    if sig_val > threshold:
        return "offense"
    elif sig_val < -threshold:
        return "defense"
    return prev_mode or "defense"


def _trend_vix_mode(trend_up, vix_calm) -> str | None:
    if pd.isna(trend_up) or pd.isna(vix_calm):
        return None
    return "defense" if trend_up == 1 and vix_calm == 1 else "offense"


def _decide_mode_trend_vix(idx, prev_mode: str, indicators: Indicators) -> str:
    mode = _trend_vix_mode(_scalar(indicators.daily_trend_up.loc[idx]), _scalar(indicators.daily_vix_calm.loc[idx]))
    return mode or prev_mode or "defense"


def decide_mode(idx, prev_mode: str, indicators: Indicators, params: StrategyParams) -> str:
    """Decide trading mode for a given day. Pure function."""
    strategy = indicators.strategy
    if strategy == "rsi":
        return _decide_mode_rsi(idx, prev_mode, indicators, params)
    elif strategy == "ma_cross":
        return _decide_mode_ma_cross(idx, prev_mode, indicators)
    elif strategy == "roc":
        return _decide_mode_roc(idx, prev_mode, indicators)
    elif strategy == "btc_overnight":
        return _decide_mode_btc(idx, prev_mode, indicators, params)
    elif strategy == "trend_vix":
        return _decide_mode_trend_vix(idx, prev_mode, indicators)
    else:
        raise ValueError(f"Unknown mode_switch_strategy: {strategy}")


def determine_initial_mode(backtest_start, indicators: Indicators, params: StrategyParams) -> str:
    """Determine initial mode by replaying weekly indicator data before backtest start."""
    if params.mode_switch_strategy == "rsi":
        w_rsi = indicators.weekly_rsi
        if w_rsi is None:
            return "defense"
        pre_weeks = w_rsi[w_rsi.index < backtest_start]
        if pre_weeks.empty:
            return "defense"

        rsi_delta = indicators.weekly_rsi_delta
        prev_rsi = w_rsi.shift(1)

        mode = "defense"
        for week_date in pre_weeks.index:
            rsi_raw = _scalar(pre_weeks.loc[week_date])
            if pd.isna(rsi_raw):
                continue
            rsi_val = float(rsi_raw)

            delta_raw = _scalar(rsi_delta.loc[week_date]) if week_date in rsi_delta.index else None
            delta = float(delta_raw) if delta_raw is not None and not pd.isna(delta_raw) else 0.0

            prev_raw = _scalar(prev_rsi.loc[week_date]) if week_date in prev_rsi.index else None
            prev_w = float(prev_raw) if prev_raw is not None and not pd.isna(prev_raw) else rsi_val

            result = eval_rsi_conditions(rsi_val, prev_w, delta, params)
            if result is not None:
                mode = result

        return mode

    elif params.mode_switch_strategy == "ma_cross":
        w_short = indicators.weekly_ma_short
        w_long = indicators.weekly_ma_long
        if w_short is None or w_long is None:
            return "defense"
        pre_short = w_short[w_short.index < backtest_start]
        pre_long = w_long[w_long.index < backtest_start]
        if pre_short.empty or pre_long.empty:
            return "defense"

        last_short = float(_scalar(pre_short.iloc[-1]))
        last_long = float(_scalar(pre_long.iloc[-1]))

        if pd.isna(last_short) or pd.isna(last_long):
            return "defense"

        return "offense" if last_short > last_long else "defense"

    elif params.mode_switch_strategy == "roc":
        d_roc = indicators.daily_roc
        if d_roc is None:
            return "defense"
        # For ROC we use the daily_roc which is already weekly_roc reindexed;
        # look at the underlying weekly_roc before backtest start.
        # Since we don't store weekly_roc_series separately, use daily_roc's
        # pre-backtest values (which are ffill'd from weekly).
        pre_roc = d_roc[d_roc.index < backtest_start]
        if pre_roc.empty:
            return "defense"

        last_roc = _scalar(pre_roc.iloc[-1])
        if pd.isna(last_roc):
            return "defense"

        return "offense" if float(last_roc) > 0 else "defense"

    elif params.mode_switch_strategy == "trend_vix":
        state = indicators.trend_vix_state
        if state is None:
            return "defense"
        before = state[state.index < backtest_start].dropna()
        return before.iloc[-1] if not before.empty else "defense"

    elif params.mode_switch_strategy == "btc_overnight":
        btc_sig = indicators.daily_btc_signal
        if btc_sig is not None and not btc_sig.empty:
            first_sig = _scalar(btc_sig.iloc[0])
            if not pd.isna(first_sig):
                threshold = params.btc_threshold_pct / 100.0
                sig_val = float(first_sig)
                if sig_val > threshold:
                    return "offense"
                elif sig_val < -threshold:
                    return "defense"
        return "defense"

    return "defense"

# ---------------------- Pure Function: run_backtest ----------------------

def run_backtest(
    daily_target: pd.DataFrame,
    daily_momo: pd.DataFrame,
    params: StrategyParams,
    cap: CapitalParams,
    btc_data: pd.DataFrame | None = None,
    vix_data: pd.DataFrame | None = None,
) -> BacktestResult:
    """Run full backtest. Pure function — same inputs, same outputs."""
    df, indicators = compute_indicators(daily_target, daily_momo, params, btc_data, vix_data)

    dates = df.index
    cash = money(cap.initial_cash)
    principal = cash  # initial cash + deposits − withdrawals so far
    flows = sorted((pd.Timestamp(when), to_decimal(amount)) for when, amount in cap.cash_flows)
    flow_idx = 0

    if len(dates) == 0:
        return BacktestResult(
            equity=pd.Series(dtype=float, name='Equity'),
            journal=pd.DataFrame(),
            trade_log=pd.DataFrame(),
            cash_end=money_to_float(cash),
            open_positions=0,
        )

    mode = determine_initial_mode(dates[0], indicators, params)
    # Weekly indicators are stamped on the Friday whose close they include, so they can
    # only steer LOC orders from the next session on. BTC trades overnight: its signal for
    # day d is already known before the US close.
    same_day_signal = params.mode_switch_strategy == "btc_overnight"
    base_mode = mode
    breaker_on = params.sl_breaker_count > 0
    breaker_start = pd.Timestamp(params.sl_breaker_start) if params.sl_breaker_start is not None else None
    breaker_stops: list[int] = []
    breaker_left = 0
    lots = []
    trades = []
    daily_rows = []
    equity_curve = []
    eq_dates = []
    realized_cumulative = Decimal("0")

    def tranche_budget_for(slices: int, base_cash: Decimal) -> Decimal:
        return money(base_cash / Decimal(max(1, slices)))

    m = params.offense if mode == "offense" else params.defense
    tranche_base_cash = cash
    tranche_budget = tranche_budget_for(m.slices, tranche_base_cash)
    prev_close = money(df['Close'].iloc[0])

    peak_equity = float(cash)

    for i, d in enumerate(dates):
        close = money(df.loc[d, 'Close'])

        flow_today = Decimal("0")
        while flow_idx < len(flows) and flows[flow_idx][0] <= d:
            flow_today += flows[flow_idx][1]
            flow_idx += 1
        if flow_today != Decimal("0"):
            flow_today = money(flow_today)
            cash = money(cash + flow_today)
            principal = money(principal + flow_today)
            tranche_base_cash = cash
            peak_equity += float(flow_today)  # money moved, not a drawdown

        if same_day_signal:
            mode = decide_mode(d, mode, indicators, params)
        m = params.offense if mode == "offense" else params.defense

        tranche_budget = tranche_budget_for(m.slices, tranche_base_cash)

        # LOC Buy (once per day) with share quantity enforcement
        buy_limit = money(prev_close * (ONE + to_decimal(m.buy_cond_pct) / HUNDRED)) if i > 0 else None
        buy_trade_id = None
        new_lot = None
        buy_qty_executed = Decimal("0")
        buy_amt_value = Decimal("0")
        planned_buy_qty = Decimal("0")
        planned_buy_order_value = Decimal("0")
        if buy_limit is not None and tranche_budget > Decimal("0") and buy_limit > Decimal("0"):
            raw_qty = tranche_budget / buy_limit
            planned_buy_qty = shares(raw_qty, params.allow_fractional_shares)
            if planned_buy_qty > Decimal("0"):
                planned_buy_order_value = money(planned_buy_qty * buy_limit)

        if (
            buy_limit is not None
            and close <= buy_limit
            and tranche_budget > Decimal("0")
            and close > Decimal("0")
        ):
            exec_budget = min(tranche_budget, cash) if params.cash_limited_buy else tranche_budget
            if params.spread_buy_step is None:
                share_qty = shares(exec_budget / close, params.allow_fractional_shares)
            else:
                # Only the LOC orders actually placed can fill: the base order at the
                # limit plus every lower step whose price the close reached.
                share_qty = shares(exec_budget / buy_limit, params.allow_fractional_shares)
                if share_qty > Decimal("0"):
                    ref_price = buy_limit
                    if params.enable_netting:
                        ref_price = netting_floor_price(lots, buy_limit, share_qty) or buy_limit
                    share_qty += spread_fill_qty(
                        exec_budget,
                        ref_price,
                        close,
                        params.spread_buy_step,
                        params.allow_fractional_shares,
                    )
            trade_value = money(share_qty * close)
            # The broker wants the commission in cash too (charged at the day's end, below).
            if share_qty > Decimal("0") and trade_value + buy_fee(trade_value, cap.fee_pct) <= cash:
                    cash = money(cash - trade_value)
                    tp = money(close * (ONE + to_decimal(m.tp_pct) / HUNDRED))
                    sl = None
                    if m.stop_loss_pct is not None and m.stop_loss_pct > 0:
                        stop_loss_factor = ONE - to_decimal(m.stop_loss_pct) / HUNDRED
                        if stop_loss_factor > Decimal("0"):
                            sl = money(close * stop_loss_factor)
                    mode_label = "공세" if mode == "offense" else "안전"
                    trade_entry = {
                        "거래ID": len(trades) + 1,
                        "매수일자": d.strftime("%Y-%m-%d"),
                        "매수모드": mode_label,
                        "매수조건(%)": round(m.buy_cond_pct, 2),
                        "매수주문가": money_to_float(buy_limit) if buy_limit is not None else None,
                        "매수체결가": money_to_float(close),
                        "매수수량": shares_to_float(share_qty, params.allow_fractional_shares),
                        "매수금액": money_to_float(trade_value),
                        "매수수수료": 0.0,
                        "TP목표가": money_to_float(tp),
                        "SL목표가": money_to_float(sl) if sl is not None else None,
                        "최대보유일": int(m.max_hold_days),
                        "수익률(%)": None,
                        "매도일자": None,
                        "매도평균": None,
                        "매도수량": 0,
                        "매도금액": None,
                        "매도수수료": None,
                        "보유기간(일)": None,
                        "실현손익": None,
                        "청산사유": None,
                        "상태": "보유중",
                        "_buy_timestamp": d,
                    }
                    trades.append(trade_entry)
                    new_lot = {
                        'qty': share_qty,
                        'fill': close,
                        'tp': tp,
                        'sl': sl,
                        'days': 0,
                        'buy_date': d,
                        'trade_idx': len(trades) - 1,
                        'max_hold': int(m.max_hold_days),
                        'buy_idx': i,
                        'fee': Decimal("0"),
                    }
                    lots.append(new_lot)
                    buy_trade_id = trade_entry["거래ID"]
                    buy_qty_executed = share_qty
                    buy_amt_value = trade_value

        # LOC Sell (TP or timeout)
        realized_today = Decimal("0")
        remaining = []
        sell_qty_total = Decimal("0")
        sell_amt_total = Decimal("0")
        sell_trade_ids: list[int] = []
        sold: list[tuple[dict, Decimal]] = []
        for lot in lots:
            sell_now = False
            sell_reason = None
            if lot.get('sl') is not None and close <= lot['sl']:
                sell_now = True
                sell_reason = "SL"
            elif close >= lot['tp']:
                sell_now = True
                sell_reason = "TP"
            elif lot['days'] + 1 >= lot['max_hold']:
                sell_now = True
                sell_reason = "MOC"

            if sell_now:
                proceeds = money(Decimal(lot['qty']) * close)
                cash = money(cash + proceeds)
                trade_entry = trades[lot['trade_idx']]
                hold_days = int((i - lot['buy_idx']) + 1)
                trade_entry.update({
                    "매도일자": d.strftime("%Y-%m-%d"),
                    "매도평균": money_to_float(close),
                    "매도수량": shares_to_float(lot['qty'], params.allow_fractional_shares),
                    "매도금액": money_to_float(proceeds),
                    "보유기간(일)": hold_days,
                    "청산사유": sell_reason,
                    "상태": "완료",
                })
                sold.append((lot, proceeds))
                sell_qty_total = sell_qty_total + lot['qty']
                sell_amt_total = money(sell_amt_total + proceeds)
                sell_trade_ids.append(trade_entry["거래ID"])
            else:
                lot['days'] += 1
                remaining.append(lot)
        lots = remaining

        # Costs on what the broker actually fills: the net shares when netting offsets them.
        net_buy_qty, net_buy_amt, net_sell_qty, net_sell_amt = net_fills(
            buy_qty_executed, buy_amt_value, sell_qty_total, sell_amt_total, close, params.enable_netting,
        )
        day_buy_fee = buy_fee(net_buy_amt, cap.fee_pct)
        day_sell_fee = sell_fee(net_sell_amt, cap.fee_pct, cap.sec_fee_pct)
        fees_today = money(day_buy_fee + day_sell_fee)
        if fees_today > Decimal("0"):
            cash = money(cash - fees_today)
        if new_lot is not None:
            # One buy a day: the whole buy-side cost belongs to this lot, realized when it sells.
            new_lot['fee'] = day_buy_fee
            trades[new_lot['trade_idx']]["매수수수료"] = money_to_float(day_buy_fee)

        # Split the sell-side cost over the lots sold today by proceeds; the last takes the remainder.
        sell_fee_left = day_sell_fee
        for n, (lot, proceeds) in enumerate(sold):
            if n == len(sold) - 1:
                lot_sell_fee = sell_fee_left
            else:
                lot_sell_fee = money(day_sell_fee * proceeds / sell_amt_total) if sell_amt_total > 0 else Decimal("0")
                sell_fee_left = money(sell_fee_left - lot_sell_fee)
            cost_basis = money(money(Decimal(lot['qty']) * lot['fill']) + lot['fee'])
            pnl = money(proceeds - cost_basis - lot_sell_fee)
            realized_today = money(realized_today + pnl)
            pnl_pct = None
            if cost_basis > Decimal("0"):
                pnl_pct = round(float((pnl / cost_basis) * Decimal("100")), 2)
            trades[lot['trade_idx']].update({
                "매도수수료": money_to_float(lot_sell_fee),
                "실현손익": money_to_float(pnl),
                "수익률(%)": pnl_pct,
            })

        realized_cumulative = money(realized_cumulative + realized_today)

        if sell_qty_total > Decimal("0"):
            tranche_base_cash = cash

        # Mark-to-close (for equity curve)
        position_qty = sum(l['qty'] for l in lots)
        position_val = money(Decimal(position_qty) * close)
        equity = money(cash + position_val)
        tp_avg_open = None
        if position_qty > 0:
            weighted_tp = sum(Decimal(l['qty']) * l['tp'] for l in lots)
            tp_avg_open = money(weighted_tp / Decimal(position_qty))
        equity_curve.append(float(equity))
        eq_dates.append(d)

        buy_summary = "매수 없음"
        if planned_buy_qty > Decimal("0") and buy_limit is not None:
            buy_price = money_to_float(buy_limit)
            buy_budget = money_to_float(planned_buy_order_value)
            qty_display = shares_text(planned_buy_qty, params.allow_fractional_shares)
            buy_summary = f"매수 {qty_display}주 @ {buy_price:.2f} (예산 ${buy_budget:,.2f})"

        sell_summary = "TP대기 없음"
        if lots:
            tp_groups: dict[Decimal, Decimal] = {}
            for lot in lots:
                tp_price = money(lot['tp'])
                tp_groups[tp_price] = tp_groups.get(tp_price, Decimal("0")) + lot['qty']
            sell_entries = [
                f"{shares_text(qty, params.allow_fractional_shares)}주 @ {money_to_float(tp):.2f}"
                for tp, qty in sorted(tp_groups.items(), key=lambda item: float(item[0]))
            ]
            sell_summary = "TP대기 " + ", ".join(sell_entries)

        order_summary = f"{buy_summary} | {sell_summary}" if buy_summary or sell_summary else "예약 없음"

        if float(equity) > peak_equity:
            peak_equity = float(equity)
        drawdown_pct = 0.0
        if peak_equity > 0:
            drawdown_pct = round(((float(equity) / peak_equity) - 1) * 100, 2)

        cumulative_return = 0.0
        if principal != Decimal("0"):
            cumulative_return = round(float((realized_cumulative / principal) * Decimal("100")), 2)

        raw_buy_qty = buy_qty_executed
        raw_buy_amt = buy_amt_value
        raw_sell_qty = sell_qty_total
        raw_sell_amt = sell_amt_total

        # Netting settles lots and cash gross; only the reported fills and the costs are net
        # (net_buy_qty … net_sell_amt come from net_fills above).
        netting_applied = False
        netting_detail = None

        if params.enable_netting and raw_buy_qty > Decimal("0") and raw_sell_qty > Decimal("0"):
            if min(raw_buy_qty, raw_sell_qty) > Decimal("0"):
                netting_applied = True
                raw_buy_display = shares_text(raw_buy_qty, params.allow_fractional_shares)
                raw_sell_display = shares_text(raw_sell_qty, params.allow_fractional_shares)
                if net_buy_qty > Decimal("0"):
                    net_buy_display = shares_text(net_buy_qty, params.allow_fractional_shares)
                    netting_detail = f"매수 {raw_buy_display}주, 매도 {raw_sell_display}주 → 순매수 {net_buy_display}주"
                elif net_sell_qty > Decimal("0"):
                    net_sell_display = shares_text(net_sell_qty, params.allow_fractional_shares)
                    netting_detail = f"매수 {raw_buy_display}주, 매도 {raw_sell_display}주 → 순매도 {net_sell_display}주"
                else:
                    netting_detail = f"매수 {raw_buy_display}주, 매도 {raw_sell_display}주 → 상쇄"

        net_sell_avg = None
        if net_sell_qty > Decimal("0"):
            net_sell_avg = money_to_float(money(net_sell_amt / net_sell_qty))

        raw_sell_avg = None
        if raw_sell_qty > Decimal("0"):
            raw_sell_avg = money_to_float(money(raw_sell_amt / raw_sell_qty))

        forced_sessions = 0
        if same_day_signal:
            next_mode = mode
        else:
            base_mode = decide_mode(d, base_mode, indicators, params)
            next_mode = base_mode
            if breaker_on:
                if breaker_start is None or d >= breaker_start:
                    breaker_stops += [
                        i for lot, _ in sold
                        if trades[lot['trade_idx']]["청산사유"] == "SL" and trades[lot['trade_idx']]["매수모드"] == "공세"
                    ]
                breaker_stops = [x for x in breaker_stops if x > i - params.sl_breaker_window]
                if len(breaker_stops) >= params.sl_breaker_count:
                    breaker_left = max(breaker_left, params.sl_breaker_days)
                    breaker_stops = []
                forced_sessions = breaker_left
                if breaker_left > 0:
                    next_mode = "defense"
                breaker_left = max(0, breaker_left - 1)

        daily_row = {
            "거래일자": d.strftime("%Y-%m-%d"),
            "모드": "공세" if mode == "offense" else "안전",
            "다음모드": "공세" if next_mode == "offense" else "안전",
            "종가": money_to_float(close),
            "등락률(%)": round(((float(close) / float(prev_close)) - 1) * 100, 2) if i > 0 else 0.0,
            "매수조건(%)": round(m.buy_cond_pct, 2),
            "매수주문가": money_to_float(buy_limit) if buy_limit is not None else None,
            "매수체결가": money_to_float(close) if buy_trade_id else None,
            "매수수량": shares_to_float(net_buy_qty, params.allow_fractional_shares),
            "매수금액": money_to_float(net_buy_amt) if net_buy_qty > Decimal("0") else 0.0,
            "매수거래ID": buy_trade_id,
            "매도평균": net_sell_avg,
            "매도수량": shares_to_float(net_sell_qty, params.allow_fractional_shares),
            "매도금액": money_to_float(net_sell_amt) if net_sell_qty > Decimal("0") else 0.0,
            "매도거래ID목록": ",".join(str(tid) for tid in sell_trade_ids) if sell_trade_ids else None,
            "실현손익": money_to_float(realized_today),
            "수수료": money_to_float(fees_today),
            "입출금": money_to_float(flow_today),
            "현금": money_to_float(cash),
            "보유수량": shares_to_float(position_qty, params.allow_fractional_shares),
            "평가금액": money_to_float(position_val),
            "Equity": money_to_float(equity),
            "누적손익": money_to_float(realized_cumulative),
            "누적수익률(%)": cumulative_return,
            "낙폭(DD%)": drawdown_pct,
            "일일트렌치예산": money_to_float(tranche_budget),
            "트렌치기반현금": money_to_float(tranche_base_cash),
            "TP평균(보유)": money_to_float(tp_avg_open) if tp_avg_open is not None else None,
            "원매수수량": shares_to_float(raw_buy_qty, params.allow_fractional_shares),
            "원매수금액": money_to_float(raw_buy_amt) if raw_buy_qty > Decimal("0") else 0.0,
            "원매도수량": shares_to_float(raw_sell_qty, params.allow_fractional_shares),
            "원매도금액": money_to_float(raw_sell_amt) if raw_sell_qty > Decimal("0") else 0.0,
            "원매도평균": raw_sell_avg,
            "퉁치기적용": netting_applied,
            "퉁치기상세": netting_detail,
            "예약요약": order_summary,
        }
        if breaker_on:
            # Sessions of forced defense from the next one on (0 = the mode signal decides).
            daily_row["안전강제(일)"] = forced_sessions
        daily_rows.append(daily_row)

        prev_close = close
        mode = next_mode

    # Update open trades with current holding period
    last_index = len(dates) - 1
    for lot in lots:
        trade_entry = trades[lot['trade_idx']]
        trade_entry["보유기간(일)"] = int((last_index - lot['buy_idx']) + 1)

    equity_series = pd.Series(equity_curve, index=pd.DatetimeIndex(eq_dates, name='Date'), name='Equity')
    trades_df = pd.DataFrame(trades)
    if not trades_df.empty and "_buy_timestamp" in trades_df.columns:
        trades_df = trades_df.drop(columns=["_buy_timestamp"])
    daily_df = pd.DataFrame(daily_rows)

    return BacktestResult(
        equity=equity_series,
        journal=daily_df,
        trade_log=trades_df,
        cash_end=money_to_float(cash),
        open_positions=len(lots),
    )

# ---------------------- Metrics ----------------------

def compute_buy_and_hold_return(df: pd.DataFrame) -> float | None:
    """Compute buy-and-hold return percentage from a price DataFrame."""
    if df.empty or "Close" not in df.columns:
        return None
    closes = df["Close"]
    if isinstance(closes, pd.DataFrame):
        closes = closes.squeeze("columns")
    closes = closes.dropna()
    if closes.empty:
        return None
    first_val = closes.iloc[0]
    last_val = closes.iloc[-1]
    try:
        first_val = float(first_val)
        last_val = float(last_val)
    except (TypeError, ValueError):
        return None
    if first_val == 0:
        return None
    return ((last_val / first_val) - 1) * 100.0


def compute_equity_return(series: pd.Series) -> float | None:
    """Compute equity return percentage from an equity series."""
    if series.empty:
        return None
    start = float(series.iloc[0])
    end = float(series.iloc[-1])
    if start == 0:
        return None
    return ((end / start) - 1) * 100.0


def compute_trade_metrics(
    trade_log: pd.DataFrame | None,
    initial_cash: float,
) -> dict[str, float | int | None] | None:
    """Compute realized trade metrics from trade log."""
    if trade_log is None or trade_log.empty:
        return None

    closed = trade_log[trade_log["상태"] == "완료"].copy()
    empty_result = {
        "trade_count": 0,
        "moc_count": 0,
        "net_profit": 0.0,
        "avg_hold_days": None,
        "avg_return_pct": None,
        "avg_gain_pct": None,
        "avg_loss_pct": None,
        "avg_gain": None,
        "avg_loss": None,
        "period_return_pct": None,
    }
    if closed.empty:
        return empty_result

    for col in ("실현손익", "보유기간(일)", "수익률(%)"):
        if col in closed.columns:
            closed[col] = pd.to_numeric(closed[col], errors="coerce")

    closed = closed.dropna(subset=["실현손익"])
    if closed.empty:
        return empty_result

    net_profit = float(closed["실현손익"].sum())
    trade_count = int(len(closed))
    moc_count = int((closed["청산사유"] == "MOC").sum()) if "청산사유" in closed.columns else 0
    avg_hold = float(closed["보유기간(일)"].mean()) if "보유기간(일)" in closed.columns else None
    avg_return_pct = None
    if "수익률(%)" in closed.columns and closed["수익률(%)"].notna().any():
        avg_return_pct = float(closed["수익률(%)"].dropna().mean())

    gain_series = closed.loc[closed["실현손익"] > 0, "실현손익"]
    loss_series = closed.loc[closed["실현손익"] < 0, "실현손익"]
    gain_pct_series = pd.Series(dtype=float)
    loss_pct_series = pd.Series(dtype=float)
    if "수익률(%)" in closed.columns:
        pct_series = pd.to_numeric(closed["수익률(%)"], errors="coerce")
        gain_pct_series = pct_series[pct_series > 0]
        loss_pct_series = pct_series[pct_series < 0]

    avg_gain = float(gain_series.mean()) if not gain_series.empty else None
    avg_loss = float(loss_series.mean()) if not loss_series.empty else None
    avg_gain_pct = float(gain_pct_series.mean()) if not gain_pct_series.empty else None
    avg_loss_pct = float(loss_pct_series.mean()) if not loss_pct_series.empty else None

    period_return_pct = None
    if initial_cash > 0:
        period_return_pct = (net_profit / initial_cash) * 100.0

    return {
        "trade_count": trade_count,
        "moc_count": moc_count,
        "net_profit": net_profit,
        "avg_hold_days": avg_hold,
        "avg_return_pct": avg_return_pct,
        "avg_gain_pct": avg_gain_pct,
        "avg_loss_pct": avg_loss_pct,
        "avg_gain": avg_gain,
        "avg_loss": avg_loss,
        "period_return_pct": period_return_pct,
    }


def compute_mode_bands(journal: pd.DataFrame) -> pd.DataFrame:
    """Group consecutive mode periods for chart background coloring."""
    if journal.empty or "모드" not in journal.columns:
        return pd.DataFrame()
    mj = journal[["거래일자", "모드"]].copy()
    mj["거래일자"] = pd.to_datetime(mj["거래일자"])
    mj["grp"] = (mj["모드"] != mj["모드"].shift(1)).cumsum()
    mode_bg = mj.groupby("grp").agg(
        start=("거래일자", "first"),
        end=("거래일자", "last"),
        mode=("모드", "first"),
    ).reset_index(drop=True)
    mode_bg["end"] = mode_bg["end"] + pd.Timedelta(days=1)
    return mode_bg


def max_drawdown(series: pd.Series) -> float:
    cummax = series.cummax()
    dd = (series - cummax) / cummax
    return float(dd.min())

def CAGR(series: pd.Series) -> float:
    if series.empty: return 0.0
    start=float(series.iloc[0]); end=float(series.iloc[-1])
    years=(series.index[-1]-series.index[0]).days/365.25
    if start<=0 or years<=0: return 0.0
    return (end/start)**(1/years)-1

def summarize(equity: pd.Series) -> dict:
    ret = equity.pct_change().dropna()
    vol = float(ret.std() * (252 ** 0.5)) if not ret.empty else 0.0
    sharpe = float((ret.mean() / ret.std()) * (252 ** 0.5)) if ret.std() > 0 else 0.0
    cagr = float(CAGR(equity))
    mdd = float(max_drawdown(equity)) if not equity.empty else 0.0
    calmar = cagr / abs(mdd) if mdd != 0.0 else 0.0
    return {
        "Final Equity": float(equity.iloc[-1]) if not equity.empty else 0.0,
        "CAGR": cagr,
        "Volatility (ann)": vol,
        "Max Drawdown": mdd,
        "Sharpe (rf=0)": sharpe,
        "Calmar Ratio": calmar,
    }
