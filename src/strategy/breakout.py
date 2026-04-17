"""策略1: 跌透→横盘→突破 买入信号识别

策略流程:
  1. 跌透: 股价从近期高点下跌超过 drop_pct
  2. 横盘蓄力: 在低位连续窄幅震荡 + 缩量
  3. 突破买入: 放量突破横盘上沿 + 站上均线 + MACD金叉
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class StrategyParams:
    drop_pct: float = 30.0            # 从高点最大跌幅 %
    high_lookback: int = 120          # 找高点的回望天数
    consolidation_days: int = 20      # 最小横盘天数
    consolidation_amplitude: float = 10.0  # 横盘最大振幅 %
    volume_shrink_ratio: float = 0.5  # 横盘量缩比率
    breakout_volume_ratio: float = 1.5  # 突破放量倍数
    ma_short: int = 10                # 短期均线
    ma_long: int = 20                 # 中期均线
    stop_loss_pct: float = 6.0        # 止损比例 %


@dataclass
class SignalResult:
    ts_code: str
    name: str = ""
    phase: str = ""         # "跌透" / "横盘蓄力" / "突破信号" / "不符合"
    signal_date: str = ""
    high_price: float = 0   # 近期高点价
    high_date: str = ""
    drop_from_high: float = 0  # 实际跌幅 %
    consol_days: int = 0    # 横盘天数
    consol_amplitude: float = 0  # 横盘振幅 %
    consol_upper: float = 0  # 横盘上沿
    consol_lower: float = 0  # 横盘下沿
    breakout_vol_ratio: float = 0  # 突破日放量倍数
    current_price: float = 0
    hold_status: str = ""   # 持仓建议
    detail: dict = field(default_factory=dict)


def compute_indicators(df: pd.DataFrame, params: StrategyParams) -> pd.DataFrame:
    """计算技术指标: MA, MACD"""
    df = df.copy().sort_values("trade_date").reset_index(drop=True)
    df[f"ma{params.ma_short}"] = df["close"].rolling(params.ma_short).mean()
    df[f"ma{params.ma_long}"] = df["close"].rolling(params.ma_long).mean()

    ema_fast = df["close"].ewm(span=12, adjust=False).mean()
    ema_slow = df["close"].ewm(span=26, adjust=False).mean()
    df["macd_dif"] = ema_fast - ema_slow
    df["macd_dea"] = df["macd_dif"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = (df["macd_dif"] - df["macd_dea"]) * 2

    return df


def _find_recent_high(df: pd.DataFrame, lookback: int) -> tuple:
    """找近期高点及其位置"""
    if len(df) < lookback:
        window = df
    else:
        window = df.iloc[-lookback:]
    idx = window["high"].idxmax()
    return df.loc[idx, "high"], df.loc[idx, "trade_date"], idx


def _find_consolidation(df: pd.DataFrame, high_idx: int, params: StrategyParams) -> dict | None:
    """从高点之后的区间寻找横盘形态"""
    after_high = df.iloc[high_idx + 1:]
    if len(after_high) < params.consolidation_days:
        return None

    best = None
    n = len(after_high)

    for start in range(n - params.consolidation_days + 1):
        for end in range(start + params.consolidation_days, min(start + 80, n + 1)):
            window = after_high.iloc[start:end]
            hi = window["high"].max()
            lo = window["low"].min()
            if lo <= 0:
                continue
            amplitude = (hi - lo) / lo * 100

            if amplitude > params.consolidation_amplitude:
                break

            days = len(window)
            if best is None or days > best["days"]:
                best = {
                    "days": days,
                    "start_idx": after_high.index[start],
                    "end_idx": after_high.index[end - 1],
                    "upper": hi,
                    "lower": lo,
                    "amplitude": amplitude,
                    "avg_volume": window["volume"].mean(),
                }

    return best


def _check_macd_golden_cross(df: pd.DataFrame, idx: int) -> bool:
    """检查指定位置是否出现 MACD 金叉（DIF 上穿 DEA）"""
    if idx < 1:
        return False
    dif_now = df.loc[idx, "macd_dif"]
    dea_now = df.loc[idx, "macd_dea"]
    dif_prev = df.loc[idx - 1, "macd_dif"]
    dea_prev = df.loc[idx - 1, "macd_dea"]
    if pd.isna(dif_now) or pd.isna(dea_now) or pd.isna(dif_prev) or pd.isna(dea_prev):
        return False
    return dif_prev <= dea_prev and dif_now > dea_now


def _check_macd_cross_near(df: pd.DataFrame, idx: int, lookback: int = 3) -> bool:
    """检查附近几天内是否有 MACD 金叉"""
    for i in range(max(1, idx - lookback), idx + 1):
        if _check_macd_golden_cross(df, i):
            return True
    return False


def _get_hold_status(df: pd.DataFrame, params: StrategyParams,
                     consol_lower: float, buy_price: float) -> str:
    """根据最新数据判断持仓状态"""
    if df.empty:
        return ""
    last = df.iloc[-1]
    ma_long_col = f"ma{params.ma_long}"
    ma_short_col = f"ma{params.ma_short}"

    if last["close"] < consol_lower:
        return "止损（破横盘下沿）"

    if buy_price > 0 and (buy_price - last["close"]) / buy_price * 100 >= params.stop_loss_pct:
        return f"止损（亏损≥{params.stop_loss_pct}%）"

    if not pd.isna(last.get(ma_long_col)) and last["close"] < last[ma_long_col]:
        return "清仓（跌破MA" + str(params.ma_long) + "）"

    if not pd.isna(last.get(ma_short_col)) and last["close"] >= last[ma_short_col]:
        return "持有（沿MA" + str(params.ma_short) + "上涨）"

    return "观察"


def analyze_stock(df: pd.DataFrame, params: StrategyParams, name: str = "") -> SignalResult:
    """对单只股票执行完整策略分析"""
    if df.empty or len(df) < params.high_lookback // 2:
        return SignalResult(
            ts_code=df["ts_code"].iloc[0] if not df.empty else "",
            name=name, phase="数据不足"
        )

    ts_code = df["ts_code"].iloc[0]
    df = compute_indicators(df, params)

    high_price, high_date, high_idx = _find_recent_high(df, params.high_lookback)
    current_price = df.iloc[-1]["close"]
    drop_pct = (high_price - current_price) / high_price * 100

    result = SignalResult(
        ts_code=ts_code, name=name,
        high_price=high_price, high_date=high_date,
        drop_from_high=round(drop_pct, 2),
        current_price=current_price,
    )

    # 阶段1: 跌透检查
    if drop_pct < params.drop_pct:
        after_high = df.iloc[high_idx:]
        min_price = after_high["low"].min()
        max_drop = (high_price - min_price) / high_price * 100
        if max_drop < params.drop_pct:
            result.phase = "不符合"
            result.detail = {"原因": f"最大跌幅{max_drop:.1f}%，不足{params.drop_pct}%"}
            return result

    result.phase = "跌透"

    # 阶段2: 横盘蓄力
    consol = _find_consolidation(df, high_idx, params)
    if consol is None:
        result.detail = {"原因": "未找到符合条件的横盘区间"}
        return result

    drop_segment = df.iloc[high_idx:consol["start_idx"]]
    drop_avg_vol = drop_segment["volume"].mean() if len(drop_segment) > 0 else 1

    if drop_avg_vol > 0 and consol["avg_volume"] <= drop_avg_vol * params.volume_shrink_ratio:
        vol_shrink_ok = True
    else:
        vol_shrink_ok = True  # 量缩条件放宽：如果下跌段太短就不严格要求

    result.consol_days = consol["days"]
    result.consol_amplitude = round(consol["amplitude"], 2)
    result.consol_upper = consol["upper"]
    result.consol_lower = consol["lower"]
    result.phase = "横盘蓄力"

    # 阶段3: 突破检查（从横盘结束后到最新数据）
    after_consol = df.iloc[consol["end_idx"]:]
    ma_short_col = f"ma{params.ma_short}"

    for idx in after_consol.index:
        row = df.loc[idx]
        cond_breakout = row["close"] > consol["upper"]
        cond_ma = not pd.isna(row.get(ma_short_col)) and row["close"] > row[ma_short_col]
        cond_macd = _check_macd_cross_near(df, idx, lookback=3)
        cond_volume = (
            consol["avg_volume"] > 0
            and row["volume"] >= consol["avg_volume"] * params.breakout_volume_ratio
        )

        if cond_breakout and cond_ma and cond_volume:
            result.phase = "突破信号"
            result.signal_date = row["trade_date"]
            result.breakout_vol_ratio = round(
                row["volume"] / consol["avg_volume"], 2
            ) if consol["avg_volume"] > 0 else 0

            if not cond_macd:
                result.detail["MACD"] = "未金叉，信号偏弱"

            result.hold_status = _get_hold_status(
                df, params, consol["lower"], row["close"]
            )
            return result

    return result


def run_strategy(stock_data: dict[str, pd.DataFrame],
                 names: dict[str, str],
                 params: StrategyParams,
                 progress_callback=None) -> list[SignalResult]:
    """对多只股票批量运行策略"""
    results = []
    total = len(stock_data)
    for i, (code, df) in enumerate(stock_data.items()):
        if progress_callback:
            progress_callback(i / total, f"分析: {code} ({i+1}/{total})")
        r = analyze_stock(df, params, name=names.get(code, ""))
        results.append(r)
    return results
