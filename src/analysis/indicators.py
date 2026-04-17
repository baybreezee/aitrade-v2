"""技术指标计算（重写版，修复中式 KDJ / 完善量价/形态）

不依赖 ta 库。所有指标用 pandas+numpy 实现，确保和主流炒股软件口径一致。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ── 通用工具：中式 SMA（递归式）─────────────────────────

def _sma_cn(series: pd.Series, n: int, m: int = 1) -> pd.Series:
    """中国股市标准 SMA：Y_t = (m*X_t + (n-m)*Y_{t-1}) / n

    KDJ / RSI 等指标在国内炒股软件普遍采用此口径，与普通 SMA 不同。
    """
    series = series.fillna(0).astype(float)
    out = np.zeros(len(series))
    out[0] = series.iloc[0]
    for i in range(1, len(series)):
        out[i] = (m * series.iloc[i] + (n - m) * out[i - 1]) / n
    return pd.Series(out, index=series.index)


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


# ── 入口：一次性算所有指标 ────────────────────────────

def calculate_all_indicators(df: pd.DataFrame) -> dict:
    """输入：含 open/high/low/close/volume 列的 K 线 DataFrame（按日期升序）

    Returns: 各类指标字典
    """
    if df is None or df.empty:
        return {"错误": "无K线数据"}

    df = df.copy().reset_index(drop=True)

    return {
        "趋势指标": _trend(df),
        "震荡指标": _oscillators(df),
        "通道与波动": _channel(df),
        "量能指标": _volume(df),
        "K线形态": _patterns(df),
    }


# ── 趋势：MA / EMA / MACD / 均线排列 ──────────────────

def _trend(df: pd.DataFrame) -> dict:
    close = df["close"].astype(float)
    n = len(close)

    def _ma(p):
        return round(close.rolling(p).mean().iloc[-1], 2) if n >= p else None

    ma5 = _ma(5)
    ma10 = _ma(10)
    ma20 = _ma(20)
    ma60 = _ma(60)
    ma120 = _ma(120)

    ema12 = _ema(close, 12)
    ema26 = _ema(close, 26)
    dif = ema12 - ema26
    dea = _ema(dif, 9)
    macd_hist = (dif - dea) * 2

    if n >= 2:
        prev_dif, cur_dif = dif.iloc[-2], dif.iloc[-1]
        prev_dea, cur_dea = dea.iloc[-2], dea.iloc[-1]
        if prev_dif <= prev_dea and cur_dif > cur_dea:
            macd_status = "金叉"
        elif prev_dif >= prev_dea and cur_dif < cur_dea:
            macd_status = "死叉"
        elif cur_dif > cur_dea:
            macd_status = "多头运行"
        else:
            macd_status = "空头运行"
    else:
        macd_status = "数据不足"

    mas = [v for v in [ma5, ma10, ma20, ma60, ma120] if v is not None]
    if len(mas) >= 2 and all(mas[i] >= mas[i + 1] for i in range(len(mas) - 1)):
        align = "多头排列"
    elif len(mas) >= 2 and all(mas[i] <= mas[i + 1] for i in range(len(mas) - 1)):
        align = "空头排列"
    else:
        align = "交缠"

    return {
        "MA5": ma5 if ma5 is not None else "数据不足",
        "MA10": ma10 if ma10 is not None else "数据不足",
        "MA20": ma20 if ma20 is not None else "数据不足",
        "MA60": ma60 if ma60 is not None else "数据不足",
        "MA120": ma120 if ma120 is not None else "数据不足",
        "MACD_DIF": round(dif.iloc[-1], 4),
        "MACD_DEA": round(dea.iloc[-1], 4),
        "MACD柱": round(macd_hist.iloc[-1], 4),
        "MACD状态": macd_status,
        "均线排列": align,
    }


# ── 震荡：RSI(中式) / KDJ(中式) / WR / CCI ────────────

def _rsi_cn(close: pd.Series, n: int) -> float:
    """国内通用 RSI（基于中式 SMA 平滑），与常见炒股软件一致"""
    if len(close) < n + 1:
        return float("nan")
    diff = close.diff()
    up = diff.clip(lower=0)
    down = -diff.clip(upper=0)
    up_avg = _sma_cn(up.fillna(0), n)
    down_avg = _sma_cn(down.fillna(0), n)
    rs = up_avg / down_avg.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    return rsi.iloc[-1]


def _oscillators(df: pd.DataFrame) -> dict:
    close, high, low = df["close"], df["high"], df["low"]
    n = len(df)

    rsi6 = _rsi_cn(close, 6)
    rsi14 = _rsi_cn(close, 14)

    if n >= 9:
        low_n = low.rolling(9).min()
        high_n = high.rolling(9).max()
        rsv = (close - low_n) / (high_n - low_n).replace(0, np.nan) * 100
        rsv = rsv.fillna(50)
        k = _sma_cn(rsv, 3)
        d = _sma_cn(k, 3)
        j = 3 * k - 2 * d
        kdj_k, kdj_d, kdj_j = k.iloc[-1], d.iloc[-1], j.iloc[-1]
    else:
        kdj_k = kdj_d = kdj_j = float("nan")

    if n >= 14:
        hh = high.rolling(14).max()
        ll = low.rolling(14).min()
        wr = (hh - close) / (hh - ll).replace(0, np.nan) * (-100)
        wr_val = wr.iloc[-1]
    else:
        wr_val = float("nan")

    if n >= 14:
        tp = (high + low + close) / 3
        ma_tp = tp.rolling(14).mean()
        md = tp.rolling(14).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=False)
        cci = (tp - ma_tp) / (0.015 * md.replace(0, np.nan))
        cci_val = cci.iloc[-1]
    else:
        cci_val = float("nan")

    def _rsi_status(v):
        if pd.isna(v):
            return "数据不足"
        if v > 80:
            return "严重超买"
        if v > 70:
            return "超买"
        if v < 20:
            return "严重超卖"
        if v < 30:
            return "超卖"
        return "中性"

    def _kdj_signal():
        if any(pd.isna(x) for x in [kdj_k, kdj_d]) or n < 10:
            return "数据不足"
        prev_k, prev_d = k.iloc[-2], d.iloc[-2]
        if prev_k <= prev_d and kdj_k > kdj_d and kdj_k < 30:
            return "低位金叉"
        if prev_k <= prev_d and kdj_k > kdj_d:
            return "金叉"
        if prev_k >= prev_d and kdj_k < kdj_d and kdj_k > 70:
            return "高位死叉"
        if prev_k >= prev_d and kdj_k < kdj_d:
            return "死叉"
        if kdj_j > 100:
            return "超买"
        if kdj_j < 0:
            return "超卖"
        return "震荡"

    return {
        "RSI6": _round(rsi6),
        "RSI14": _round(rsi14),
        "RSI状态": _rsi_status(rsi14),
        "KDJ_K": _round(kdj_k),
        "KDJ_D": _round(kdj_d),
        "KDJ_J": _round(kdj_j),
        "KDJ信号": _kdj_signal(),
        "WR14": _round(wr_val),
        "CCI14": _round(cci_val),
    }


# ── 通道：BOLL / ATR ──────────────────────────────────

def _channel(df: pd.DataFrame) -> dict:
    close, high, low = df["close"], df["high"], df["low"]
    n = len(df)

    if n >= 20:
        mid = close.rolling(20).mean()
        std = close.rolling(20).std(ddof=0)
        upper = mid + 2 * std
        lower = mid - 2 * std
        u, m, l = upper.iloc[-1], mid.iloc[-1], lower.iloc[-1]
        width = round((u - l) / m * 100, 2) if m else 0

        cur = close.iloc[-1]
        if cur > u:
            pos = "突破上轨（超强）"
        elif cur > m:
            pos = "中轨上方（偏强）"
        elif cur > l:
            pos = "中轨下方（偏弱）"
        else:
            pos = "跌破下轨（超弱）"
    else:
        u = m = l = width = pos = "数据不足"

    if n >= 14:
        prev_close = close.shift(1)
        tr = pd.concat([
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ], axis=1).max(axis=1)
        atr = _sma_cn(tr.fillna(0), 14).iloc[-1]
        atr_pct = round(atr / close.iloc[-1] * 100, 2) if close.iloc[-1] else 0
    else:
        atr = "数据不足"
        atr_pct = "数据不足"

    return {
        "BOLL上轨": _round(u, 2),
        "BOLL中轨": _round(m, 2),
        "BOLL下轨": _round(l, 2),
        "BOLL带宽": width,
        "BOLL位置": pos,
        "ATR14": _round(atr, 2),
        "ATR占比%": atr_pct,
    }


# ── 量能：VOL_MA / OBV趋势 / 量比 / 量价关系 ──────────

def _volume(df: pd.DataFrame) -> dict:
    close, volume = df["close"], df["volume"]
    n = len(df)
    cur_vol = volume.iloc[-1]

    vol_ma5 = volume.rolling(5).mean().iloc[-1] if n >= 5 else None
    vol_ma10 = volume.rolling(10).mean().iloc[-1] if n >= 10 else None

    if n >= 2:
        sign = np.sign(close.diff().fillna(0))
        obv = (sign * volume).cumsum()
        if n >= 20:
            recent = obv.iloc[-20:]
            x = np.arange(len(recent))
            slope = np.polyfit(x, recent.values, 1)[0]
            obv_trend = "上升趋势" if slope > 0 else ("下降趋势" if slope < 0 else "走平")
        else:
            obv_trend = "上升" if obv.iloc[-1] > obv.iloc[0] else "下降"
    else:
        obv_trend = "数据不足"

    vol_ratio = round(cur_vol / vol_ma5, 2) if vol_ma5 and vol_ma5 > 0 else 0

    if n >= 2:
        price_change = close.iloc[-1] - close.iloc[-2]
        vol_change = cur_vol - volume.iloc[-2]
        if price_change > 0 and vol_change > 0:
            vp = "放量上涨（强势）"
        elif price_change > 0 and vol_change <= 0:
            vp = "缩量上涨（动能不足）"
        elif price_change < 0 and vol_change > 0:
            vp = "放量下跌（恐慌抛售）"
        elif price_change < 0 and vol_change <= 0:
            vp = "缩量下跌（卖压减弱）"
        else:
            vp = "平盘"
    else:
        vp = "数据不足"

    return {
        "今日成交量": int(cur_vol) if pd.notna(cur_vol) else 0,
        "5日均量": int(vol_ma5) if vol_ma5 else "数据不足",
        "10日均量": int(vol_ma10) if vol_ma10 else "数据不足",
        "量比(vs5日)": vol_ratio,
        "OBV趋势": obv_trend,
        "量价关系": vp,
    }


# ── K线形态识别 ───────────────────────────────────────

def _patterns(df: pd.DataFrame) -> dict:
    """识别近期常见 K 线形态"""
    patterns = []
    n = len(df)
    if n < 1:
        return {"识别形态": ["数据不足"]}

    last = df.iloc[-1]
    o, h, l, c = last["open"], last["high"], last["low"], last["close"]
    body = abs(c - o)
    upper = h - max(c, o)
    lower = min(c, o) - l
    rng = h - l

    if rng == 0:
        patterns.append("一字板")
    elif body / rng < 0.1:
        patterns.append("十字星（多空平衡）")
    elif lower > body * 2 and upper < body * 0.5:
        patterns.append("锤子线（潜在见底）" if c >= o else "上吊线（潜在见顶）")
    elif upper > body * 2 and lower < body * 0.5:
        patterns.append("射击之星（潜在见顶）")

    if n >= 2:
        prev = df.iloc[-2]
        po, pc = prev["open"], prev["close"]
        prev_body = abs(pc - po)
        if pc < po and c > o and c > po and o < pc and body > prev_body:
            patterns.append("看涨吞没")
        elif pc > po and c < o and c < po and o > pc and body > prev_body:
            patterns.append("看跌吞没")

    if n >= 20:
        recent = df["close"].iloc[-20:]
        full_range = recent.max() - recent.min()
        last5_range = recent.iloc[-5:].max() - recent.iloc[-5:].min()
        if full_range > 0 and last5_range / full_range < 0.3:
            patterns.append("收敛三角（蓄力中）")

    if n >= 5:
        last5_close = df["close"].iloc[-5:]
        last5_high = df["high"].iloc[-5:]
        if (last5_close > last5_close.shift(1)).sum() >= 4:
            patterns.append("连续上攻")
        if last5_high.iloc[-1] >= last5_high.max() and \
                df["close"].iloc[-1] > df["close"].iloc[-20:].max() * 0.99:
            patterns.append("创近期新高")

    if not patterns:
        patterns.append("无明显特征形态")

    return {"识别形态": patterns}


# ── 工具 ──────────────────────────────────────────────

def _round(v, ndigits: int = 2):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "数据不足"
    try:
        return round(float(v), ndigits)
    except (TypeError, ValueError):
        return v
