"""BaoStock: 拉取日K线数据（免费、稳定、无频率限制）"""

import baostock as bs
import pandas as pd

from src.data.db import get_kline_latest_date


def _to_bs_code(ts_code: str) -> str:
    """000001.SZ -> sz.000001"""
    parts = ts_code.split(".")
    if len(parts) != 2:
        return ts_code
    code, market = parts
    return f"{market.lower()}.{code}"


def _query_one(bs_code: str, ts_code: str,
               start_date: str, end_date: str) -> pd.DataFrame:
    """在已登录的会话里查询单只股票K线"""
    rs = bs.query_history_k_data_plus(
        bs_code,
        "date,open,high,low,close,volume,amount",
        start_date=start_date,
        end_date=end_date,
        frequency="d",
        adjustflag="2",
    )
    rows = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=rs.fields)
    df = df.rename(columns={"date": "trade_date"})
    df["ts_code"] = ts_code
    for col in ["open", "high", "low", "close", "volume", "amount"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["trade_date"] = df["trade_date"].str.replace("-", "")
    return df[["ts_code", "trade_date", "open", "high", "low", "close", "volume", "amount"]]


def fetch_kline(ts_code: str, start_date: str = "2024-01-01", end_date: str = "") -> pd.DataFrame:
    """拉取单只股票的日K线（独立登录，适合单次调用）"""
    bs.login()
    try:
        return _query_one(_to_bs_code(ts_code), ts_code, start_date, end_date)
    finally:
        bs.logout()


def fetch_kline_batch(ts_codes: list[str], start_date: str = "2024-01-01",
                      incremental: bool = True, progress_callback=None) -> tuple[pd.DataFrame, list[str]]:
    """批量拉取多只股票K线，全程只登录一次"""
    all_dfs = []
    errors = []
    total = len(ts_codes)

    bs.login()
    try:
        for i, code in enumerate(ts_codes):
            if progress_callback:
                progress_callback(i / total, f"拉取K线: {code} ({i+1}/{total})")
            try:
                if incremental:
                    latest = get_kline_latest_date(code)
                    if latest:
                        s = (pd.Timestamp(latest) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
                    else:
                        s = start_date
                else:
                    s = start_date
                df = _query_one(_to_bs_code(code), code, s, "")
                if not df.empty:
                    all_dfs.append(df)
            except Exception as e:
                errors.append(f"{code}: {e}")
    finally:
        bs.logout()

    result = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()
    return result, errors
