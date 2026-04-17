"""财报扩展指标（Tushare Pro 多接口）

字段：净利润/同比、ROE/ROA/净利率、经营现金流、负债率、流动比率
拉一次缓存到 financial_extra 表，后续不再重复请求
"""

from __future__ import annotations

import pandas as pd

from src.data.db import get_financial_extra, save_financial_extra
from src.data.fetcher_tushare import _get_api


def get_or_fetch_financial_extra(ts_code: str, force: bool = False, limit: int = 8) -> pd.DataFrame:
    """读本地缓存；本地为空或 force=True 时从 Tushare 拉取"""
    if not force:
        df = get_financial_extra(ts_code, limit=limit)
        if not df.empty:
            return df
    df = fetch_financial_extra_tushare(ts_code)
    if not df.empty:
        save_financial_extra(df)
    return df.head(limit) if not df.empty else df


def fetch_financial_extra_tushare(ts_code: str) -> pd.DataFrame:
    """拉取多接口财务指标，合并到统一 schema"""
    api = _get_api()

    try:
        df_ind = api.fina_indicator(
            ts_code=ts_code,
            fields=(
                "ts_code,end_date,roe,roa,netprofit_margin,"
                "netprofit_yoy,dt_netprofit_yoy,debt_to_assets,current_ratio"
            ),
        )
    except Exception as e:
        print(f"[Tushare] fina_indicator 失败 {ts_code}: {e}")
        df_ind = pd.DataFrame()

    try:
        df_inc = api.income(
            ts_code=ts_code,
            fields="ts_code,end_date,n_income_attr_p",
        )
    except Exception as e:
        print(f"[Tushare] income 失败 {ts_code}: {e}")
        df_inc = pd.DataFrame()

    try:
        df_cf = api.cashflow(
            ts_code=ts_code,
            fields="ts_code,end_date,n_cashflow_act",
        )
    except Exception as e:
        print(f"[Tushare] cashflow 失败 {ts_code}: {e}")
        df_cf = pd.DataFrame()

    if df_ind.empty and df_inc.empty:
        return pd.DataFrame()

    base = df_ind if not df_ind.empty else df_inc
    base = base[["ts_code", "end_date"]].drop_duplicates()
    if not df_ind.empty:
        base = base.merge(df_ind, on=["ts_code", "end_date"], how="left")
    if not df_inc.empty:
        base = base.merge(df_inc, on=["ts_code", "end_date"], how="left")
    if not df_cf.empty:
        base = base.merge(df_cf, on=["ts_code", "end_date"], how="left")

    rows = []
    for _, r in base.iterrows():
        np_ = r.get("n_income_attr_p")
        cf = r.get("n_cashflow_act")
        ratio = None
        if pd.notna(np_) and np_ and pd.notna(cf):
            ratio = round(float(cf) / float(np_), 2)
        rows.append({
            "ts_code": r["ts_code"],
            "report_date": r["end_date"],
            "net_profit": _f(np_),
            "netprofit_yoy": _f(r.get("netprofit_yoy")),
            "dt_netprofit_yoy": _f(r.get("dt_netprofit_yoy")),
            "roe": _f(r.get("roe")),
            "roa": _f(r.get("roa")),
            "netprofit_margin": _f(r.get("netprofit_margin")),
            "op_cashflow": _f(cf),
            "cf_to_np_ratio": ratio,
            "debt_to_assets": _f(r.get("debt_to_assets")),
            "current_ratio": _f(r.get("current_ratio")),
        })

    df = pd.DataFrame(rows).dropna(subset=["report_date"])
    df = df.sort_values("report_date", ascending=False)
    return df


def _f(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    try:
        return float(v)
    except (ValueError, TypeError):
        return None
