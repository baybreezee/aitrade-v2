"""Tushare: 拉取财务数据（营收、毛利率、研发费用率）"""

import pandas as pd
import tushare as ts

from src.config import TUSHARE_TOKEN, TUSHARE_URL


def _get_api():
    if not TUSHARE_TOKEN:
        raise ValueError(
            "未设置 TUSHARE_TOKEN。请在 .env 文件中配置。\n"
            "注册地址: https://tushare.pro/register"
        )
    pro = ts.pro_api(TUSHARE_TOKEN)
    if TUSHARE_URL:
        pro._DataApi__http_url = TUSHARE_URL
    return pro


def fetch_income(ts_code: str, period: str = "") -> pd.DataFrame:
    """拉取利润表数据"""
    api = _get_api()
    params = {"ts_code": ts_code}
    if period:
        params["period"] = period
    df = api.income(**params, fields="ts_code,end_date,revenue,operate_cost,rd_expense")
    if df.empty:
        return df
    df = df.sort_values("end_date", ascending=False)
    return df


def fetch_financial_for_stock(ts_code: str) -> pd.DataFrame:
    """拉取单只股票的核心财务指标，计算毛利率和研发费用率"""
    try:
        api = _get_api()

        df_income = api.income(
            ts_code=ts_code,
            fields="ts_code,end_date,revenue,operate_cost,rd_expense"
        )
        if df_income.empty:
            return pd.DataFrame()

        df_growth = api.fina_indicator(
            ts_code=ts_code,
            fields="ts_code,end_date,or_yoy"  # 营收同比增速
        )

        df = df_income.sort_values("end_date", ascending=False).head(4)

        result_rows = []
        for _, row in df.iterrows():
            revenue = row.get("revenue", 0) or 0
            cost = row.get("operate_cost", 0) or 0
            rd = row.get("rd_expense", 0) or 0

            gross_margin = ((revenue - cost) / revenue * 100) if revenue > 0 else None
            rd_ratio = (rd / revenue * 100) if revenue > 0 else None

            revenue_yoy = None
            if not df_growth.empty:
                match = df_growth[df_growth["end_date"] == row["end_date"]]
                if not match.empty:
                    revenue_yoy = match.iloc[0].get("or_yoy")

            result_rows.append({
                "ts_code": ts_code,
                "report_date": row["end_date"],
                "revenue": revenue,
                "revenue_yoy": revenue_yoy,
                "gross_margin": round(gross_margin, 2) if gross_margin is not None else None,
                "rd_expense": rd,
                "rd_ratio": round(rd_ratio, 2) if rd_ratio is not None else None,
            })

        return pd.DataFrame(result_rows)
    except Exception as e:
        print(f"[Tushare] {ts_code} 财务数据拉取失败: {e}")
        return pd.DataFrame()


def fetch_financial_batch(ts_codes: list[str], progress_callback=None) -> pd.DataFrame:
    """批量拉取财务数据"""
    if not TUSHARE_TOKEN:
        raise ValueError(
            "未设置 TUSHARE_TOKEN。请设置环境变量后重启：\n"
            "$env:TUSHARE_TOKEN=\"你的token\"\n"
            "注册地址: https://tushare.pro/register"
        )
    all_dfs = []
    total = len(ts_codes)
    for i, code in enumerate(ts_codes):
        if progress_callback:
            progress_callback(i / total, f"拉取财务: {code} ({i+1}/{total})")
        df = fetch_financial_for_stock(code)
        if not df.empty:
            all_dfs.append(df)
    return pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()
