"""AKShare: 拉取东财概念板块成分股，构建 AI 产业链股票池"""

import time
import akshare as ak
import pandas as pd

from src.config import CHAIN_CONCEPT_MAP


def fetch_concept_stocks(concept_name: str) -> pd.DataFrame:
    """拉取单个概念板块的成分股列表"""
    try:
        df_board = ak.stock_board_concept_name_em()
        matched = df_board[df_board["板块名称"].str.contains(concept_name, na=False)]
        if matched.empty:
            return pd.DataFrame()
        board_name = matched.iloc[0]["板块名称"]
        df = ak.stock_board_concept_cons_em(symbol=board_name)
        df = df.rename(columns={"代码": "ts_code", "名称": "name"})
        df["ts_code"] = df["ts_code"].apply(_normalize_code)
        return df[["ts_code", "name"]]
    except Exception as e:
        print(f"[AKShare] 拉取概念 '{concept_name}' 失败: {e}")
        return pd.DataFrame()


def fetch_ai_chain_pool() -> pd.DataFrame:
    """遍历产业链配置，批量拉取所有概念板块成分股，返回带 chain_level/sector 的完整池"""
    all_rows = []
    seen_codes = {}

    for level, sectors in CHAIN_CONCEPT_MAP.items():
        for sector, keywords in sectors.items():
            for kw in keywords:
                print(f"[AKShare] 拉取概念板块: {kw} ({sector})")
                df = fetch_concept_stocks(kw)
                if df.empty:
                    continue
                for _, row in df.iterrows():
                    code = row["ts_code"]
                    if code not in seen_codes:
                        seen_codes[code] = {
                            "ts_code": code,
                            "name": row["name"],
                            "chain_level": level,
                            "sector": sector,
                            "source": "auto",
                        }
                    else:
                        existing = seen_codes[code]
                        if sector not in existing["sector"]:
                            existing["sector"] += f",{sector}"
                time.sleep(0.5)

    if seen_codes:
        all_rows = list(seen_codes.values())
    return pd.DataFrame(all_rows)


def _normalize_code(code: str) -> str:
    """将纯数字代码转为带后缀格式: 000001 -> 000001.SZ"""
    code = str(code).strip()
    if "." in code:
        return code
    if code.startswith("6"):
        return f"{code}.SH"
    elif code.startswith(("0", "3")):
        return f"{code}.SZ"
    elif code.startswith(("8", "4")):
        return f"{code}.BJ"
    return f"{code}.SZ"
