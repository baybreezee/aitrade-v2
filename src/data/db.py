"""SQLite 数据库操作层"""

import sqlite3
from contextlib import contextmanager
from typing import Optional

import pandas as pd

from src.config import DB_PATH


def _ensure_dir():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)


@contextmanager
def get_conn():
    _ensure_dir()
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("PRAGMA journal_mode=WAL")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


# ── 建表 ──────────────────────────────────────────────

def init_db():
    with get_conn() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS stock_pool (
            ts_code     TEXT PRIMARY KEY,
            name        TEXT,
            chain_level TEXT,
            sector      TEXT,
            source      TEXT DEFAULT 'auto',
            created_at  TEXT DEFAULT (datetime('now','localtime'))
        );

        CREATE TABLE IF NOT EXISTS financial (
            ts_code         TEXT,
            report_date     TEXT,
            revenue         REAL,
            revenue_yoy     REAL,
            gross_margin    REAL,
            rd_expense      REAL,
            rd_ratio        REAL,
            PRIMARY KEY (ts_code, report_date)
        );

        CREATE TABLE IF NOT EXISTS daily_kline (
            ts_code     TEXT,
            trade_date  TEXT,
            open        REAL,
            high        REAL,
            low         REAL,
            close       REAL,
            volume      REAL,
            amount      REAL,
            PRIMARY KEY (ts_code, trade_date)
        );

        CREATE TABLE IF NOT EXISTS client_tags (
            ts_code     TEXT,
            client_name TEXT,
            PRIMARY KEY (ts_code, client_name)
        );

        CREATE TABLE IF NOT EXISTS financial_extra (
            ts_code           TEXT,
            report_date       TEXT,
            net_profit        REAL,
            netprofit_yoy     REAL,
            dt_netprofit_yoy  REAL,
            roe               REAL,
            roa               REAL,
            netprofit_margin  REAL,
            op_cashflow       REAL,
            cf_to_np_ratio    REAL,
            debt_to_assets    REAL,
            current_ratio     REAL,
            PRIMARY KEY (ts_code, report_date)
        );

        CREATE TABLE IF NOT EXISTS external_cache (
            cache_key   TEXT PRIMARY KEY,
            payload     TEXT,
            expire_at   TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_kline_code ON daily_kline(ts_code);
        CREATE INDEX IF NOT EXISTS idx_financial_code ON financial(ts_code);
        CREATE INDEX IF NOT EXISTS idx_finextra_code ON financial_extra(ts_code);
        """)


# ── stock_pool CRUD ───────────────────────────────────

def upsert_stock_pool(df: pd.DataFrame):
    """批量写入/更新股票池。df 需包含: ts_code, name, chain_level, sector, source"""
    with get_conn() as conn:
        for _, row in df.iterrows():
            conn.execute(
                """INSERT INTO stock_pool(ts_code, name, chain_level, sector, source)
                   VALUES(?,?,?,?,?)
                   ON CONFLICT(ts_code) DO UPDATE SET
                     name=excluded.name,
                     chain_level=excluded.chain_level,
                     sector=excluded.sector,
                     source=excluded.source""",
                (row["ts_code"], row["name"], row["chain_level"],
                 row["sector"], row.get("source", "auto")),
            )


def get_stock_pool() -> pd.DataFrame:
    with get_conn() as conn:
        return pd.read_sql("SELECT * FROM stock_pool ORDER BY chain_level, sector", conn)


def remove_from_pool(ts_code: str):
    with get_conn() as conn:
        conn.execute("DELETE FROM stock_pool WHERE ts_code=?", (ts_code,))


def add_manual_stock(ts_code: str, name: str, chain_level: str, sector: str):
    with get_conn() as conn:
        conn.execute(
            """INSERT INTO stock_pool(ts_code, name, chain_level, sector, source)
               VALUES(?,?,?,?,?)
               ON CONFLICT(ts_code) DO UPDATE SET
                 name=excluded.name, chain_level=excluded.chain_level,
                 sector=excluded.sector, source='manual'""",
            (ts_code, name, chain_level, sector, "manual"),
        )


# ── daily_kline CRUD ──────────────────────────────────

def upsert_kline(df: pd.DataFrame):
    """df 需包含: ts_code, trade_date, open, high, low, close, volume, amount"""
    if df.empty:
        return
    with get_conn() as conn:
        df.to_sql("daily_kline", conn, if_exists="append", index=False, chunksize=100)


def save_kline(df: pd.DataFrame):
    """先删旧数据再写入，避免主键冲突。分批写入防止 SQL 变量溢出"""
    if df.empty:
        return
    with get_conn() as conn:
        for code in df["ts_code"].unique():
            code_df = df[df["ts_code"] == code]
            min_date = code_df["trade_date"].min()
            conn.execute(
                "DELETE FROM daily_kline WHERE ts_code=? AND trade_date>=?",
                (code, min_date),
            )
        df.to_sql("daily_kline", conn, if_exists="append", index=False, chunksize=100)


def get_kline(ts_code: str, start_date: str = "", end_date: str = "") -> pd.DataFrame:
    sql = "SELECT * FROM daily_kline WHERE ts_code=?"
    params: list = [ts_code]
    if start_date:
        sql += " AND trade_date>=?"
        params.append(start_date)
    if end_date:
        sql += " AND trade_date<=?"
        params.append(end_date)
    sql += " ORDER BY trade_date"
    with get_conn() as conn:
        return pd.read_sql(sql, conn, params=params)


def get_kline_latest_date(ts_code: str) -> Optional[str]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT MAX(trade_date) FROM daily_kline WHERE ts_code=?", (ts_code,)
        ).fetchone()
        return row[0] if row and row[0] else None


# ── financial CRUD ────────────────────────────────────

def save_financial(df: pd.DataFrame):
    if df.empty:
        return
    with get_conn() as conn:
        for _, row in df.iterrows():
            conn.execute(
                """INSERT INTO financial(ts_code, report_date, revenue, revenue_yoy,
                   gross_margin, rd_expense, rd_ratio)
                   VALUES(?,?,?,?,?,?,?)
                   ON CONFLICT(ts_code, report_date) DO UPDATE SET
                     revenue=excluded.revenue, revenue_yoy=excluded.revenue_yoy,
                     gross_margin=excluded.gross_margin, rd_expense=excluded.rd_expense,
                     rd_ratio=excluded.rd_ratio""",
                (row["ts_code"], row["report_date"], row.get("revenue"),
                 row.get("revenue_yoy"), row.get("gross_margin"),
                 row.get("rd_expense"), row.get("rd_ratio")),
            )


def get_financial_latest(ts_codes: Optional[list] = None) -> pd.DataFrame:
    """获取每只股票最新一期财务数据"""
    sql = """
    SELECT f.* FROM financial f
    INNER JOIN (
        SELECT ts_code, MAX(report_date) as max_date
        FROM financial GROUP BY ts_code
    ) t ON f.ts_code=t.ts_code AND f.report_date=t.max_date
    """
    params = []
    if ts_codes:
        placeholders = ",".join("?" * len(ts_codes))
        sql += f" WHERE f.ts_code IN ({placeholders})"
        params = ts_codes
    with get_conn() as conn:
        return pd.read_sql(sql, conn, params=params)


# ── client_tags CRUD ──────────────────────────────────

def save_client_tag(ts_code: str, client_name: str):
    with get_conn() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO client_tags VALUES(?,?)",
            (ts_code, client_name),
        )


def remove_client_tag(ts_code: str, client_name: str):
    with get_conn() as conn:
        conn.execute(
            "DELETE FROM client_tags WHERE ts_code=? AND client_name=?",
            (ts_code, client_name),
        )


def get_client_tags() -> pd.DataFrame:
    with get_conn() as conn:
        return pd.read_sql("SELECT * FROM client_tags", conn)


def get_tags_for_stock(ts_code: str) -> list[str]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT client_name FROM client_tags WHERE ts_code=?", (ts_code,)
        ).fetchall()
        return [r[0] for r in rows]


# ── financial_extra CRUD ──────────────────────────────

FIN_EXTRA_COLS = [
    "ts_code", "report_date", "net_profit", "netprofit_yoy", "dt_netprofit_yoy",
    "roe", "roa", "netprofit_margin", "op_cashflow", "cf_to_np_ratio",
    "debt_to_assets", "current_ratio",
]


def save_financial_extra(df: pd.DataFrame):
    if df.empty:
        return
    with get_conn() as conn:
        for _, row in df.iterrows():
            conn.execute(
                f"""INSERT INTO financial_extra({','.join(FIN_EXTRA_COLS)})
                    VALUES({','.join('?' * len(FIN_EXTRA_COLS))})
                    ON CONFLICT(ts_code, report_date) DO UPDATE SET
                      net_profit=excluded.net_profit,
                      netprofit_yoy=excluded.netprofit_yoy,
                      dt_netprofit_yoy=excluded.dt_netprofit_yoy,
                      roe=excluded.roe, roa=excluded.roa,
                      netprofit_margin=excluded.netprofit_margin,
                      op_cashflow=excluded.op_cashflow,
                      cf_to_np_ratio=excluded.cf_to_np_ratio,
                      debt_to_assets=excluded.debt_to_assets,
                      current_ratio=excluded.current_ratio""",
                tuple(row.get(c) for c in FIN_EXTRA_COLS),
            )


def get_financial_extra(ts_code: str, limit: int = 8) -> pd.DataFrame:
    """获取单只股票最近 N 期的财报扩展指标"""
    with get_conn() as conn:
        return pd.read_sql(
            "SELECT * FROM financial_extra WHERE ts_code=? "
            "ORDER BY report_date DESC LIMIT ?",
            conn, params=[ts_code, limit],
        )


# ── external_cache CRUD ───────────────────────────────

def cache_get(cache_key: str) -> Optional[str]:
    """读取未过期的缓存，返回 payload（JSON 字符串），过期或不存在返回 None"""
    from datetime import datetime
    with get_conn() as conn:
        row = conn.execute(
            "SELECT payload, expire_at FROM external_cache WHERE cache_key=?",
            (cache_key,),
        ).fetchone()
        if not row:
            return None
        payload, expire_at = row
        if expire_at and datetime.fromisoformat(expire_at) < datetime.now():
            return None
        return payload


def cache_set(cache_key: str, payload: str, ttl_seconds: int):
    from datetime import datetime, timedelta
    expire_at = (datetime.now() + timedelta(seconds=ttl_seconds)).isoformat()
    with get_conn() as conn:
        conn.execute(
            """INSERT INTO external_cache(cache_key, payload, expire_at)
               VALUES(?,?,?)
               ON CONFLICT(cache_key) DO UPDATE SET
                 payload=excluded.payload, expire_at=excluded.expire_at""",
            (cache_key, payload, expire_at),
        )
