"""AI 行业选股器 - Streamlit 主应用"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.data.db import (
    init_db, get_stock_pool, upsert_stock_pool, remove_from_pool,
    add_manual_stock, save_kline, get_kline, save_financial,
    get_financial_latest, save_client_tag, remove_client_tag,
    get_client_tags,
)
from src.data.fetcher_akshare import fetch_ai_chain_pool
from src.data.fetcher_baostock import fetch_kline_batch
from src.data.fetcher_tushare import fetch_financial_batch
from src.strategy.breakout import StrategyParams, run_strategy, compute_indicators
from src.config import CHAIN_LEVEL_CN, CHAIN_CONCEPT_MAP, CLIENT_TAGS_PRESET

from src.analysis.realtime import fetch_quote_from_local
from src.analysis.indicators import calculate_all_indicators
from src.analysis.key_levels import calculate_key_levels
from src.analysis.stop_levels import calculate_stop_levels
from src.analysis.financial_extra import get_or_fetch_financial_extra
from src.analysis.capital_flow import fetch_capital_flow
from src.analysis.valuation import fetch_valuation
from src.llm.client import chat_completion
from src.llm.prompts import SYSTEM_PROMPT, build_prompt
from src.llm.parser import parse_response

# ── 页面配置 ──────────────────────────────────────────

st.set_page_config(page_title="AI 选股器", page_icon="📊", layout="wide")
init_db()


# ── 工具函数 ──────────────────────────────────────────

def color_value(val, threshold, higher_is_good=True):
    """返回带颜色的格式化字符串标记"""
    if pd.isna(val):
        return "—"
    if higher_is_good:
        color = "green" if val >= threshold else "red"
    else:
        color = "red" if val >= threshold else "green"
    return f":{color}[{val:.1f}%]"


def get_all_sectors():
    sectors = []
    for level_sectors in CHAIN_CONCEPT_MAP.values():
        sectors.extend(level_sectors.keys())
    return sorted(set(sectors))


def _fmt_num(v, ndigits=2):
    if v is None:
        return "—"
    try:
        if pd.isna(v):
            return "—"
    except (TypeError, ValueError):
        pass
    try:
        return f"{float(v):,.{ndigits}f}"
    except (TypeError, ValueError):
        return str(v)


def _fmt_yi(v):
    """金额按万/亿格式化"""
    if v is None or pd.isna(v):
        return "—"
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "—"
    if abs(v) >= 1e8:
        return f"{v/1e8:.2f} 亿"
    if abs(v) >= 1e4:
        return f"{v/1e4:.2f} 万"
    return f"{v:.2f}"


def _render_ai_card(ai: dict):
    """AI 综合分析卡片渲染：突出操作建议 + 交易方案 + 看多看空 + 综合分析"""
    trend = ai.get("trend", "—")
    action = ai.get("action", "—")
    confidence = int(ai.get("confidence", 0) or 0)
    pos = int(ai.get("position_pct", 0) or 0)

    action_style = {
        "强烈买入": ("#dc2626", "#fee2e2", "📈🔥"),
        "买入":     ("#ef4444", "#fef2f2", "📈"),
        "持有":     ("#f59e0b", "#fef3c7", "⏸️"),
        "观望":     ("#6b7280", "#f3f4f6", "👀"),
        "卖出":     ("#10b981", "#ecfdf5", "📉"),
        "强烈卖出": ("#059669", "#d1fae5", "📉🔥"),
    }
    fg, bg, ico = action_style.get(action, ("#6b7280", "#f3f4f6", "🤖"))
    trend_emoji = {"看多": "📈", "看空": "📉", "震荡": "↔️"}.get(trend, "")

    # ── 操作建议大卡片（醒目色块） ──
    st.markdown(
        f"""
        <div style="background:{bg};border-left:6px solid {fg};border-radius:8px;
                    padding:18px 22px;margin:10px 0 18px 0;">
            <div style="display:flex;align-items:center;gap:24px;flex-wrap:wrap;">
                <div style="font-size:28px;font-weight:700;color:{fg};">
                    {ico} {action}
                </div>
                <div style="color:#374151;font-size:15px;">
                    {trend_emoji} 趋势：<b>{trend}</b> &nbsp;·&nbsp;
                    置信度：<b>{confidence}/10</b> &nbsp;·&nbsp;
                    建议仓位：<b>{pos}%</b> &nbsp;·&nbsp;
                    持仓周期：<b>{ai.get("time_horizon", "—")}</b>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── 交易方案 ──
    entry_txt = str(ai.get("entry_price", "—") or "—")
    sl_txt = str(ai.get("stop_loss", "—") or "—")
    tp_txt = str(ai.get("take_profit", "—") or "—")
    rr_txt = str(ai.get("risk_reward_ratio", "—") or "—")

    def _box(title, value, color):
        return f"""
        <div style="background:#fff;border:1px solid #e5e7eb;border-radius:8px;
                    padding:14px 18px;height:100%;">
            <div style="color:#6b7280;font-size:13px;margin-bottom:6px;">{title}</div>
            <div style="color:{color};font-size:16px;font-weight:600;
                        line-height:1.5;word-break:break-all;">{value}</div>
        </div>
        """

    c1, c2, c3, c4 = st.columns([3, 2, 2, 1])
    with c1:
        st.markdown(_box("🟢 建议入场", entry_txt, "#1f2937"), unsafe_allow_html=True)
    with c2:
        st.markdown(_box("🛑 止损", sl_txt, "#dc2626"), unsafe_allow_html=True)
    with c3:
        st.markdown(_box("🎯 止盈", tp_txt, "#16a34a"), unsafe_allow_html=True)
    with c4:
        st.markdown(_box("⚖️ 盈亏比", rr_txt, "#7c3aed"), unsafe_allow_html=True)

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    # ── 看多 / 看空 ──
    bull_col, bear_col = st.columns(2)
    bull_factors = ai.get("bull_factors", []) or []
    bear_factors = ai.get("bear_factors", []) or []
    with bull_col:
        bull_html = "<br>".join([f"✅ {f}" for f in bull_factors]) or "—"
        st.markdown(
            f"""<div style="background:#fef2f2;border-left:4px solid #ef4444;
                  border-radius:6px;padding:14px 18px;">
                  <div style="font-weight:600;color:#991b1b;margin-bottom:8px;">📈 看多因素</div>
                  <div style="color:#374151;line-height:1.8;">{bull_html}</div>
                </div>""",
            unsafe_allow_html=True,
        )
    with bear_col:
        bear_html = "<br>".join([f"⚠️ {f}" for f in bear_factors]) or "—"
        st.markdown(
            f"""<div style="background:#ecfdf5;border-left:4px solid #10b981;
                  border-radius:6px;padding:14px 18px;">
                  <div style="font-weight:600;color:#065f46;margin-bottom:8px;">📉 看空因素</div>
                  <div style="color:#374151;line-height:1.8;">{bear_html}</div>
                </div>""",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    # ── 综合分析 + 风险提示 ──
    rc1, rc2 = st.columns(2)
    with rc1:
        st.markdown("**📝 综合分析**")
        st.info(ai.get("reasoning", "") or "—")
    with rc2:
        st.markdown("**⚠️ 风险提示**")
        st.warning(ai.get("risk_warning", "") or "—")

    if ai.get("disclaimer"):
        st.caption(ai["disclaimer"])


def _build_tab4_kline_chart(
    df_k, params, signal=None, key_levels=None, stop_data=None, name="",
    show_levels=True, show_stop=True, recent_days=180,
):
    """Tab4 增强版K线图。
    设计要点：
    - x 轴 type=category，避免节假日跳空导致 Candlestick 渲染失败
    - 只画最近 recent_days 根 K 线，避免 hline 把价格区间拉得过大压扁 K 线
    - 关键价位限制为「最近 1 个支撑 + 1 个压力」，避免标签互相挤压
    - 用 Scatter 平线模拟 hline，严格限制只在 row=1，且只画在 K 线 y 轴范围内
    - 红涨绿跌（A 股配色）
    """
    df_k = compute_indicators(df_k.copy(), params)
    df_k["trade_date"] = pd.to_datetime(df_k["trade_date"])
    df_k = df_k.sort_values("trade_date").reset_index(drop=True)
    if recent_days and len(df_k) > recent_days:
        df_k = df_k.tail(recent_days).reset_index(drop=True)

    x_axis = df_k["trade_date"].dt.strftime("%Y-%m-%d").tolist()

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        vertical_spacing=0.04, row_heights=[0.6, 0.18, 0.22],
        subplot_titles=("K线 + 均线 + 关键价位", "成交量", "MACD"),
    )

    fig.add_trace(go.Candlestick(
        x=x_axis, open=df_k["open"], high=df_k["high"],
        low=df_k["low"], close=df_k["close"], name="K线",
        increasing_line_color="#ef4444", decreasing_line_color="#10b981",
        increasing_fillcolor="#ef4444", decreasing_fillcolor="#10b981",
    ), row=1, col=1)

    for period, color in [(5, "#fbbf24"), (10, "#f97316"), (20, "#3b82f6"), (60, "#a855f7")]:
        col = f"ma{period}"
        if col in df_k.columns and df_k[col].notna().any():
            ma_series = df_k[col]
        elif len(df_k) >= period:
            ma_series = df_k["close"].rolling(period).mean()
        else:
            continue
        fig.add_trace(go.Scatter(
            x=x_axis, y=ma_series, name=f"MA{period}",
            line=dict(width=1.2, color=color), opacity=0.85,
        ), row=1, col=1)

    price_min = float(df_k["low"].min())
    price_max = float(df_k["high"].max())
    price_pad = (price_max - price_min) * 0.08
    y_floor, y_ceil = price_min - price_pad, price_max + price_pad

    def _safe_hline(y, color, label, dash="dot"):
        if y is None or pd.isna(y):
            return
        if not (y_floor <= y <= y_ceil):
            return
        fig.add_trace(go.Scatter(
            x=x_axis, y=[y] * len(x_axis), mode="lines",
            line=dict(color=color, width=1, dash=dash),
            name=label, showlegend=True, hoverinfo="name+y",
        ), row=1, col=1)

    if signal and getattr(signal, "consol_upper", 0) > 0:
        _safe_hline(signal.consol_upper, "#a855f7", "横盘上沿", dash="dash")
        _safe_hline(signal.consol_lower, "#a855f7", "横盘下沿", dash="dash")

    if show_levels and key_levels:
        sup_list = key_levels.get("支撑位", [])
        res_list = key_levels.get("压力位", [])
        if sup_list:
            s = sup_list[0]
            _safe_hline(s["价格"], "#10b981", f"支撑·{s['类型']} ¥{s['价格']}")
        if res_list:
            r = res_list[0]
            _safe_hline(r["价格"], "#ef4444", f"压力·{r['类型']} ¥{r['价格']}")

    if show_stop and stop_data and "建议止损区间" in stop_data:
        try:
            sl_low = float(str(stop_data["建议止损区间"]).split("~")[0].strip())
            _safe_hline(sl_low, "#dc2626", f"止损 ¥{sl_low:.2f}", dash="dashdot")
        except (ValueError, IndexError):
            pass
        try:
            tp_str = str(stop_data.get("建议止盈区间", "")).split("~")[-1].strip()
            tp_high = float(tp_str)
            _safe_hline(tp_high, "#16a34a", f"止盈 ¥{tp_high:.2f}", dash="dashdot")
        except (ValueError, IndexError):
            pass

    if signal and getattr(signal, "signal_date", None):
        try:
            sig_str = pd.to_datetime(signal.signal_date).strftime("%Y-%m-%d")
            if sig_str in x_axis:
                idx = x_axis.index(sig_str)
                low_val = float(df_k["low"].iloc[idx])
                fig.add_trace(go.Scatter(
                    x=[sig_str], y=[low_val * 0.97],
                    mode="markers+text",
                    marker=dict(size=18, color="#16a34a", symbol="triangle-up",
                                line=dict(color="white", width=1.5)),
                    text=["突破"], textposition="bottom center",
                    textfont=dict(color="#16a34a", size=11),
                    name="突破信号", showlegend=False,
                ), row=1, col=1)
        except (ValueError, KeyError, IndexError):
            pass

    vol_colors = ["#ef4444" if c >= o else "#10b981"
                  for c, o in zip(df_k["close"], df_k["open"])]
    fig.add_trace(go.Bar(
        x=x_axis, y=df_k["volume"],
        marker_color=vol_colors, name="成交量", showlegend=False,
    ), row=2, col=1)

    if "macd_hist" in df_k.columns:
        macd_colors = ["#ef4444" if v >= 0 else "#10b981"
                       for v in df_k["macd_hist"].fillna(0)]
        fig.add_trace(go.Bar(
            x=x_axis, y=df_k["macd_hist"],
            marker_color=macd_colors, name="MACD柱", showlegend=False,
        ), row=3, col=1)
        fig.add_trace(go.Scatter(
            x=x_axis, y=df_k["macd_dif"],
            name="DIF", line=dict(width=1, color="#f97316"),
        ), row=3, col=1)
        fig.add_trace(go.Scatter(
            x=x_axis, y=df_k["macd_dea"],
            name="DEA", line=dict(width=1, color="#3b82f6"),
        ), row=3, col=1)

    fig.update_layout(
        height=720, xaxis_rangeslider_visible=False,
        title=f"{name} · 增强K线图（最近 {len(df_k)} 个交易日）",
        template="plotly_white",
        margin=dict(t=70, l=10, r=10, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="center", x=0.5, font=dict(size=10)),
        hovermode="x unified",
    )
    fig.update_yaxes(range=[y_floor, y_ceil], row=1, col=1)
    fig.update_xaxes(type="category", showticklabels=False, row=1, col=1)
    fig.update_xaxes(type="category", showticklabels=False, row=2, col=1)
    fig.update_xaxes(type="category", row=3, col=1, nticks=8, tickangle=-30)
    return fig


# ── 侧边栏 ───────────────────────────────────────────

with st.sidebar:
    st.title("📊 AI 选股器")
    st.caption("AI 算力产业链选股工具")
    st.divider()

    pool = get_stock_pool()
    st.metric("股票池数量", len(pool))

    if st.button("🔄 更新概念板块股票池", width="stretch"):
        with st.spinner("正在从东财拉取概念板块成分股…"):
            df_pool = fetch_ai_chain_pool()
            if not df_pool.empty:
                upsert_stock_pool(df_pool)
                st.success(f"拉取完成，共 {len(df_pool)} 只股票")
                st.rerun()
            else:
                st.error("拉取失败，请检查网络")

    st.subheader("📈 更新K线数据")
    pool = get_stock_pool()
    if not pool.empty:
        all_sectors_sidebar = sorted(
            pool["sector"].str.split(",").explode().dropna().unique().tolist()
        )
        data_sectors = st.multiselect(
            "选择要拉取的赛道",
            options=all_sectors_sidebar,
            default=[],
            placeholder="不选=全部拉取",
            key="data_sectors",
        )
        if data_sectors:
            data_pool = pool[
                pool["sector"].apply(
                    lambda s: any(sec in s for sec in data_sectors) if pd.notna(s) else False
                )
            ]
        else:
            data_pool = pool

        max_stocks = st.number_input(
            "最多拉取数量（0=不限）", min_value=0, value=0, step=5, key="data_max",
        )
        if max_stocks > 0:
            data_pool = data_pool.head(max_stocks)
        st.caption(f"将拉取 {len(data_pool)} 只股票")

    if st.button("开始拉取K线", width="stretch"):
        if pool.empty:
            st.warning("请先更新股票池")
        else:
            codes = data_pool["ts_code"].tolist()
            progress = st.progress(0, text="准备中…")
            df_kline, kline_errors = fetch_kline_batch(
                codes, incremental=True,
                progress_callback=lambda p, t: progress.progress(p, text=t)
            )
            progress.empty()
            if not df_kline.empty:
                save_kline(df_kline)
                st.success(f"K线更新完成，共 {len(codes)} 只，新增 {len(df_kline)} 条记录")
            else:
                st.info("K线数据已是最新，无需更新")
            if kline_errors:
                with st.expander(f"⚠️ {len(kline_errors)} 只股票拉取失败（点击查看）"):
                    for err in kline_errors:
                        st.text(err)

    if st.button("💰 更新财务数据", width="stretch"):
        if pool.empty:
            st.warning("请先更新股票池")
        else:
            codes = data_pool["ts_code"].tolist()
            try:
                progress = st.progress(0, text="准备中…")
                df_fin = fetch_financial_batch(
                    codes,
                    progress_callback=lambda p, t: progress.progress(p, text=t)
                )
                progress.empty()
                if not df_fin.empty:
                    save_financial(df_fin)
                    st.success(f"财务数据更新完成，{len(df_fin)} 条记录")
                else:
                    st.warning("未获取到财务数据")
            except ValueError as e:
                st.error(str(e))

    st.divider()
    st.caption("数据源: BaoStock(K线) / Tushare(财务) / AKShare(板块)")

# ── 主区域 Tab ────────────────────────────────────────


def _render_flow_breadcrumb():
    """顶部 4 步流程面包屑：实时显示每个阶段的就绪状态 + 数量"""
    pool_n = len(get_stock_pool())
    filtered_n = len(st.session_state.get("filtered_codes", []) or [])
    results = st.session_state.get("strategy_results", []) or []
    signal_n = sum(1 for r in results if r.phase == "突破信号")
    consol_n = sum(1 for r in results if r.phase == "横盘蓄力")
    target_n = 1 if st.session_state.get("tab4_target") else 0

    steps = [
        ("1", "🏦 股票池", f"{pool_n} 只", pool_n > 0,
         "请到「🏦 股票池」拉取概念板块" if pool_n == 0 else None),
        ("2", "📋 指标筛选", f"{filtered_n} 只通过" if filtered_n else "未筛选", filtered_n > 0,
         "到「📋 指标筛选」点击筛选" if filtered_n == 0 else None),
        ("3", "🎯 策略信号", f"{signal_n} 突破 / {consol_n} 蓄力" if results else "未运行", len(results) > 0,
         "到「🎯 策略信号」运行策略" if not results else None),
        ("4", "🔬 个股分析", f"已锁定 {st.session_state.get('tab4_target', '')}" if target_n else "未选择",
         target_n > 0,
         "到「🔬 个股分析」选股" if not target_n else None),
    ]

    cols = st.columns(len(steps))
    for i, (idx, name, sub, done, hint) in enumerate(steps):
        bg = "#ecfdf5" if done else "#f9fafb"
        border = "#10b981" if done else "#d1d5db"
        circle_bg = "#10b981" if done else "#9ca3af"
        check = "✓" if done else idx
        sub_color = "#065f46" if done else "#6b7280"
        cols[i].markdown(
            f"""
            <div style="background:{bg};border:1px solid {border};border-radius:8px;
                        padding:10px 14px;height:72px;display:flex;align-items:center;gap:10px;">
                <div style="background:{circle_bg};color:white;width:28px;height:28px;
                            border-radius:50%;display:flex;align-items:center;justify-content:center;
                            font-weight:700;flex-shrink:0;">{check}</div>
                <div style="overflow:hidden;">
                    <div style="font-size:14px;font-weight:600;color:#1f2937;
                                white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{name}</div>
                    <div style="font-size:12px;color:{sub_color};
                                white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{sub}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


_render_flow_breadcrumb()

tab1, tab2, tab3, tab4 = st.tabs(["🏦 股票池", "📋 指标筛选", "🎯 策略信号", "🔬 个股分析"])

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Tab1: 股票池
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

with tab1:
    st.header("AI 产业链股票池")

    pool = get_stock_pool()

    if pool.empty:
        st.info("股票池为空，请点击左侧「更新概念板块股票池」按钮拉取数据。")
    else:
        # 筛选器
        col_f1, col_f2 = st.columns(2)
        with col_f1:
            levels = st.multiselect(
                "产业链层级",
                options=list(CHAIN_LEVEL_CN.keys()),
                format_func=lambda x: CHAIN_LEVEL_CN.get(x, x),
                default=list(CHAIN_LEVEL_CN.keys()),
            )
        with col_f2:
            all_sectors = pool["sector"].str.split(",").explode().unique().tolist()
            sectors = st.multiselect("细分赛道", options=sorted(all_sectors), default=sorted(all_sectors))

        filtered = pool[pool["chain_level"].isin(levels)]
        if sectors:
            filtered = filtered[
                filtered["sector"].apply(
                    lambda s: any(sec in s for sec in sectors) if pd.notna(s) else False
                )
            ]

        filtered_display = filtered.copy()
        filtered_display["chain_level"] = filtered_display["chain_level"].map(CHAIN_LEVEL_CN)
        filtered_display = filtered_display.rename(columns={
            "ts_code": "代码", "name": "名称", "chain_level": "层级",
            "sector": "赛道", "source": "来源",
        })

        st.dataframe(
            filtered_display[["代码", "名称", "层级", "赛道", "来源"]],
            width="stretch",
            hide_index=True,
        )
        st.caption(f"共 {len(filtered)} 只股票")

        # 手动添加
        st.subheader("手动管理")
        col_a1, col_a2, col_a3, col_a4, col_a5 = st.columns([2, 2, 1.5, 1.5, 1])
        with col_a1:
            new_code = st.text_input("股票代码", placeholder="如 000001.SZ")
        with col_a2:
            new_name = st.text_input("股票名称", placeholder="如 平安银行")
        with col_a3:
            new_level = st.selectbox("层级", list(CHAIN_LEVEL_CN.keys()),
                                     format_func=lambda x: CHAIN_LEVEL_CN[x])
        with col_a4:
            new_sector = st.text_input("赛道", placeholder="如 光模块")
        with col_a5:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("➕ 添加"):
                if new_code and new_name:
                    add_manual_stock(new_code, new_name, new_level, new_sector)
                    st.success(f"已添加 {new_name}")
                    st.rerun()

        # 删除
        del_code = st.selectbox(
            "移除股票",
            options=[""] + pool["ts_code"].tolist(),
            format_func=lambda x: f"{x} - {pool[pool['ts_code']==x]['name'].values[0]}" if x else "选择要移除的股票",
        )
        if del_code and st.button("🗑️ 确认移除"):
            remove_from_pool(del_code)
            st.success(f"已移除 {del_code}")
            st.rerun()

        if not pool.empty:
            st.divider()
            st.success(
                f"✅ 当前股票池 {len(pool)} 只 — **下一步**：点击上方「📋 指标筛选」Tab，"
                "用财务指标过滤出值得关注的标的"
            )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Tab2: 指标筛选
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

with tab2:
    st.header("财务指标筛选")

    pool = get_stock_pool()
    if pool.empty:
        st.info("请先更新股票池。")
    else:
        # 指标开关
        st.subheader("筛选条件")
        col_t1, col_t2, col_t3, col_t4 = st.columns(4)

        with col_t1:
            use_revenue = st.toggle("营收增速", value=True)
            revenue_threshold = st.slider(
                "营收增速 ≥", 0, 100, 30, format="%d%%",
                disabled=not use_revenue
            ) if use_revenue else 30

        with col_t2:
            use_margin = st.toggle("毛利率", value=True)
            margin_threshold = st.slider(
                "毛利率 ≥", 0, 80, 25, format="%d%%",
                disabled=not use_margin
            ) if use_margin else 25

        with col_t3:
            use_rd = st.toggle("研发费用率", value=True)
            rd_threshold = st.slider(
                "研发费用率 ≥", 0, 30, 0, format="%d%%",
                disabled=not use_rd
            ) if use_rd else 0

        with col_t4:
            use_client = st.toggle("客户绑定", value=False)
            client_filter = st.multiselect(
                "客户标签",
                options=CLIENT_TAGS_PRESET,
                disabled=not use_client
            ) if use_client else []

        # 获取财务数据
        codes = pool["ts_code"].tolist()
        fin = get_financial_latest(codes)
        tags_df = get_client_tags()

        if fin.empty:
            st.warning("暂无财务数据，请点击左侧「更新财务数据」按钮。")
        else:
            merged = pool.merge(fin, on="ts_code", how="left")

            if not tags_df.empty:
                tags_agg = tags_df.groupby("ts_code")["client_name"].apply(
                    lambda x: ", ".join(x)
                ).reset_index()
                tags_agg.columns = ["ts_code", "客户标签"]
                merged = merged.merge(tags_agg, on="ts_code", how="left")
            else:
                merged["客户标签"] = ""

            # 应用筛选
            result = merged.copy()
            if use_revenue:
                result = result[result["revenue_yoy"].fillna(0) >= revenue_threshold]
            if use_margin:
                result = result[result["gross_margin"].fillna(0) >= margin_threshold]
            if use_rd:
                result = result[result["rd_ratio"].fillna(0) >= rd_threshold]
            if use_client and client_filter:
                result = result[
                    result["客户标签"].fillna("").apply(
                        lambda t: any(c in t for c in client_filter)
                    )
                ]

            # 显示结果
            display_cols = ["ts_code", "name", "sector"]
            col_rename = {"ts_code": "代码", "name": "名称", "sector": "赛道"}

            if use_revenue:
                display_cols.append("revenue_yoy")
                col_rename["revenue_yoy"] = "营收增速%"
            if use_margin:
                display_cols.append("gross_margin")
                col_rename["gross_margin"] = "毛利率%"
            if use_rd:
                display_cols.append("rd_ratio")
                col_rename["rd_ratio"] = "研发费用率%"
            if use_client:
                display_cols.append("客户标签")

            display = result[display_cols].rename(columns=col_rename)
            st.dataframe(display, width="stretch", hide_index=True)
            st.caption(f"筛选结果: {len(result)} / {len(merged)} 只股票")

            st.session_state["filtered_codes"] = result["ts_code"].tolist()

        # 客户标签管理
        st.divider()
        st.subheader("客户标签管理")
        col_tag1, col_tag2, col_tag3 = st.columns([2, 2, 1])
        with col_tag1:
            tag_code = st.selectbox(
                "股票",
                options=pool["ts_code"].tolist(),
                format_func=lambda x: f"{x} {pool[pool['ts_code']==x]['name'].values[0]}",
                key="tag_stock",
            )
        with col_tag2:
            tag_name = st.selectbox("客户", options=CLIENT_TAGS_PRESET, key="tag_client")
        with col_tag3:
            st.markdown("<br>", unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                if st.button("➕", key="add_tag"):
                    save_client_tag(tag_code, tag_name)
                    st.success(f"已添加标签")
                    st.rerun()
            with c2:
                if st.button("➖", key="del_tag"):
                    remove_client_tag(tag_code, tag_name)
                    st.info(f"已移除标签")
                    st.rerun()

        if not tags_df.empty:
            st.dataframe(
                tags_df.rename(columns={"ts_code": "代码", "client_name": "客户"}),
                width="stretch", hide_index=True,
            )

        filtered_n = len(st.session_state.get("filtered_codes", []) or [])
        if filtered_n > 0:
            st.divider()
            st.success(
                f"✅ 已筛选出 **{filtered_n} 只**符合条件的股票 — **下一步**：点击「🎯 策略信号」Tab，"
                "在筛选池上运行突破策略"
            )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Tab3: 策略信号
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

with tab3:
    st.header("策略1: 跌透→横盘→突破")

    pool = get_stock_pool()
    if pool.empty:
        st.info("请先更新股票池。")
    else:
        filtered_codes = st.session_state.get("filtered_codes", [])
        use_filtered = st.toggle(
            f"仅使用筛选池（{len(filtered_codes)} 只）",
            value=False,
            disabled=len(filtered_codes) == 0,
            help="开启后只对「指标筛选」Tab 中符合条件的股票运行策略",
        )
        if use_filtered and filtered_codes:
            strategy_pool = pool[pool["ts_code"].isin(filtered_codes)]
            st.caption(f"🎯 策略范围：筛选池 {len(strategy_pool)} 只股票")
        else:
            strategy_pool = pool
            st.caption(f"📦 策略范围：全部股票池 {len(strategy_pool)} 只股票")
        # 策略参数
        with st.expander("⚙️ 策略参数调节", expanded=False):
            pc1, pc2, pc3, pc4 = st.columns(4)
            with pc1:
                p_drop = st.slider("从高点跌幅 ≥", 15, 50, 30, format="%d%%")
                p_lookback = st.slider("回望天数", 30, 365, 120)
            with pc2:
                p_consol_days = st.slider("最小横盘天数", 10, 60, 20)
                p_consol_amp = st.slider("横盘最大振幅", 5, 20, 10, format="%d%%")
            with pc3:
                p_vol_shrink = st.slider("量缩比率", 0.2, 0.8, 0.5)
                p_breakout_vol = st.slider("突破放量倍数", 1.2, 3.0, 1.5)
            with pc4:
                p_ma_short = st.selectbox("短期均线", [5, 10, 20], index=1)
                p_ma_long = st.selectbox("中期均线", [10, 20, 30], index=1)

        params = StrategyParams(
            drop_pct=p_drop, high_lookback=p_lookback,
            consolidation_days=p_consol_days, consolidation_amplitude=p_consol_amp,
            volume_shrink_ratio=p_vol_shrink, breakout_volume_ratio=p_breakout_vol,
            ma_short=p_ma_short, ma_long=p_ma_long,
        )

        if st.button("🚀 运行策略", type="primary", width="stretch"):
            codes = strategy_pool["ts_code"].tolist()
            names = dict(zip(strategy_pool["ts_code"], strategy_pool["name"]))

            stock_data = {}
            progress = st.progress(0, text="加载K线数据…")
            for i, code in enumerate(codes):
                progress.progress(i / len(codes), text=f"加载K线: {code}")
                df = get_kline(code)
                if not df.empty:
                    stock_data[code] = df
            progress.empty()

            if not stock_data:
                st.warning("无K线数据，请先更新K线。")
            else:
                progress = st.progress(0, text="运行策略分析…")
                results = run_strategy(
                    stock_data, names, params,
                    progress_callback=lambda p, t: progress.progress(p, text=t)
                )
                progress.empty()

                st.session_state["strategy_results"] = results

        # 展示结果
        if "strategy_results" in st.session_state:
            results = st.session_state["strategy_results"]

            # 按阶段分组
            phase_order = {"突破信号": 0, "横盘蓄力": 1, "跌透": 2, "不符合": 3, "数据不足": 4}
            results.sort(key=lambda r: phase_order.get(r.phase, 99))

            signal_count = sum(1 for r in results if r.phase == "突破信号")
            consol_count = sum(1 for r in results if r.phase == "横盘蓄力")
            drop_count = sum(1 for r in results if r.phase == "跌透")

            mc1, mc2, mc3 = st.columns(3)
            mc1.metric("🟢 突破信号", signal_count)
            mc2.metric("🟡 横盘蓄力", consol_count)
            mc3.metric("🔵 跌透观察", drop_count)

            # 结果表格
            rows = []
            for r in results:
                if r.phase in ("不符合", "数据不足"):
                    continue
                rows.append({
                    "代码": r.ts_code,
                    "名称": r.name,
                    "阶段": r.phase,
                    "信号日期": r.signal_date,
                    "距高点跌幅%": r.drop_from_high,
                    "横盘天数": r.consol_days,
                    "横盘振幅%": r.consol_amplitude,
                    "突破放量倍数": r.breakout_vol_ratio,
                    "当前价": r.current_price,
                    "持仓建议": r.hold_status,
                })

            if rows:
                df_results = pd.DataFrame(rows)

                def highlight_phase(row):
                    if row["阶段"] == "突破信号":
                        return ["background-color: #d4edda"] * len(row)
                    elif row["阶段"] == "横盘蓄力":
                        return ["background-color: #fff3cd"] * len(row)
                    return [""] * len(row)

                st.dataframe(
                    df_results.style.apply(highlight_phase, axis=1),
                    width="stretch",
                    hide_index=True,
                )

                # 个股K线图
                st.divider()
                st.subheader("个股详情")

                chart_codes = [r["代码"] for r in rows]
                chart_names = {r["代码"]: r["名称"] for r in rows}
                selected_code = st.selectbox(
                    "选择股票查看K线",
                    options=chart_codes,
                    format_func=lambda x: f"{x} {chart_names.get(x, '')}",
                )

                if selected_code:
                    df_k = get_kline(selected_code)
                    if not df_k.empty:
                        sig = next((r for r in results if r.ts_code == selected_code), None)
                        fig = _build_tab4_kline_chart(
                            df_k, params, signal=sig,
                            key_levels=None, stop_data=None,
                            name=f"{selected_code} {chart_names.get(selected_code, '')}",
                            show_levels=False, show_stop=False, recent_days=180,
                        )
                        st.plotly_chart(fig, width="stretch")

                signal_n = sum(1 for r in results if r.phase == "突破信号")
                consol_n = sum(1 for r in results if r.phase == "横盘蓄力")
                if signal_n + consol_n > 0:
                    st.divider()
                    st.success(
                        f"✅ 共 **{signal_n}** 只突破信号 + **{consol_n}** 只横盘蓄力 — "
                        "**下一步**：点击「🔬 个股分析」Tab，对单只股票做 AI 综合研判"
                    )
            else:
                st.info("当前无符合条件的股票，可尝试调整策略参数。")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Tab4: 个股深度分析
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

with tab4:
    st.header("个股深度分析")

    pool = get_stock_pool()
    signal_codes = []
    signal_names = {}
    if "strategy_results" in st.session_state:
        for r in st.session_state["strategy_results"]:
            if r.phase in ("突破信号", "横盘蓄力", "跌透"):
                signal_codes.append(r.ts_code)
                signal_names[r.ts_code] = f"{r.name}（{r.phase}）"

    col_in1, col_in2, col_in3 = st.columns([3, 3, 1])
    with col_in1:
        sel_from_signal = st.selectbox(
            f"从策略信号池选（{len(signal_codes)} 只）",
            options=[""] + signal_codes,
            format_func=lambda x: signal_names.get(x, "请选择…") if x else "请选择…",
            key="tab4_signal_select",
        )
    with col_in2:
        manual_input = st.text_input(
            "或手动输入代码",
            placeholder="如 000001.SZ / 600519.SH",
            key="tab4_manual_input",
        )
    with col_in3:
        st.markdown("<br>", unsafe_allow_html=True)
        analyze_btn = st.button("🔍 开始分析", type="primary", width="stretch")

    target_code = ""
    if analyze_btn:
        if manual_input.strip():
            target_code = manual_input.strip().upper()
            if not target_code.endswith((".SZ", ".SH", ".BJ")):
                if target_code.startswith(("60", "68", "9")):
                    target_code += ".SH"
                elif target_code.startswith(("00", "30", "20")):
                    target_code += ".SZ"
                elif target_code.startswith(("4", "8")):
                    target_code += ".BJ"
        elif sel_from_signal:
            target_code = sel_from_signal
        else:
            st.warning("请选择或输入股票代码")

        if target_code:
            st.session_state["tab4_target"] = target_code

    target = st.session_state.get("tab4_target", "")
    if not target:
        st.info("👆 请从信号池选择或手动输入代码后点击「开始分析」")
        st.stop()

    st.divider()

    df_k = get_kline(target)
    if df_k.empty:
        st.error(f"本地无 {target} 的K线数据，请先在侧边栏「更新K线数据」中拉取。")
        st.stop()

    quote = fetch_quote_from_local(target)
    name_pool = pool[pool["ts_code"] == target]
    stock_name = name_pool["name"].values[0] if not name_pool.empty else "（不在股票池）"

    st.subheader(f"{stock_name} ({target})")
    st.caption(f"数据日期: {quote.get('数据日期', '—')} | 数据源: {quote.get('数据源', '—')}")

    cur_price = float(quote["最新价"])

    cq1, cq2, cq3, cq4, cq5, cq6 = st.columns(6)
    cq1.metric("最新价", f"¥{quote['最新价']}", f"{quote['涨跌幅']:+.2f}%")
    cq2.metric("涨跌额", f"¥{quote['涨跌额']:+.2f}")
    cq3.metric("成交额", _fmt_yi(quote.get("成交额", 0)))
    cq4.metric("振幅", f"{quote['振幅']}%")
    cq5.metric("今日开盘", f"¥{quote['今日开盘']}")
    cq6.metric("52周区间", f"{quote['52周最低']} - {quote['52周最高']}")

    with st.expander("⚙️ 模块开关 / 图表选项（默认全开，关闭可加快加载）", expanded=False):
        oc1, oc2, oc3, oc4 = st.columns(4)
        with oc1:
            opt_finextra = st.checkbox(
                "财报扩展（Tushare/缓存）", value=True, key="t4_opt_finextra",
                help="净利润/ROE/现金流/资产负债率，季度数据本地缓存",
            )
        with oc2:
            opt_capital = st.checkbox(
                "资金流向（Tushare→AKShare）", value=True, key="t4_opt_capital",
                help="主力资金净流入，30 分钟缓存",
            )
        with oc3:
            opt_valuation = st.checkbox(
                "估值百分位（AKShare）", value=True, key="t4_opt_valuation",
                help="PE/PB 百分位，1 天缓存",
            )
        with oc4:
            opt_ai = st.checkbox(
                "AI 综合分析（LLM）", value=True, key="t4_opt_ai",
                help="需在 .env 配置 LLM_API_KEY",
            )

        og1, og2, og3 = st.columns(3)
        with og1:
            chart_days = st.select_slider(
                "K线显示范围", options=[60, 90, 120, 180, 250, 365, 500],
                value=180, key="t4_chart_days",
            )
        with og2:
            show_levels = st.checkbox("K线标注关键价位", value=True, key="t4_show_levels")
        with og3:
            show_stop = st.checkbox("K线标注止损/止盈", value=True, key="t4_show_stop")

    st.divider()

    strategy_params = StrategyParams()
    matched_signal = None
    if "strategy_results" in st.session_state:
        matched_signal = next(
            (r for r in st.session_state["strategy_results"] if r.ts_code == target), None
        )

    key_levels = calculate_key_levels(df_k, cur_price)
    stop_data = calculate_stop_levels(
        df_k, cur_price,
        supports=key_levels.get("支撑位", []),
        resistances=key_levels.get("压力位", []),
    )

    st.subheader("📈 增强K线图")
    fig = _build_tab4_kline_chart(
        df_k, strategy_params,
        signal=matched_signal, key_levels=key_levels, stop_data=stop_data,
        name=stock_name,
        show_levels=show_levels, show_stop=show_stop, recent_days=chart_days,
    )
    st.plotly_chart(fig, width="stretch")
    st.caption("💡 红涨绿跌（A股配色）｜价位标签限制在最近 1 个支撑 / 1 个压力 / 1 条止损 / 1 条止盈，避免标签互相覆盖")

    st.divider()
    st.subheader("📊 多维度数据")

    sub_tabs = st.tabs([
        "💼 基本面", "📐 技术指标", "📍 关键价位+止损止盈",
        "💰 资金流向", "💎 估值", "🤖 AI 分析"
    ])

    # ─── 基本面 ───
    with sub_tabs[0]:
        fin_basic = get_financial_latest([target])
        if fin_basic.empty:
            st.info("基本面：暂无本地财务数据。可在侧边栏「更新财务数据」拉取。")
        else:
            row = fin_basic.iloc[0]
            cf1, cf2, cf3, cf4 = st.columns(4)
            cf1.metric("营收", _fmt_yi(row.get("revenue")))
            cf2.metric("营收同比", f"{_fmt_num(row.get('revenue_yoy'))}%")
            cf3.metric("毛利率", f"{_fmt_num(row.get('gross_margin'))}%")
            cf4.metric("研发费用率", f"{_fmt_num(row.get('rd_ratio'))}%")
            st.caption(f"报告期: {row['report_date']}")

        if opt_finextra:
            st.markdown("**财报扩展指标**")
            try:
                with st.spinner("拉取财报扩展指标…"):
                    df_extra = get_or_fetch_financial_extra(target, force=False, limit=4)
                if df_extra.empty:
                    st.warning("Tushare 拉取失败或权限不足。")
                else:
                    row = df_extra.iloc[0]
                    ce1, ce2, ce3, ce4 = st.columns(4)
                    ce1.metric("净利润", _fmt_yi(row.get("net_profit")))
                    ce2.metric("净利同比", f"{_fmt_num(row.get('netprofit_yoy'))}%")
                    ce3.metric("ROE", f"{_fmt_num(row.get('roe'))}%")
                    ce4.metric("净利率", f"{_fmt_num(row.get('netprofit_margin'))}%")
                    cq1, cq2, cq3, cq4 = st.columns(4)
                    cq1.metric("经营现金流", _fmt_yi(row.get("op_cashflow")))
                    cq2.metric("现金流/净利", _fmt_num(row.get("cf_to_np_ratio")))
                    cq3.metric("资产负债率", f"{_fmt_num(row.get('debt_to_assets'))}%")
                    cq4.metric("流动比率", _fmt_num(row.get("current_ratio")))

                    st.markdown("**最近 4 期趋势**")
                    show_cols = ["report_date", "net_profit", "netprofit_yoy", "roe",
                                 "netprofit_margin", "op_cashflow", "debt_to_assets"]
                    df_show = df_extra[show_cols].copy()
                    df_show.columns = ["报告期", "净利润", "净利同比%", "ROE%",
                                       "净利率%", "经营现金流", "负债率%"]
                    df_show["净利润"] = df_show["净利润"].apply(_fmt_yi)
                    df_show["经营现金流"] = df_show["经营现金流"].apply(_fmt_yi)
                    st.dataframe(df_show, width="stretch", hide_index=True)
            except Exception as e:
                st.error(f"财报扩展失败: {e}")
        else:
            st.caption("💡 已关闭财报扩展模块，可在侧边栏开启")

    # ─── 技术指标 ───
    with sub_tabs[1]:
        ind = calculate_all_indicators(df_k)
        if "错误" in ind:
            st.warning(ind["错误"])
        else:
            for category, values in ind.items():
                st.markdown(f"**{category}**")
                if isinstance(values, dict):
                    items = list(values.items())
                    cols = st.columns(min(len(items), 4))
                    for i, (k, v) in enumerate(items):
                        cols[i % len(cols)].metric(k, str(v))
                st.markdown("---")

    # ─── 关键价位 + 止损止盈 ───
    with sub_tabs[2]:
        if "错误" in key_levels:
            st.warning(key_levels["错误"])
        else:
            kl1, kl2 = st.columns(2)
            with kl1:
                st.markdown("**🟢 支撑位**")
                for s in key_levels["支撑位"]:
                    st.write(f"📍 {s['类型']}: ¥{s['价格']}")
            with kl2:
                st.markdown("**🔴 压力位**")
                for r in key_levels["压力位"]:
                    st.write(f"📍 {r['类型']}: ¥{r['价格']}")
            st.caption(
                f"距最近支撑: {key_levels['距最近支撑']} | "
                f"距最近压力: {key_levels['距最近压力']}"
            )

        st.divider()
        st.markdown("**🎯 止损止盈方案**")
        if "错误" in stop_data:
            st.warning(stop_data["错误"])
        else:
            sc1, sc2, sc3 = st.columns(3)
            sc1.metric("建议止损", stop_data["建议止损区间"])
            sc2.metric("建议止盈", stop_data["建议止盈区间"])
            sc3.metric("盈亏比", str(stop_data["盈亏比"]))
            st.info(stop_data["建议"])

            with st.expander("详细方案"):
                ec1, ec2 = st.columns(2)
                with ec1:
                    st.markdown("**止损方案**")
                    for k, v in stop_data["止损方案"].items():
                        st.write(f"- {k}: ¥{v}")
                with ec2:
                    st.markdown("**止盈方案**")
                    for k, v in stop_data["止盈方案"].items():
                        st.write(f"- {k}: ¥{v}")

    # ─── 资金流向 ───
    with sub_tabs[3]:
        if not opt_capital:
            st.caption("💡 已关闭资金流向模块，可在侧边栏开启")
        else:
            with st.spinner("拉取资金流向…"):
                cf = fetch_capital_flow(target)
            if "错误" in cf:
                st.warning(cf["错误"])
            else:
                st.caption(f"数据源: {cf.get('数据源', '—')} | 数据日期: {cf.get('数据日期', '—')}")
                cm1, cm2, cm3 = st.columns(3)
                cm1.metric("今日主力净流入(万)", _fmt_num(cf["今日主力净流入(万元)"]))
                cm2.metric("近5日主力净流入(万)", _fmt_num(cf["近5日主力净流入(万元)"]))
                cm3.metric("近20日主力净流入(万)", _fmt_num(cf["近20日主力净流入(万元)"]))

                cd1, cd2, cd3, cd4 = st.columns(4)
                cd1.metric("超大单(万)", _fmt_num(cf["超大单净额(万元)"]))
                cd2.metric("大单(万)", _fmt_num(cf["大单净额(万元)"]))
                cd3.metric("中单(万)", _fmt_num(cf["中单净额(万元)"]))
                cd4.metric("小单(万)", _fmt_num(cf["小单净额(万元)"]))

    # ─── 估值 ───
    with sub_tabs[4]:
        if not opt_valuation:
            st.caption("💡 已关闭估值模块，可在侧边栏开启")
        else:
            with st.spinner("拉取估值百分位…"):
                val = fetch_valuation(target)
            if val.get("错误"):
                st.warning(val["错误"])
            v1, v2, v3 = st.columns(3)
            v1.metric("PE(TTM)", _fmt_num(val.get("PE_TTM")), val.get("PE百分位", ""))
            v2.metric("PB", _fmt_num(val.get("PB")), val.get("PB百分位", ""))
            v3.metric("PS(TTM)", _fmt_num(val.get("PS_TTM")), val.get("PS百分位", ""))
            rating = val.get("估值评级", "")
            color_map = {"严重低估": "🟢", "低估": "🟢", "合理": "🟡",
                         "高估": "🔴", "严重高估": "🔴"}
            st.info(f"📊 估值评级: {color_map.get(rating, '')} **{rating}**")

    # ─── AI 综合分析 ───
    with sub_tabs[5]:
        if not opt_ai:
            st.caption("💡 已关闭 AI 模块，可在顶部展开器开启（需要在 .env 配置 LLM_API_KEY）")
        else:
            cache_key = f"tab4_ai::{target}"
            cached = st.session_state.get(cache_key)
            force = st.session_state.pop(f"{cache_key}::force", False)
            # 仅在「无缓存」或「用户点了重新生成」时调 LLM；失败状态也算"已生成"，避免 rerun 自动重试
            need_regen = (cached is None) or force

            top_l, top_r = st.columns([5, 1])
            with top_l:
                if cached and not cached.get("_failed"):
                    st.caption(
                        f"✅ AI 分析已生成（{cached.get('_ts', '—')}） · "
                        "切换股票自动重新生成；点右侧按钮强制刷新"
                    )
                elif cached and cached.get("_failed"):
                    st.caption("⚠️ 上次 LLM 调用失败，可点右侧「重新生成」重试")
            with top_r:
                if st.button("🔄 重新生成", width="stretch"):
                    st.session_state[f"{cache_key}::force"] = True
                    st.rerun()

            if need_regen:
                bundle = {
                    "行情概览": quote,
                    "关键价位": key_levels,
                    "止损止盈": stop_data,
                    "技术指标": calculate_all_indicators(df_k),
                }
                if matched_signal:
                    bundle["策略信号"] = {
                        "阶段": matched_signal.phase,
                        "信号日期": matched_signal.signal_date,
                        "距高点跌幅%": matched_signal.drop_from_high,
                        "横盘天数": matched_signal.consol_days,
                        "横盘振幅%": matched_signal.consol_amplitude,
                        "突破放量倍数": matched_signal.breakout_vol_ratio,
                    }
                fin_basic2 = get_financial_latest([target])
                if not fin_basic2.empty:
                    bundle["基本面"] = fin_basic2.iloc[0].to_dict()
                if opt_capital:
                    cf2 = fetch_capital_flow(target)
                    if "错误" not in cf2:
                        bundle["资金流向"] = cf2
                if opt_valuation:
                    v2_ = fetch_valuation(target)
                    if not v2_.get("错误"):
                        bundle["估值"] = v2_

                stock_info = {"代码": target, "名称": stock_name}
                prompt = build_prompt(stock_info, bundle)

                try:
                    with st.spinner("🤖 LLM 综合研判中（约 10–30 秒）…"):
                        raw = chat_completion(SYSTEM_PROMPT, prompt)
                    parsed = parse_response(raw)
                    parsed["_ts"] = pd.Timestamp.now().strftime("%H:%M:%S")
                    parsed["_raw"] = raw
                    st.session_state[cache_key] = parsed
                    cached = parsed
                except ValueError as e:
                    st.error(str(e))
                    st.session_state[cache_key] = {"_failed": True, "_err": str(e)}
                    cached = st.session_state[cache_key]
                except Exception as e:
                    st.error(f"LLM 调用失败: {e}")
                    st.session_state[cache_key] = {"_failed": True, "_err": str(e)}
                    cached = st.session_state[cache_key]

            if cached and not cached.get("_failed"):
                ai = cached
                if ai.get("parse_error"):
                    st.warning("LLM 输出解析异常，原始响应：")
                    st.text(ai.get("_raw", ""))
                else:
                    _render_ai_card(ai)
