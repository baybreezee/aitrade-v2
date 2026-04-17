"""LLM 综合分析的 prompt 构造"""

from __future__ import annotations

import json


SYSTEM_PROMPT = """你是一位经验丰富的 A 股职业交易员，擅长基于多维度数据做综合研判。

你的任务是综合用户提供的【基本面/技术面/资金面/估值/关键价位/策略信号】数据，给出结构化的交易建议。

要求：
1. 严格基于提供的数据分析，不编造任何数字或行情
2. 输出必须是合法 JSON，不要任何额外文字、不要 markdown 代码块包裹
3. 看多看空因素至少各列 2 条，理由具体引用数据
4. 操作建议要谨慎、有据可依
5. confidence 是你对自己判断的信心（1-10），数据冲突或不全时要降低
6. 永远附带风险提示和免责声明
"""


def build_prompt(stock_info: dict, raw_data: dict) -> str:
    """构造分析提示词

    Args:
        stock_info: {"代码": "600519", "名称": "贵州茅台"}
        raw_data: 各维度数据字典（行情/基本面/技术指标/关键价位/止损止盈/资金流向/估值/策略信号）
    """
    sections = [
        f"# 股票信息\n{json.dumps(stock_info, ensure_ascii=False, indent=2)}",
    ]

    section_titles = {
        "行情概览": "## 一、行情概览（最近一交易日）",
        "策略信号": "## 二、量化策略信号（跌透→横盘→突破）",
        "基本面": "## 三、基本面（财务数据）",
        "技术指标": "## 四、技术指标",
        "关键价位": "## 五、关键支撑/压力位",
        "止损止盈": "## 六、止损止盈方案",
        "资金流向": "## 七、资金流向",
        "估值": "## 八、估值水平",
    }

    for key, title in section_titles.items():
        data = raw_data.get(key)
        if data:
            sections.append(f"{title}\n```json\n{json.dumps(data, ensure_ascii=False, indent=2)}\n```")

    sections.append(_OUTPUT_SCHEMA)
    return "\n\n".join(sections)


_OUTPUT_SCHEMA = """## 请输出（严格 JSON 格式，无任何额外文字）

```
{
  "trend": "看多/看空/震荡 选其一",
  "action": "强烈买入/买入/持有/观望/卖出/强烈卖出 选其一",
  "confidence": 0,
  "position_pct": 0,
  "entry_price": "建议入场价或区间字符串",
  "stop_loss": "建议止损价（数字字符串）",
  "take_profit": "建议止盈价（数字字符串）",
  "risk_reward_ratio": 0.0,
  "time_horizon": "短线(1-5日)/中线(2-8周)/长线(>2月)",
  "bull_factors": ["看多理由1（引用具体数据）", "看多理由2"],
  "bear_factors": ["看空理由1", "看空理由2"],
  "reasoning": "综合分析200字以内，说明操作建议的核心逻辑",
  "risk_warning": "主要风险点",
  "disclaimer": "以上分析仅供参考，不构成投资建议。投资有风险，入市需谨慎。"
}
```

注意：直接输出 JSON 内容，不要用 ```json``` 包裹，不要任何前后文字。"""
