```json
{
  "overall_regime": "Goldilocks",
  "regime_probabilities": {
    "Goldilocks": 60,
    "Reflation": 25,
    "Stagflation": 10,
    "Recession": 5
  },
  "regime_evidence": [
    {"dimension": "Growth", "signal": "Expansion", "evidence": "US Real GDP YoY 2.5%", "conflict": "-", "confidence": "high", "observable_refs": ["obs_us_gdp", "obs_us_indpro"], "source_refs": ["us_macro.md"]},
    {"dimension": "Inflation", "signal": "Disinflation", "evidence": "US CPI YoY 2.4%", "conflict": "-", "confidence": "high", "observable_refs": ["obs_cpi_us", "obs_pce_us"], "source_refs": ["us_macro.md"]},
    {"dimension": "Liquidity", "signal": "Easing", "evidence": "Fed Funds Rate 4.75%", "conflict": "-", "confidence": "high", "observable_refs": ["obs_fedfunds", "obs_nfci"], "source_refs": ["us_macro.md"]},
    {"dimension": "Risk sentiment", "signal": "Bullish", "evidence": "CBOE VIX 15.2", "conflict": "-", "confidence": "high", "observable_refs": ["obs_vix", "obs_pcall"], "source_refs": ["us_macro.md"]},
    {"dimension": "Regional Inflation Risk", "signal": "Elevated", "evidence": "EU CPI YoY 2.8%", "conflict": "ความผันผวนของราคาพลังงานในยุโรปอาจทำให้เงินเฟ้อลดลงช้ากว่าสหรัฐฯ", "confidence": "medium", "observable_refs": ["obs_eu_cpi", "obs_eu_gdp"], "source_refs": ["eu_macro.md"]}
  ],
  "asset_allocation": [
    {
      "asset_class": "US Equities",
      "asset_bucket": "equities",
      "region": "US",
      "stance": "Overweight",
      "confidence": "high",
      "allocation_delta": "+3% vs benchmark",
      "benchmark_ref": "S&P 500",
      "time_horizon": "3-6 months",
      "rationale": "ได้รับแรงหนุนจากเงินเฟ้อที่ชะลอตัว ดอกเบี้ยขาลง และส่วนชดเชยความเสี่ยงหุ้นที่อยู่ในระดับเหมาะสม",
      "why_not_high": "-",
      "supporting_data": ["S&P 500 Forward Earnings Yield 6.40%", "Equity Risk Premium 2.15%"],
      "observable_refs": ["obs_ey_gspc", "obs_erp_gspc"],
      "source_refs": ["fred_macro.md", "us_sector.md"]
    },
    {
      "asset_class": "US Treasury Bonds",
      "asset_bucket": "fixed_income",
      "region": "US",
      "stance": "Neutral",
      "confidence": "medium",
      "allocation_delta": "0% vs benchmark",
      "benchmark_ref": "10Y Treasury",
      "time_horizon": "3-6 months",
      "rationale": "ผลตอบแทนยังน่าสนใจแต่มีความเสี่ยงจากปริมาณการออกพันธบัตรใหม่",
      "why_not_high": "ความผันผวนของอุปทานพันธบัตรสหรัฐฯ ในระยะยาว",
      "supporting_data": ["US 10Y Treasury Yield 4.25%", "US CPI YoY 2.4%"],
      "observable_refs": ["obs_us_10y", "obs_cpi_us"],
      "source_refs": ["fred_macro.md", "global_snapshot.md"]
    },
    {
      "asset_class": "Precious Metals (Gold)",
      "asset_bucket": "commodities",
      "region": "Global",
      "stance": "Overweight",
      "confidence": "high",
      "allocation_delta": "+2% vs benchmark",
      "benchmark_ref": "Spot Gold",
      "time_horizon": "3-6 months",
      "rationale": "ได้รับแรงหนุนจากการลดลงของ Real Yields และความต้องการสินทรัพย์ปลอดภัย",
      "why_not_high": "-",
      "supporting_data": ["US 10Y Real Yield 1.85%", "US Dollar Index 102.5"],
      "observable_refs": ["obs_dfii10", "obs_dx_idx"],
      "source_refs": ["fred_macro.md", "global_snapshot.md"]
    },
    {
      "asset_class": "USD vs THB",
      "asset_bucket": "fx",
      "region": "Thailand",
      "stance": "Overweight",
      "confidence": "medium",
      "allocation_delta": "+2% vs benchmark",
      "benchmark_ref": "USD/THB",
      "time_horizon": "1-3 months",
      "rationale": "เงินดอลลาร์มีแนวโน้มแข็งค่าเมื่อเทียบกับเงินบาท จากส่วนต่างดอกเบี้ยและฤดูกาลท่องเที่ยวไทยที่ชะลอตัว",
      "why_not_high": "ความไม่แน่นอนของการแทรกแซงจากธนาคารแห่งประเทศไทย",
      "supporting_data": ["USD/THB Spot 36.50", "US vs TH Policy Rate Spread 2.25%"],
      "observable_refs": ["obs_usd_thb", "obs_diff_us_th_policy_rate_bis"],
      "source_refs": ["th_macro.md", "fred_macro.md"]
    },
    {
      "asset_class": "Short-term Liquidity / Cash",
      "asset_bucket": "cash",
      "region": "Global",
      "stance": "Underweight",
      "confidence": "high",
      "allocation_delta": "-2% vs benchmark",
      "benchmark_ref": "3M T-Bill",
      "time_horizon": "1-3 months",
      "rationale": "ลดสัดส่วนเงินสดเพื่อนำไปลงทุนในสินทรัพย์เสี่ยงที่ได้รับประโยชน์จากดอกเบี้ยขาลงและเงินเฟ้อชะลอตัว",
      "why_not_high": "-",
      "supporting_data": ["US 3M Treasury Bill Yield 4.60%", "US CPI YoY 2.4%"],
      "observable_refs": ["obs_us_3m", "obs_cpi_us"],
      "source_refs": ["fred_macro.md", "global_snapshot.md"]
    }
  ],
  "pair_trades": [
    {
      "long_leg": "US Tech Equities (QQQ)",
      "short_leg": "European Equities (VGK)",
      "instrument_proxy": "Long QQQ / Short VGK ETF",
      "hedge_ratio": "1.0 : 1.0 Notional / Price Ratio",
      "fx_handling": "USD unhedged",
      "entry_trigger": "Price ratio QQQ/VGK drops 2%",
      "stop_loss_trigger": "-3.0% relative spread divergence",
      "target_gain_or_rebalance": "+6.0% spread convergence",
      "max_drawdown_limit": "-4.5% of risk budget",
      "review_frequency": "Weekly",
      "sizing_guidance": "medium_risk_budget",
      "confidence": "high",
      "thesis": "หุ้นเทคโนโลยีสหรัฐฯ มีอัตราการเติบโตของกำไรสูงกว่ายุโรปอย่างมีนัยสำคัญ",
      "catalyst": "รายงานผลประกอบการไตรมาสและแนวโน้มการลงทุน AI",
      "risk": "ความเสี่ยงด้านกฎระเบียบเทคโนโลยีและอัตราแลกเปลี่ยน EUR/USD",
      "supporting_data": ["QQQ Forward P/E 26.5x", "VGK Forward P/E 13.2x"],
      "observable_refs": ["obs_pe_qqq", "obs_pe_vgk"],
      "source_refs": ["us_sector.md", "eu_macro.md"]
    }
  ],
  "risk_scenarios": [
    {
      "tail_risk": "Geopolitical Oil Spike ดันเงินเฟ้อกลับขึ้นรอบใหม่",
      "probability": "medium",
      "impact": "severe",
      "early_warning_indicators": ["Brent Oil > 90.0 USD/bbl", "US 5Y5Y Breakeven Inflation > 2.5%"],
      "hedge_instruments": ["Energy ETF (XLE)", "Gold Spot / GLD"],
      "trigger_to_activate": "Brent Oil > 95.0",
      "cost_or_tradeoff": "ลดผลตอบแทนพอร์ตประมาณ 0.5% หากราคาน้ำมันอ่อนตัวลงเร็ว",
      "trigger_type": "Market Price Threshold",
      "volume_threshold": "Daily trading volume > 50,000 contracts",
      "hedge_size": "5% of portfolio",
      "hedge_purpose": "ป้องกันความเสี่ยงเงินเฟ้อจากราคาพลังงานพุ่งสูงขึ้น",
      "unwind_or_cover_condition": "Brent Oil drops below 85.0",
      "confidence": "medium"
    }
  ]
}
```
