"""Deterministic technical indicator calculations (RSI, MACD, SMA, EMA, Volume, Support/Resistance)."""

from datetime import datetime, timezone
from typing import List

import numpy as np
import pandas as pd

from app.models.schemas import MarketDataSnapshot, TechnicalIndicators


def compute_technicals(market_data: MarketDataSnapshot) -> TechnicalIndicators:
    history = market_data.history
    now_iso = datetime.now(timezone.utc).isoformat()
    if len(history) < 15:
        return TechnicalIndicators(
            symbol=market_data.symbol,
            calculated_at=now_iso,
            latest_close=market_data.current_price,
            trend="Neutral / Sideways",
            observations=["Insufficient historical candles (<15) to compute reliable RSI/MACD."],
        )

    df = pd.DataFrame([p.model_dump() for p in history])
    close = df["close"].astype(float)
    volume = df["volume"].astype(float)

    # SMA & EMA
    sma_20 = float(close.rolling(20).mean().iloc[-1]) if len(close) >= 20 else float(close.mean())
    sma_50 = float(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else float(close.mean())
    ema_12_series = close.ewm(span=12, adjust=False).mean()
    ema_26_series = close.ewm(span=26, adjust=False).mean()
    ema_12 = float(ema_12_series.iloc[-1])
    ema_26 = float(ema_26_series.iloc[-1])

    # MACD (12, 26, 9)
    macd_series = ema_12_series - ema_26_series
    signal_series = macd_series.ewm(span=9, adjust=False).mean()
    macd_val = float(macd_series.iloc[-1])
    macd_sig = float(signal_series.iloc[-1])
    macd_hist = macd_val - macd_sig

    # RSI (14)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi_series = 100 - (100 / (1 + rs))
    rsi_14 = float(rsi_series.iloc[-1]) if not np.isnan(rsi_series.iloc[-1]) else 50.0

    # Volume & Support/Resistance (20-day window)
    vol_avg_20 = float(volume.tail(20).mean())
    vol_ratio = float(volume.iloc[-1] / vol_avg_20) if vol_avg_20 > 0 else 1.0
    support_20 = float(df["low"].tail(20).min())
    resistance_20 = float(df["high"].tail(20).max())
    latest_close = float(close.iloc[-1])

    # Deterministic trend classification
    bull_signals = 0
    bear_signals = 0
    observations: List[str] = []

    if latest_close > sma_20:
        bull_signals += 1
        observations.append(f"Price (₹{latest_close:,.2f}) is above 20-day SMA (₹{sma_20:,.2f}).")
    else:
        bear_signals += 1
        observations.append(f"Price (₹{latest_close:,.2f}) is below 20-day SMA (₹{sma_20:,.2f}).")

    if sma_20 > sma_50:
        bull_signals += 1
        observations.append(f"20-day SMA (₹{sma_20:,.2f}) is above 50-day SMA (₹{sma_50:,.2f}).")
    else:
        bear_signals += 1
        observations.append(f"20-day SMA (₹{sma_20:,.2f}) is below 50-day SMA (₹{sma_50:,.2f}).")

    if macd_val > macd_sig:
        bull_signals += 1
        observations.append(f"MACD ({macd_val:.2f}) is above Signal line ({macd_sig:.2f}), indicating positive momentum.")
    else:
        bear_signals += 1
        observations.append(f"MACD ({macd_val:.2f}) is below Signal line ({macd_sig:.2f}), indicating softer momentum.")

    if rsi_14 >= 70:
        observations.append(f"RSI(14) is {rsi_14:.1f} (overbought zone >= 70; watch for pullbacks).")
    elif rsi_14 <= 30:
        observations.append(f"RSI(14) is {rsi_14:.1f} (oversold zone <= 30; watch for potential bounce).")
    else:
        observations.append(f"RSI(14) is {rsi_14:.1f} (neutral momentum range 30-70).")

    observations.append(
        f"20-day support near ₹{support_20:,.2f}; resistance near ₹{resistance_20:,.2f}; volume ratio {vol_ratio:.2f}x."
    )

    if bull_signals >= 2 and rsi_14 < 75:
        trend = "Bullish"
    elif bear_signals >= 2 and rsi_14 > 25:
        trend = "Bearish"
    else:
        trend = "Neutral / Sideways"

    return TechnicalIndicators(
        symbol=market_data.symbol,
        calculated_at=now_iso,
        latest_close=round(latest_close, 2),
        rsi_14=round(rsi_14, 2),
        macd=round(macd_val, 2),
        macd_signal=round(macd_sig, 2),
        macd_histogram=round(macd_hist, 2),
        sma_20=round(sma_20, 2),
        sma_50=round(sma_50, 2),
        ema_12=round(ema_12, 2),
        ema_26=round(ema_26, 2),
        volume_avg_20=round(vol_avg_20, 0),
        volume_ratio=round(vol_ratio, 2),
        support_level=round(support_20, 2),
        resistance_level=round(resistance_20, 2),
        trend=trend,
        observations=observations,
    )
