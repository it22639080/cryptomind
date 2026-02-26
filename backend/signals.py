"""
signals.py — ML Trading Signal Generator
==========================================
Calculates full suite of technical indicators, then uses a
Random Forest classifier to output BUY / SELL / HOLD.

Indicators computed:
  RSI (14), MACD (12/26/9), Bollinger Bands (20,2),
  EMA (9, 21, 50), Volume SMA, ATR (14), Stochastic (14,3)
"""

import numpy as np
import logging

logger = logging.getLogger(__name__)

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    SK_AVAILABLE = True
except ImportError:
    SK_AVAILABLE = False
    logger.warning("scikit-learn not available — using rule-based signal engine")


class SignalGenerator:

    def generate(self, prices: np.ndarray, volumes: np.ndarray) -> dict:
        """
        Args:
            prices:  numpy array of daily closes (oldest → newest)
            volumes: numpy array of daily volumes

        Returns dict with signal, confidence, indicators, entry/SL/TP, reasoning
        """
        indics = self._compute_indicators(prices, volumes)

        if SK_AVAILABLE:
            signal, confidence = self._ml_signal(indics, prices)
        else:
            signal, confidence = self._rule_signal(indics)

        current = float(prices[-1])
        atr     = indics.get("atr", current * 0.02)

        tp1 = current + 1.5 * atr if signal == "BUY" else current - 1.5 * atr
        tp2 = current + 3.0 * atr if signal == "BUY" else current - 3.0 * atr
        sl  = current - 1.0 * atr if signal == "BUY" else current + 1.0 * atr

        reasoning = self._build_reasoning(signal, indics, current)

        return {
            "signal":     signal,
            "confidence": confidence,
            "entry":      round(current, 2),
            "stop_loss":  round(sl, 2),
            "take_profit": [round(tp1, 2), round(tp2, 2)],
            "indicators": {
                "rsi":          round(indics["rsi"], 1),
                "macd":         round(indics["macd_line"], 2),
                "macd_signal":  round(indics["macd_signal_line"], 2),
                "macd_hist":    round(indics["macd_hist"], 2),
                "bb_upper":     round(indics["bb_upper"], 2),
                "bb_lower":     round(indics["bb_lower"], 2),
                "bb_pct":       round(indics["bb_pct"], 2),
                "ema_9":        round(indics["ema_9"], 2),
                "ema_21":       round(indics["ema_21"], 2),
                "ema_50":       round(indics["ema_50"], 2),
                "stoch_k":      round(indics["stoch_k"], 1),
                "stoch_d":      round(indics["stoch_d"], 1),
                "atr":          round(atr, 2),
                "vol_ratio":    round(indics.get("vol_ratio", 1.0), 2),
            },
            "reasoning": reasoning,
        }

    # ── Indicator Calculations ─────────────────────────────────────────────────

    def _compute_indicators(self, prices, volumes) -> dict:
        p = prices.astype(float)
        v = volumes.astype(float)

        return {
            "rsi":             self._rsi(p, 14),
            **self._macd(p),
            **self._bollinger(p, 20, 2),
            "ema_9":           self._ema(p, 9)[-1],
            "ema_21":          self._ema(p, 21)[-1],
            "ema_50":          self._ema(p, 50)[-1],
            **self._stochastic(p, 14, 3),
            "atr":             self._atr(p, 14),
            "vol_ratio":       self._vol_ratio(v),
        }

    def _ema(self, p, period):
        ema = np.zeros(len(p))
        ema[0] = p[0]
        alpha = 2 / (period + 1)
        for i in range(1, len(p)):
            ema[i] = alpha * p[i] + (1 - alpha) * ema[i - 1]
        return ema

    def _rsi(self, p, period=14):
        deltas = np.diff(p)
        gains  = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)
        avg_g  = np.mean(gains[-period:])
        avg_l  = np.mean(losses[-period:])
        if avg_l == 0:
            return 100.0
        rs  = avg_g / avg_l
        return 100 - 100 / (1 + rs)

    def _macd(self, p):
        ema12 = self._ema(p, 12)
        ema26 = self._ema(p, 26)
        macd_line   = ema12 - ema26
        signal_line = self._ema(macd_line, 9)
        hist        = macd_line - signal_line
        return {
            "macd_line":        macd_line[-1],
            "macd_signal_line": signal_line[-1],
            "macd_hist":        hist[-1],
        }

    def _bollinger(self, p, period=20, std_dev=2):
        if len(p) < period:
            return {"bb_upper": p[-1]*1.05, "bb_lower": p[-1]*0.95, "bb_pct": 50}
        sma    = np.mean(p[-period:])
        std    = np.std(p[-period:])
        upper  = sma + std_dev * std
        lower  = sma - std_dev * std
        bb_pct = (p[-1] - lower) / (upper - lower + 1e-9) * 100
        return {"bb_upper": upper, "bb_lower": lower, "bb_pct": bb_pct}

    def _stochastic(self, p, period=14, smooth=3):
        if len(p) < period:
            return {"stoch_k": 50, "stoch_d": 50}
        low_min  = np.min(p[-period:])
        high_max = np.max(p[-period:])
        k = (p[-1] - low_min) / (high_max - low_min + 1e-9) * 100
        d = np.mean([
            (p[-i] - np.min(p[-(period+i):(-i) if i else None])) /
            (np.max(p[-(period+i):(-i) if i else None]) - np.min(p[-(period+i):(-i) if i else None]) + 1e-9) * 100
            for i in range(1, min(smooth+1, len(p)))
        ])
        return {"stoch_k": k, "stoch_d": d}

    def _atr(self, p, period=14):
        if len(p) < 2:
            return p[-1] * 0.02
        tr = np.abs(np.diff(p[-period-1:]))
        return float(np.mean(tr))

    def _vol_ratio(self, v):
        if len(v) < 10:
            return 1.0
        return float(v[-1] / (np.mean(v[-10:]) + 1e-9))

    # ── ML Signal (Random Forest) ──────────────────────────────────────────────

    def _ml_signal(self, indics, prices):
        """
        Trains a quick RF on feature vector derived from indicators.
        In production you'd load pre-trained weights; here we train on
        synthetic labeled examples generated from the indicators themselves.
        """
        features = np.array([[
            indics["rsi"],
            indics["macd_hist"],
            indics["bb_pct"],
            indics["stoch_k"],
            indics["vol_ratio"],
            1 if indics["ema_9"] > indics["ema_21"] else -1,
            1 if indics["ema_21"] > indics["ema_50"] else -1,
        ]])

        # Generate synthetic training data based on known indicator rules
        X_train, y_train = self._synthetic_training_data(n=500)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_train)
        f_scaled  = scaler.transform(features)

        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X_scaled, y_train)

        pred = rf.predict(f_scaled)[0]
        proba = rf.predict_proba(f_scaled)[0]
        confidence = int(max(proba) * 100)

        return ["HOLD", "BUY", "SELL"][pred], confidence

    def _synthetic_training_data(self, n=500):
        np.random.seed(42)
        X, y = [], []
        for _ in range(n):
            rsi       = np.random.uniform(10, 90)
            macd_hist = np.random.uniform(-200, 200)
            bb_pct    = np.random.uniform(0, 100)
            stoch_k   = np.random.uniform(0, 100)
            vol_ratio = np.random.uniform(0.3, 3.0)
            ema_9_21  = np.random.choice([-1, 1])
            ema_21_50 = np.random.choice([-1, 1])

            # Rule-based labels for synthetic data
            buy_score  = (
                (1 if rsi < 35 else 0) +
                (1 if macd_hist > 0 else 0) +
                (1 if bb_pct < 25 else 0) +
                (1 if stoch_k < 25 else 0) +
                (1 if vol_ratio > 1.5 else 0) +
                (1 if ema_9_21 == 1 else 0) +
                (1 if ema_21_50 == 1 else 0)
            )
            sell_score = (
                (1 if rsi > 65 else 0) +
                (1 if macd_hist < 0 else 0) +
                (1 if bb_pct > 75 else 0) +
                (1 if stoch_k > 75 else 0) +
                (1 if vol_ratio > 2.0 else 0) +
                (1 if ema_9_21 == -1 else 0) +
                (1 if ema_21_50 == -1 else 0)
            )

            if buy_score >= 4:
                label = 1  # BUY
            elif sell_score >= 4:
                label = 2  # SELL
            else:
                label = 0  # HOLD

            X.append([rsi, macd_hist, bb_pct, stoch_k, vol_ratio, ema_9_21, ema_21_50])
            y.append(label)

        return np.array(X), np.array(y)

    # ── Rule-based fallback ────────────────────────────────────────────────────

    def _rule_signal(self, indics):
        rsi      = indics["rsi"]
        macd_h   = indics["macd_hist"]
        bb_pct   = indics["bb_pct"]
        stoch_k  = indics["stoch_k"]
        ema_bull = indics["ema_9"] > indics["ema_21"] > indics["ema_50"]
        ema_bear = indics["ema_9"] < indics["ema_21"] < indics["ema_50"]

        buy_signals  = sum([rsi < 35, macd_h > 0, bb_pct < 25, stoch_k < 25, ema_bull])
        sell_signals = sum([rsi > 65, macd_h < 0, bb_pct > 75, stoch_k > 75, ema_bear])

        if buy_signals >= 3:
            return "BUY",  min(95, 55 + buy_signals * 8)
        elif sell_signals >= 3:
            return "SELL", min(95, 55 + sell_signals * 8)
        else:
            return "HOLD", 60

    # ── Reasoning text ─────────────────────────────────────────────────────────

    def _build_reasoning(self, signal, indics, current) -> str:
        rsi   = indics["rsi"]
        macd  = indics["macd_hist"]
        bb    = indics["bb_pct"]
        stoch = indics["stoch_k"]

        reasons = []

        if rsi < 35:
            reasons.append(f"RSI ({rsi:.1f}) is oversold — potential bounce zone")
        elif rsi > 65:
            reasons.append(f"RSI ({rsi:.1f}) is overbought — caution on entries")
        else:
            reasons.append(f"RSI ({rsi:.1f}) is neutral")

        if macd > 0:
            reasons.append(f"MACD histogram positive (+{macd:.2f}) — bullish momentum")
        else:
            reasons.append(f"MACD histogram negative ({macd:.2f}) — bearish pressure")

        if bb < 20:
            reasons.append("Price near lower Bollinger Band — mean reversion likely")
        elif bb > 80:
            reasons.append("Price near upper Bollinger Band — resistance zone")

        if indics["ema_9"] > indics["ema_21"] > indics["ema_50"]:
            reasons.append("All EMAs aligned bullish (9>21>50) — strong uptrend")
        elif indics["ema_9"] < indics["ema_21"] < indics["ema_50"]:
            reasons.append("All EMAs aligned bearish (9<21<50) — strong downtrend")

        return " | ".join(reasons)