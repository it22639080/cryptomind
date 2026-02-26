"""
predictor.py — LSTM Price Prediction Engine
============================================
Uses a 2-layer LSTM trained on sliding windows of normalized price data.
Model is trained on-the-fly from fetched history (no pre-training needed).
For production: save/load trained weights per coin with model.save().
"""

import numpy as np
import logging

logger = logging.getLogger(__name__)

# Try to import TensorFlow; fall back to a statistical model if unavailable
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping
    TF_AVAILABLE = True
    logger.info("TensorFlow loaded successfully")
except ImportError:
    TF_AVAILABLE = False
    logger.warning("TensorFlow not found — using statistical fallback predictor")


class LSTMPredictor:
    """
    Trains a small LSTM on recent price history and predicts future prices.

    Architecture:
        Input  → LSTM(64) → Dropout(0.2) → LSTM(32) → Dropout(0.2) → Dense(1)
    """

    WINDOW   = 14   # lookback window in days
    EPOCHS   = 50
    BATCH    = 16

    def predict(self, prices: list[float], days_ahead: int = 1) -> dict:
        """
        Args:
            prices:     List of daily closing prices (oldest → newest).
            days_ahead: How many days into the future to predict.

        Returns dict with keys:
            prediction, lower, upper, confidence, trend, trend_pct
        """
        prices = np.array(prices, dtype=np.float64)

        if TF_AVAILABLE and len(prices) >= self.WINDOW + 5:
            return self._lstm_predict(prices, days_ahead)
        else:
            return self._statistical_predict(prices, days_ahead)

    # ── LSTM path ──────────────────────────────────────────────────────────────

    def _lstm_predict(self, prices, days_ahead):
        # 1. Normalize
        p_min, p_max = prices.min(), prices.max()
        norm = (prices - p_min) / (p_max - p_min + 1e-9)

        # 2. Build sliding-window dataset
        X, y = [], []
        for i in range(len(norm) - self.WINDOW):
            X.append(norm[i : i + self.WINDOW])
            y.append(norm[i + self.WINDOW])
        X = np.array(X).reshape(-1, self.WINDOW, 1)
        y = np.array(y)

        # 3. Build & train model
        model = self._build_model()
        es = EarlyStopping(monitor="loss", patience=8, restore_best_weights=True)
        model.fit(X, y, epochs=self.EPOCHS, batch_size=self.BATCH,
                  verbose=0, callbacks=[es])

        # 4. Multi-step prediction
        window = norm[-self.WINDOW:].tolist()
        preds_norm = []
        for _ in range(days_ahead):
            inp = np.array(window[-self.WINDOW:]).reshape(1, self.WINDOW, 1)
            p   = float(model.predict(inp, verbose=0)[0][0])
            preds_norm.append(p)
            window.append(p)

        final_norm = preds_norm[-1]
        predicted  = final_norm * (p_max - p_min) + p_min

        # 5. Confidence interval (±1 std of recent residuals)
        residuals = self._get_residuals(model, X, y, p_min, p_max)
        std  = np.std(residuals) if len(residuals) else predicted * 0.03
        lower = predicted - 1.96 * std
        upper = predicted + 1.96 * std

        current = prices[-1]
        trend_pct = (predicted - current) / current * 100

        return {
            "prediction":  round(float(predicted), 2),
            "lower":       round(float(lower), 2),
            "upper":       round(float(upper), 2),
            "confidence":  self._confidence(residuals, current),
            "trend":       "UP" if predicted > current else "DOWN",
            "trend_pct":   round(float(trend_pct), 2),
        }

    def _build_model(self):
        model = Sequential([
            LSTM(64, return_sequences=True, input_shape=(self.WINDOW, 1)),
            Dropout(0.2),
            LSTM(32),
            Dropout(0.2),
            Dense(1),
        ])
        model.compile(optimizer="adam", loss="mse")
        return model

    def _get_residuals(self, model, X, y, p_min, p_max):
        try:
            preds = model.predict(X[-10:], verbose=0).flatten()
            actual = y[-10:]
            preds_real  = preds  * (p_max - p_min) + p_min
            actual_real = actual * (p_max - p_min) + p_min
            return np.abs(preds_real - actual_real)
        except Exception:
            return np.array([])

    def _confidence(self, residuals, current_price):
        if len(residuals) == 0:
            return 65
        mape = np.mean(residuals) / (current_price + 1e-9) * 100
        confidence = max(40, min(95, int(100 - mape * 2)))
        return confidence

    # ── Statistical fallback (no TensorFlow) ──────────────────────────────────

    def _statistical_predict(self, prices, days_ahead):
        """
        Ensemble of:
          - Exponential Weighted Moving Average (EWMA)
          - Linear regression on log-returns
          - Momentum factor
        """
        current = prices[-1]

        # EWMA forecast
        alpha  = 0.3
        ewma   = prices[0]
        for p in prices[1:]:
            ewma = alpha * p + (1 - alpha) * ewma
        ewma_pred = ewma

        # Log-return regression
        log_ret = np.diff(np.log(prices + 1e-9))
        mean_ret = np.mean(log_ret[-14:])
        reg_pred = current * np.exp(mean_ret * days_ahead)

        # Momentum
        momentum = (prices[-1] - prices[-min(7, len(prices))]) / prices[-min(7, len(prices))]
        mom_pred  = current * (1 + momentum * 0.5 * days_ahead)

        predicted  = (ewma_pred * 0.3 + reg_pred * 0.5 + mom_pred * 0.2)
        std        = np.std(prices[-14:]) if len(prices) >= 14 else current * 0.05
        trend_pct  = (predicted - current) / current * 100

        return {
            "prediction":  round(float(predicted), 2),
            "lower":       round(float(predicted - 1.96 * std), 2),
            "upper":       round(float(predicted + 1.96 * std), 2),
            "confidence":  68,
            "trend":       "UP" if predicted > current else "DOWN",
            "trend_pct":   round(float(trend_pct), 2),
        }