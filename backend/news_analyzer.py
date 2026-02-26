"""
news_analyzer.py — NLP Crypto News Impact Analyzer
====================================================
Uses Groq API (FREE — LLaMA 3.3 70B) for deep NLP sentiment analysis.
Get your free key at: https://console.groq.com
Falls back to keyword scoring if API key is not set.
"""

import re
import json
import logging
import requests

logger = logging.getLogger(__name__)

# Groq API constants
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL   = "llama-3.3-70b-versatile"   # Best free model on Groq


class NewsAnalyzer:

    BULLISH_KEYWORDS = [
        "approved", "etf", "adoption", "partnership", "launch", "upgrade",
        "bullish", "rally", "surge", "moon", "ath", "record", "invest",
        "institutional", "legal tender", "mainstream", "breakthrough",
        "integration", "listed", "supported", "whale", "accumulate"
    ]

    BEARISH_KEYWORDS = [
        "ban", "hack", "stolen", "crash", "fraud", "scam", "regulation",
        "lawsuit", "sec", "fine", "bearish", "dump", "sell-off", "fear",
        "collapse", "bankrupt", "insolvency", "delisted", "exploit",
        "vulnerability", "rug pull", "ponzi", "money laundering"
    ]

    def __init__(self, groq_key: str = None):
        self.groq_key = groq_key

    def analyze(self, headline: str, symbol: str = "BTC") -> dict:
        """
        Returns: sentiment, confidence, magnitude, impact_pct,
                 affected_coins, reasoning
        """
        if self.groq_key and self.groq_key != "YOUR_GROQ_API_KEY_HERE":
            result = self._groq_analyze(headline, symbol)
            if result:
                return result

        return self._keyword_analyze(headline, symbol)

    # ── Groq LLaMA 3 Analysis (FREE) ──────────────────────────────────────────

    def _groq_analyze(self, headline, symbol):
        prompt = f"""You are a crypto market analyst AI. Analyze this news and predict its market impact.

NEWS: "{headline}"
TARGET COIN: {symbol}

Respond ONLY with a valid JSON object in this exact format (no markdown, no extra text):
{{
  "sentiment": "BULLISH" or "BEARISH" or "NEUTRAL",
  "confidence": <integer 0-100>,
  "magnitude": "LOW" or "MEDIUM" or "HIGH" or "EXTREME",
  "impact_pct": <float, estimated % price change, negative means price drops>,
  "affected_coins": [<list of ticker symbols most affected, e.g. ["BTC","ETH"]>],
  "timeframe": "SHORT" or "MEDIUM" or "LONG",
  "reasoning": "<2-3 sentence analysis explaining your assessment>"
}}"""

        try:
            resp = requests.post(
                GROQ_API_URL,
                headers={
                    "Authorization": f"Bearer {self.groq_key}",
                    "Content-Type":  "application/json",
                },
                json={
                    "model":       GROQ_MODEL,
                    "messages":    [{"role": "user", "content": prompt}],
                    "max_tokens":  500,
                    "temperature": 0.3,   # low temp = more consistent JSON output
                },
                timeout=15,
            )
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"]

            # Strip any accidental markdown fences
            text = re.sub(r"```(?:json)?", "", text).strip()
            data = json.loads(text)

            return {
                "sentiment":      data.get("sentiment", "NEUTRAL"),
                "confidence":     int(data.get("confidence", 60)),
                "magnitude":      data.get("magnitude", "MEDIUM"),
                "impact_pct":     float(data.get("impact_pct", 0)),
                "affected_coins": data.get("affected_coins", [symbol]),
                "timeframe":      data.get("timeframe", "SHORT"),
                "reasoning":      data.get("reasoning", ""),
                "model":          GROQ_MODEL,
            }
        except Exception as e:
            logger.warning(f"Groq analysis failed: {e}")
            return None

    # ── Keyword Fallback ───────────────────────────────────────────────────────

    def _keyword_analyze(self, headline, symbol):
        lower = headline.lower()

        bull_hits = sum(1 for w in self.BULLISH_KEYWORDS if w in lower)
        bear_hits = sum(1 for w in self.BEARISH_KEYWORDS if w in lower)

        score = bull_hits - bear_hits

        if score >= 2:
            sentiment  = "BULLISH"
            impact_pct = min(15, score * 3.5)
        elif score <= -2:
            sentiment  = "BEARISH"
            impact_pct = max(-15, score * 3.5)
        else:
            sentiment  = "NEUTRAL"
            impact_pct = score * 1.0

        magnitude = "LOW"
        if abs(impact_pct) > 10:
            magnitude = "EXTREME"
        elif abs(impact_pct) > 6:
            magnitude = "HIGH"
        elif abs(impact_pct) > 3:
            magnitude = "MEDIUM"

        confidence = min(85, 50 + abs(score) * 10)

        # Infer affected coins from headline
        coin_map = {
            "bitcoin": "BTC", "ethereum": "ETH", "solana": "SOL",
            "bnb": "BNB", "xrp": "XRP", "ripple": "XRP",
            "cardano": "ADA", "dogecoin": "DOGE", "avalanche": "AVAX",
        }
        affected = [v for k, v in coin_map.items() if k in lower] or [symbol]

        reasoning_parts = []
        if bull_hits:
            reasoning_parts.append(f"Bullish signals: {bull_hits} positive keyword(s) detected")
        if bear_hits:
            reasoning_parts.append(f"Bearish signals: {bear_hits} negative keyword(s) detected")
        if not reasoning_parts:
            reasoning_parts.append("No strong directional signals found in headline")

        return {
            "sentiment":      sentiment,
            "confidence":     confidence,
            "magnitude":      magnitude,
            "impact_pct":     round(impact_pct, 2),
            "affected_coins": list(set(affected)),
            "timeframe":      "SHORT",
            "reasoning":      " | ".join(reasoning_parts),
        }