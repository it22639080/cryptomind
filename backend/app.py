"""
CryptoMind AI — Flask Backend API
==================================
Endpoints:
  GET  /api/prices              — ALL coin prices in ONE CoinGecko call (batch)
  GET  /api/price/<symbol>      — Single coin price (served from cache)
  GET  /api/history/<symbol>    — Historical OHLCV (cached 5 min)
  POST /api/predict             — LSTM price prediction
  POST /api/signal              — ML trading signal
  GET  /api/news/<symbol>       — Live crypto news (NewsAPI)
  POST /api/news/impact         — NLP sentiment + Groq LLaMA 3 analysis
  GET  /api/feargreed           — Fear & Greed index (cached 10 min)
  GET  /api/health              — Health check

Rate-limit fixes:
  - /api/prices fetches ALL coins in a SINGLE CoinGecko call
  - All CoinGecko responses are cached (prices: 60s, history: 5min)
  - Predict/signal reuse cached history instead of making fresh calls
"""

from flask import Flask, jsonify, request
from flask_cors import CORS
import numpy as np
import requests
import os
import time
import logging
from datetime import datetime

from predictor import LSTMPredictor
from signals import SignalGenerator
from news_analyzer import NewsAnalyzer

app = Flask(__name__)
CORS(app)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── API Keys ───────────────────────────────────────────────────────────────────
COINGECKO_BASE = "https://api.coingecko.com/api/v3"
NEWSAPI_KEY    = os.getenv("NEWSAPI_KEY",    "YOUR_NEWSAPI_KEY_HERE")
GROQ_KEY       = os.getenv("GROQ_API_KEY",   "YOUR_GROQ_API_KEY_HERE")
NEWSAPI_BASE   = "https://newsapi.org/v2"

# ── Coin mappings ──────────────────────────────────────────────────────────────
COIN_IDS = {
    "BTC":  "bitcoin",
    "ETH":  "ethereum",
    "SOL":  "solana",
    "BNB":  "binancecoin",
    "XRP":  "ripple",
    "ADA":  "cardano",
    "DOGE": "dogecoin",
    "AVAX": "avalanche-2",
    "DOT":  "polkadot",
    "MATIC":"matic-network",
    "LINK": "chainlink",
    "UNI":  "uniswap",
}

# Reverse map: coingecko_id → symbol
ID_TO_SYMBOL = {v: k for k, v in COIN_IDS.items()}

NEWSAPI_TERMS = {
    "BTC":  "Bitcoin",  "ETH":  "Ethereum", "SOL": "Solana",
    "BNB":  "Binance",  "XRP":  "XRP Ripple",
    "ADA":  "Cardano",  "DOGE": "Dogecoin", "AVAX": "Avalanche crypto",
}

# ── In-memory cache ────────────────────────────────────────────────────────────
# Structure: { key: {"data": ..., "ts": unix_timestamp} }
_cache = {}

CACHE_TTL = {
    "prices":   60,      # all prices refresh every 60 seconds
    "history":  300,     # chart history refreshes every 5 minutes
    "feargreed":600,     # fear & greed refreshes every 10 minutes
}

def cache_get(key):
    entry = _cache.get(key)
    if not entry:
        return None
    ttl_key = key.split(":")[0]          # e.g. "history:BTC:30" → "history"
    ttl     = CACHE_TTL.get(ttl_key, 60)
    if time.time() - entry["ts"] > ttl:
        return None                      # expired
    return entry["data"]

def cache_set(key, data):
    _cache[key] = {"data": data, "ts": time.time()}

# ── Lazy ML components ─────────────────────────────────────────────────────────
_predictor     = None
_signal_gen    = None
_news_analyzer = None

def get_predictor():
    global _predictor
    if _predictor is None:
        _predictor = LSTMPredictor()
    return _predictor

def get_signal_gen():
    global _signal_gen
    if _signal_gen is None:
        _signal_gen = SignalGenerator()
    return _signal_gen

def get_news_analyzer():
    global _news_analyzer
    if _news_analyzer is None:
        _news_analyzer = NewsAnalyzer(groq_key=GROQ_KEY)
    return _news_analyzer


# ═══════════════════════════════════════════════════════════════════════════════
#  BATCH PRICES — single CoinGecko call for ALL coins  ← KEY FIX
# ═══════════════════════════════════════════════════════════════════════════════

def _fetch_all_prices():
    """
    Fetches prices for every coin in COIN_IDS with ONE API call.
    CoinGecko /simple/price supports comma-separated ids.
    Result is cached for CACHE_TTL['prices'] seconds.
    """
    cached = cache_get("prices")
    if cached:
        logger.info("Prices served from cache")
        return cached

    ids_param = ",".join(COIN_IDS.values())   # "bitcoin,ethereum,solana,..."
    try:
        resp = requests.get(
            f"{COINGECKO_BASE}/simple/price",
            params={
                "ids":                  ids_param,
                "vs_currencies":        "usd",
                "include_24hr_change":  "true",
                "include_24hr_vol":     "true",
                "include_market_cap":   "true",
                "include_last_updated_at": "true",
            },
            timeout=10,
        )
        resp.raise_for_status()
        raw = resp.json()

        # Restructure to { "BTC": {...}, "ETH": {...}, ... }
        result = {}
        for symbol, coin_id in COIN_IDS.items():
            d = raw.get(coin_id, {})
            if not d:
                continue
            result[symbol] = {
                "symbol":       symbol,
                "price_usd":    d.get("usd", 0),
                "change_24h":   d.get("usd_24h_change", 0),
                "volume_24h":   d.get("usd_24h_vol", 0),
                "market_cap":   d.get("usd_market_cap", 0),
                "last_updated": d.get("last_updated_at", 0),
            }

        cache_set("prices", result)
        logger.info(f"Prices fetched from CoinGecko — {len(result)} coins in 1 call")
        return result

    except requests.RequestException as e:
        logger.error(f"CoinGecko batch price error: {e}")
        # Return stale cache if available (even if expired) — better than nothing
        stale = _cache.get("prices")
        return stale["data"] if stale else {}


@app.route("/api/prices", methods=["GET"])
def get_all_prices():
    """Returns all coin prices in one response — called once by the frontend."""
    data = _fetch_all_prices()
    if not data:
        return jsonify({"error": "Could not fetch prices from CoinGecko"}), 502
    return jsonify(data)


@app.route("/api/price/<symbol>", methods=["GET"])
def get_price(symbol):
    """Returns a single coin's price, served from the batch cache."""
    symbol = symbol.upper()
    if symbol not in COIN_IDS:
        return jsonify({"error": f"Unknown symbol: {symbol}"}), 400

    all_prices = _fetch_all_prices()
    coin = all_prices.get(symbol)
    if not coin:
        return jsonify({"error": f"Price not available for {symbol}"}), 502
    return jsonify(coin)


# ═══════════════════════════════════════════════════════════════════════════════
#  HISTORY — cached per coin+days
# ═══════════════════════════════════════════════════════════════════════════════

def _fetch_history(symbol, days):
    """Fetches historical data for one coin, cached for 5 minutes."""
    cache_key = f"history:{symbol}:{days}"
    cached = cache_get(cache_key)
    if cached:
        logger.info(f"History {symbol}/{days}d served from cache")
        return cached

    coin_id = COIN_IDS.get(symbol)
    if not coin_id:
        return None

    try:
        resp = requests.get(
            f"{COINGECKO_BASE}/coins/{coin_id}/market_chart",
            params={"vs_currency": "usd", "days": days, "interval": "daily"},
            timeout=10,
        )
        resp.raise_for_status()
        raw = resp.json()
        result = {
            "symbol":  symbol,
            "days":    days,
            "prices":  [[p[0], p[1]] for p in raw["prices"]],
            "volumes": [[v[0], v[1]] for v in raw["total_volumes"]],
        }
        cache_set(cache_key, result)
        logger.info(f"History {symbol}/{days}d fetched from CoinGecko")
        return result

    except requests.RequestException as e:
        logger.error(f"CoinGecko history error: {e}")
        stale = _cache.get(cache_key)
        return stale["data"] if stale else None


@app.route("/api/history/<symbol>", methods=["GET"])
def get_history(symbol):
    symbol = symbol.upper()
    days   = request.args.get("days", 30, type=int)

    if symbol not in COIN_IDS:
        return jsonify({"error": f"Unknown symbol: {symbol}"}), 400

    result = _fetch_history(symbol, days)
    if not result:
        return jsonify({"error": "Failed to fetch history"}), 502
    return jsonify(result)


# ═══════════════════════════════════════════════════════════════════════════════
#  PREDICTION — reuses cached history
# ═══════════════════════════════════════════════════════════════════════════════

@app.route("/api/predict", methods=["POST"])
def predict_price():
    body   = request.get_json()
    symbol = body.get("symbol", "BTC").upper()
    days   = body.get("days_ahead", 1)

    if symbol not in COIN_IDS:
        return jsonify({"error": f"Unknown symbol: {symbol}"}), 400

    # Pull from cache first; if missing, fetch (uses only 1 API call)
    hist = _fetch_history(symbol, 60)
    if not hist:
        return jsonify({"error": "Could not fetch price history"}), 502

    prices = [p[1] for p in hist["prices"]]

    predictor = get_predictor()
    result    = predictor.predict(prices, days_ahead=days)

    return jsonify({
        "symbol":          symbol,
        "current_price":   prices[-1],
        "predicted_price": result["prediction"],
        "lower_bound":     result["lower"],
        "upper_bound":     result["upper"],
        "confidence":      result["confidence"],
        "trend":           result["trend"],
        "trend_pct":       result["trend_pct"],
        "model":           "LSTM (TensorFlow)",
        "generated_at":    datetime.utcnow().isoformat(),
    })


# ═══════════════════════════════════════════════════════════════════════════════
#  TRADING SIGNAL — reuses cached history
# ═══════════════════════════════════════════════════════════════════════════════

@app.route("/api/signal", methods=["POST"])
def trading_signal():
    body   = request.get_json()
    symbol = body.get("symbol", "BTC").upper()

    if symbol not in COIN_IDS:
        return jsonify({"error": f"Unknown symbol: {symbol}"}), 400

    # Reuse cached 90-day history — no extra API call if already cached
    hist = _fetch_history(symbol, 90)
    if not hist:
        return jsonify({"error": "Could not fetch price history"}), 502

    prices  = np.array([p[1] for p in hist["prices"]])
    volumes = np.array([v[1] for v in hist["volumes"]])

    gen    = get_signal_gen()
    result = gen.generate(prices, volumes)

    return jsonify({
        "symbol":       symbol,
        "signal":       result["signal"],
        "confidence":   result["confidence"],
        "indicators":   result["indicators"],
        "entry":        result["entry"],
        "stop_loss":    result["stop_loss"],
        "take_profit":  result["take_profit"],
        "reasoning":    result["reasoning"],
        "generated_at": datetime.utcnow().isoformat(),
    })


# ═══════════════════════════════════════════════════════════════════════════════
#  AI ANALYSIS — Groq LLaMA 3 called from backend (key never exposed to browser)
# ═══════════════════════════════════════════════════════════════════════════════

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL   = "llama-3.3-70b-versatile"

@app.route("/api/analyze", methods=["POST"])
def analyze():
    """
    Generic Groq analysis endpoint.
    Frontend sends a prompt → backend calls Groq with env key → returns text.
    The GROQ_API_KEY never leaves the server — never in browser, never in HTML.

    Expects JSON: { "prompt": "..." }
    Returns:      { "text": "..." }
    """
    body   = request.get_json()
    prompt = body.get("prompt", "").strip()

    if not prompt:
        return jsonify({"error": "No prompt provided"}), 400

    if not GROQ_KEY or GROQ_KEY == "YOUR_GROQ_API_KEY_HERE":
        return jsonify({"error": "GROQ_API_KEY not configured on server"}), 503

    try:
        resp = requests.post(
            GROQ_API_URL,
            headers={
                "Authorization": f"Bearer {GROQ_KEY}",
                "Content-Type":  "application/json",
            },
            json={
                "model":       GROQ_MODEL,
                "messages":    [{"role": "user", "content": prompt}],
                "max_tokens":  600,
                "temperature": 0.5,
            },
            timeout=20,
        )
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"]
        return jsonify({"text": text, "model": GROQ_MODEL})

    except requests.RequestException as e:
        logger.error(f"Groq API error: {e}")
        return jsonify({"error": "Groq API call failed", "detail": str(e)}), 502


# ═══════════════════════════════════════════════════════════════════════════════
#  NEWS ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════

@app.route("/api/news/<symbol>", methods=["GET"])
def get_news(symbol):
    symbol = symbol.upper()
    query  = NEWSAPI_TERMS.get(symbol, symbol)
    limit  = request.args.get("limit", 10, type=int)

    try:
        resp = requests.get(
            f"{NEWSAPI_BASE}/everything",
            params={
                "q":        query,   "language": "en",
                "sortBy":   "publishedAt",
                "pageSize": limit,   "apiKey":   NEWSAPI_KEY,
            },
            timeout=10,
        )
        resp.raise_for_status()
        articles = resp.json().get("articles", [])
        return jsonify({
            "symbol":   symbol,
            "count":    len(articles),
            "articles": [
                {
                    "title":        a["title"],
                    "source":       a["source"]["name"],
                    "url":          a["url"],
                    "published_at": a["publishedAt"],
                    "description":  a.get("description", ""),
                }
                for a in articles
            ],
        })
    except requests.RequestException as e:
        logger.error(f"NewsAPI error: {e}")
        return jsonify({"error": "Failed to fetch news"}), 502


@app.route("/api/news/impact", methods=["POST"])
def news_impact():
    body     = request.get_json()
    headline = body.get("headline", "")
    symbol   = body.get("symbol", "BTC").upper()

    if not headline:
        return jsonify({"error": "No headline provided"}), 400

    analyzer = get_news_analyzer()
    result   = analyzer.analyze(headline, symbol)

    return jsonify({
        "symbol":         symbol,
        "headline":       headline,
        "sentiment":      result["sentiment"],
        "confidence":     result["confidence"],
        "magnitude":      result["magnitude"],
        "impact_pct":     result["impact_pct"],
        "affected_coins": result["affected_coins"],
        "reasoning":      result["reasoning"],
        "generated_at":   datetime.utcnow().isoformat(),
    })


# ═══════════════════════════════════════════════════════════════════════════════
#  FEAR & GREED — cached 10 min
# ═══════════════════════════════════════════════════════════════════════════════

@app.route("/api/feargreed", methods=["GET"])
def fear_greed():
    cached = cache_get("feargreed")
    if cached:
        return jsonify(cached)
    try:
        resp = requests.get("https://api.alternative.me/fng/?limit=1", timeout=8)
        resp.raise_for_status()
        entry = resp.json()["data"][0]
        result = {
            "value":     int(entry["value"]),
            "label":     entry["value_classification"],
            "timestamp": entry["timestamp"],
        }
        cache_set("feargreed", result)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 502


# ═══════════════════════════════════════════════════════════════════════════════
#  CACHE STATUS — useful for debugging
# ═══════════════════════════════════════════════════════════════════════════════

@app.route("/api/cache", methods=["GET"])
def cache_status():
    now = time.time()
    status = {}
    for key, entry in _cache.items():
        ttl_key = key.split(":")[0]
        ttl     = CACHE_TTL.get(ttl_key, 60)
        age     = int(now - entry["ts"])
        status[key] = {
            "age_seconds": age,
            "expires_in":  max(0, ttl - age),
            "status":      "fresh" if age < ttl else "stale",
        }
    return jsonify({"cache_entries": len(status), "entries": status})


# ═══════════════════════════════════════════════════════════════════════════════
#  HEALTH CHECK
# ═══════════════════════════════════════════════════════════════════════════════

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status":        "ok",
        "time":          datetime.utcnow().isoformat(),
        "cache_entries": len(_cache),
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000, host="0.0.0.0")