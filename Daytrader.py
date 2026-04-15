"""
Kalshi Bitcoin 15-Minute Binary Options Bot
============================================
Strategy: momentum wave riding on cheap (15-35 cent) contracts.
  - Market prices aggressive-trend contracts at 15-35 cents (consensus says unlikely)
  - Our momentum model detects when the "unlikely" side is actually 35-50% probable
  - Asymmetric payoff: risk $0.15-0.35 to win $0.70-0.85 per contract
  - Only enter when: contract in price zone AND model shows strong momentum signal

Unicode fix: logger uses UTF-8, all arrow/box chars replaced with ASCII.
""" 

import os
import sys
import time
import json
import logging
import hmac
import hashlib
import base64
import textwrap
import platform
import subprocess
import ctypes

try:
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding as asym_padding
    from cryptography.hazmat.backends import default_backend
    RSA_AVAILABLE = True
except ImportError:
    RSA_AVAILABLE = False
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from enum import Enum

import requests
import threading
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score
import ta

try:
    from dotenv import load_dotenv
    # Explicitly load .env from the same directory as this script file.
    # Plain load_dotenv() uses the working directory, which fails if you
    # run the script from a different folder (e.g. python Scripts/Kalshi/kalshi_bot.py).
    _env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    load_dotenv(_env_path)
except ImportError:
    pass

try:
    import colorama
    from colorama import Fore, Style
    colorama.init()
    COLORS_ENABLED = True
except ImportError:
    COLORS_ENABLED = False

# ── Timezone helper — stdlib zoneinfo (3.9+), pytz as fallback ───────────────
try:
    from zoneinfo import ZoneInfo
    _TZ_EASTERN = ZoneInfo("America/New_York")
except ImportError:
    try:
        import pytz as _pytz
        _TZ_EASTERN = _pytz.timezone("US/Eastern")
    except ImportError:
        _TZ_EASTERN = None

def _to_est(dt: datetime) -> datetime:
    """Convert a UTC-aware datetime to Eastern time."""
    if _TZ_EASTERN is None:
        return dt
    return dt.astimezone(_TZ_EASTERN)

def _est_str(dt: datetime) -> str:
    """Return a human-readable Eastern time string, e.g. '10:32 AM EST'."""
    est = _to_est(dt)
    suffix = "EDT" if est.utcoffset().seconds < 18000 else "EST"  # DST check
    return est.strftime(f"%I:%M %p {suffix}")

# ── Colorama helpers so every usage is guarded ────────────────────────────────

def _green(s: str) -> str:
    return f"{Fore.GREEN}{s}{Style.RESET_ALL}" if COLORS_ENABLED else s

def _red(s: str) -> str:
    return f"{Fore.RED}{s}{Style.RESET_ALL}" if COLORS_ENABLED else s

def _yellow(s: str) -> str:
    return f"{Fore.YELLOW}{s}{Style.RESET_ALL}" if COLORS_ENABLED else s


# ── Config ────────────────────────────────────────────────────────────────────

def _env_float(key: str, default: float) -> float:
    try:    return float(os.getenv(key, str(default)))
    except: return default

def _env_int(key: str, default: int) -> int:
    try:    return int(os.getenv(key, str(default)))
    except: return default

def _env_bool(key: str, default: bool) -> bool:
    v = os.getenv(key)
    if v is None: return default
    return v.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Config:
    KALSHI_API_KEY:     str   = field(default_factory=lambda: os.getenv("KALSHI_API_KEY", ""))
    KALSHI_PRIVATE_KEY: str   = field(default_factory=lambda: os.getenv("KALSHI_PRIVATE_KEY", ""))

    # ── Entry filter ───────────────────────────────────────────────────────────
    CONTRACT_PRICE_MIN: float = field(default_factory=lambda: _env_float("CONTRACT_PRICE_MIN", 0.20))
    CONTRACT_PRICE_MAX: float = field(default_factory=lambda: _env_float("CONTRACT_PRICE_MAX", 0.25))
    # MAX_MARKET_PRICE_PCT: the OPPOSITE side's market price must be below this.
    # When we BUY NO, YES ask must be <= this. When we BUY YES, NO ask must be <= this.
    # A YES ask of 84% means the market is nearly certain — buying NO at 19% is fighting
    # a resolved contract. 0.70 = skip any entry where the other side is priced above 70%.
    # Set to 1.0 to disable. Live session data confirmed 70% as the right threshold.
    MAX_MARKET_PRICE_PCT: float = field(default_factory=lambda: _env_float("MAX_MARKET_PRICE_PCT", 0.70))
    MIN_MODEL_PROB:     float = field(default_factory=lambda: _env_float("MIN_MODEL_PROB",     0.35))
    MIN_EV_EDGE:        float = field(default_factory=lambda: _env_float("MIN_EV_EDGE",        0.10))
    MIN_MOMENTUM_SCORE: float = field(default_factory=lambda: _env_float("MIN_MOMENTUM_SCORE", 0.67))
    LAST_ENTRY_CUTOFF:  int   = field(default_factory=lambda: _env_int(  "LAST_ENTRY_CUTOFF",  5))
    # ENTRY_OPEN_CUTOFF : ignore the first N minutes of a fresh window.
    # Lets momentum establish before committing. 0 = enter immediately (old behaviour).
    # Example: 2 means no entries until at least 2 min of the candle have printed.
    ENTRY_OPEN_CUTOFF:  int   = field(default_factory=lambda: _env_int(  "ENTRY_OPEN_CUTOFF",  0))

    # ── Poll rate (live mode) ─────────────────────────────────────────────────
    # Tiered so the bot reacts quickly when entry is actually possible.
    #   POLL_FAST      : seconds between checks inside the action zone
    #   POLL_IDLE      : seconds between checks outside the action zone
    #   POLL_DONE      : sleep after a trade — skips to next window
    #   POLL_ZONE_MINS : window opens its action zone when <= this many minutes remain.
    #                    Must be > LAST_ENTRY_CUTOFF. Default 12 = enter between
    #                    minutes 3 and 10 of each window (with default cutoffs).
    POLL_FAST:      int = field(default_factory=lambda: _env_int("POLL_FAST",      5))
    POLL_IDLE:      int = field(default_factory=lambda: _env_int("POLL_IDLE",      20))
    POLL_DONE:      int = field(default_factory=lambda: _env_int("POLL_DONE",      60))
    POLL_ZONE_MINS: int = field(default_factory=lambda: _env_int("POLL_ZONE_MINS", 12))

    # ── Fees ──────────────────────────────────────────────────────────────────
    FEE_PER_CONTRACT:   float = field(default_factory=lambda: _env_float("FEE_PER_CONTRACT", 0.02))

    # ── Take profit — trailing ────────────────────────────────────────────────
    TAKE_PROFIT_MULT:   float = field(default_factory=lambda: _env_float("TAKE_PROFIT_MULT", 3.5))
    TRAIL_PCT:          float = field(default_factory=lambda: _env_float("TRAIL_PCT",        0.12))
    TRAIL_MIN_GAIN:     float = field(default_factory=lambda: _env_float("TRAIL_MIN_GAIN",   2.00))
    STOP_LOSS_ENABLED:  bool  = field(default_factory=lambda: _env_bool( "STOP_LOSS_ENABLED", False))

    # ── Expiry salvage (downside exit) ────────────────────────────────────────
    # When a position is clearly losing near expiry, sell to recover residual value
    # rather than holding to guaranteed zero. Binary contracts expire worthless so
    # every cent recovered from a losing position is pure improvement.
    #
    # SALVAGE_PCT        : sell if contract price drops below this % of entry.
    #                      0.40 = sell when contract worth <40% of what we paid.
    #                      At sensitivity=10c/%: fires when BTC moved ~1.2% against us.
    # SALVAGE_MIN_MINUTES: only allow salvage exit when window has <= this many
    #                      minutes left. Prevents cutting early momentum reversals.
    #                      4 min left = ~25% of the 15-min window remains.
    SALVAGE_PCT:         float = field(default_factory=lambda: _env_float("SALVAGE_PCT",         0.40))
    SALVAGE_MIN_MINUTES: int   = field(default_factory=lambda: _env_int(  "SALVAGE_MIN_MINUTES", 4))


    # ── Volume / liquidity filter (backtest) ─────────────────────────────────────
    # In live mode the real Kalshi order book is used instead (see BOOK_ fields).
    # vol_surge vs Binance 20-bar avg is retained only for the backtest filter.
    VOLUME_FILTER:    bool  = field(default_factory=lambda: _env_bool( "VOLUME_FILTER",    True))
    MIN_VOLUME_SURGE: float = field(default_factory=lambda: _env_float("MIN_VOLUME_SURGE", 0.30))

    # ── Kalshi order book quality (live mode) ─────────────────────────────────
    # MAX_SPREAD_CENTS : reject if YES_ask - YES_bid is wider than N cents.
    #                    Tight spread = liquid book. 8c is a reasonable ceiling
    #                    for a 20-27c contract (gives ~30% relative spread max).
    # MIN_BOOK_DEPTH   : reject if fewer than N contracts sit at the best ask
    #                    on the side we want to buy. 1 = just needs to be fillable.
    MAX_SPREAD_CENTS: int = field(default_factory=lambda: _env_int("MAX_SPREAD_CENTS", 8))
    MIN_BOOK_DEPTH:   int = field(default_factory=lambda: _env_int("MIN_BOOK_DEPTH",   1))

    MAX_ENTRIES_PER_WINDOW: int = field(default_factory=lambda: _env_int("MAX_ENTRIES_PER_WINDOW", 2))

    # ── Payout ────────────────────────────────────────────────────────────────
    CONTRACT_PAYOUT:    float = field(default_factory=lambda: _env_float("CONTRACT_PAYOUT", 1.0))

    # ── Kelly position sizing ─────────────────────────────────────────────────
    KELLY_FRACTION:     float = field(default_factory=lambda: _env_float("KELLY_FRACTION", 0.50))
    MAX_RISK_PCT:       float = field(default_factory=lambda: _env_float("MAX_RISK_PCT",   0.04))
    MIN_RISK_PCT:       float = field(default_factory=lambda: _env_float("MIN_RISK_PCT",   0.005))

    # ── EV-scaled sizing ──────────────────────────────────────────────────────
    # High-edge setups get more contracts by lifting both the Kelly multiplier
    # and the risk cap proportionally to fee-adjusted EV edge.
    #
    # EV_SCALE_MIN_EDGE : EV at or below this gets no bonus (= MIN_EV_EDGE)
    # EV_SCALE_MAX_EDGE : EV at or above this gets the full bonus (diminishing returns above)
    # EV_SCALE_KELLY    : max Kelly multiplier boost at full EV  (1.5 = 50% more contracts)
    # EV_SCALE_CAP      : max risk-pct cap at full EV           (0.07 = 7% vs normal 4%)
    EV_SCALE_MIN_EDGE:  float = field(default_factory=lambda: _env_float("EV_SCALE_MIN_EDGE", 0.10))
    EV_SCALE_MAX_EDGE:  float = field(default_factory=lambda: _env_float("EV_SCALE_MAX_EDGE", 0.50))
    EV_SCALE_KELLY:     float = field(default_factory=lambda: _env_float("EV_SCALE_KELLY",    1.50))
    EV_SCALE_CAP:       float = field(default_factory=lambda: _env_float("EV_SCALE_CAP",      0.06))

    # ── Drawdown circuit breaker ───────────────────────────────────────────────
    CB_TIER1:           float = field(default_factory=lambda: _env_float("CB_TIER1",  0.13))
    CB_TIER2:           float = field(default_factory=lambda: _env_float("CB_TIER2",  0.17))
    CB_TIER3:           float = field(default_factory=lambda: _env_float("CB_TIER3",  0.25))
    CB_SCALE1:          float = field(default_factory=lambda: _env_float("CB_SCALE1", 0.50))
    CB_SCALE2:          float = field(default_factory=lambda: _env_float("CB_SCALE2", 0.25))

    INITIAL_BALANCE:    float = field(default_factory=lambda: _env_float("INITIAL_BALANCE", 1000.0))

    # ── Hold quality model ────────────────────────────────────────────────────
    HQ_MIN_PROB:        float = field(default_factory=lambda: _env_float("HQ_MIN_PROB",   0.40))
    HQ_MIN_TRADES:      int   = field(default_factory=lambda: _env_int(  "HQ_MIN_TRADES", 30))

    # ── Live trading safety ───────────────────────────────────────────────────
    MAX_DAILY_LOSS_PCT: float = field(default_factory=lambda: _env_float("MAX_DAILY_LOSS_PCT", 0.10))
    MAX_POSITIONS:      int   = field(default_factory=lambda: _env_int(  "MAX_POSITIONS",      3))
    # MAX_CONTRACTS: hard ceiling per trade -- Kalshi book depth is 500-2000 contracts.
    # Without this, Kelly compounding produces 100k+ contract orders that never fill.
    MAX_CONTRACTS:      int   = field(default_factory=lambda: _env_int(  "MAX_CONTRACTS",      75))

    MIN_TRAIN_SAMPLES:  int   = 200
    TRADE_HISTORY:      str   = "kalshi_trades.json"
    KALSHI_BASE_URL:    str   = "https://api.elections.kalshi.com/trade-api/v2"
    KALSHI_BTC_SERIES:  str   = "KXBTC15M"   # confirmed correct series ticker


class PositionType(Enum):
    YES  = "YES"
    NO   = "NO"
    NONE = "NONE"


# ── Sleep blocker ─────────────────────────────────────────────────────────────

class SleepBlocker:
    """
    Prevents the OS from sleeping while the bot is running.
      Windows : SetThreadExecutionState (no external dependency).
      macOS   : spawns `caffeinate` subprocess.
      Linux   : spawns `systemd-inhibit` if available, otherwise no-op.
    Used as a context manager in run_live():
        with SleepBlocker():
            ...
    """

    def __init__(self):
        self._proc   = None
        self._active = False

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.stop()

    def start(self):
        system = platform.system()
        try:
            if system == "Windows":
                # ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000003)
                self._active = True
                print(_green("[SleepBlocker] Windows sleep prevention active."), flush=True)
            elif system == "Darwin":
                self._proc = subprocess.Popen(
                    ["caffeinate", "-dims"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                self._active = True
                print(_green("[SleepBlocker] macOS caffeinate running."), flush=True)
            elif system == "Linux":
                self._proc = subprocess.Popen(
                    ["systemd-inhibit", "--what=sleep:idle",
                     "--who=KalshiBot", "--why=Trading bot active",
                     "--mode=block", "sleep", "infinity"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                self._active = True
                print(_green("[SleepBlocker] Linux systemd-inhibit running."), flush=True)
        except Exception as e:
            print(_yellow(f"[SleepBlocker] Could not prevent sleep: {e}"), flush=True)

    def stop(self):
        try:
            if platform.system() == "Windows" and self._active:
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            if self._proc is not None:
                self._proc.terminate()
                self._proc.wait(timeout=3)
        except Exception:
            pass
        self._active = False
        self._proc   = None


# ── Logger ────────────────────────────────────────────────────────────────────

class KalshiLogger:
    def __init__(self):
        self.logger = logging.getLogger("KalshiBot")
        self.logger.setLevel(logging.INFO)
        self.logger.handlers = []

        # Console only — no log file written to disk.
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except AttributeError:
            pass

        fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        ch  = logging.StreamHandler(sys.stdout)
        ch.setFormatter(fmt)
        self.logger.addHandler(ch)

    def info(self, msg: str):    self.logger.info(msg)
    def warning(self, msg: str): print(_yellow(f"\n[WARN] {msg}"), flush=True)
    def error(self, msg: str):   print(_red(f"\n[ERR] {msg}"), flush=True)

    def success(self, msg: str):
        print(_green(f"\n[OK] {msg}"), flush=True)


# ── Data ──────────────────────────────────────────────────────────────────────

class BinanceData:
    """
    Fetches BTC/USDT 15-minute candles from public REST APIs.
    No API key required. Tries in order:
      1. api.binance.us  (US users - same format as global Binance)
      2. api.binance.com (international)
      3. api.kraken.com  (backup - different format, parsed separately)
    """

    BINANCE_HOSTS = [
        "https://api.binance.us",   # US-legal endpoint (451-free)
        "https://api.binance.com",  # international
    ]

    def __init__(self, logger: KalshiLogger):
        self.logger       = logger
        self._working_url = None   # cached after successful test

    def test_connection(self) -> bool:
        """Try each host in order, cache the first that responds."""
        for host in self.BINANCE_HOSTS:
            try:
                resp = requests.get(f"{host}/api/v3/ping", timeout=6)
                if resp.status_code == 200:
                    self._working_url = host
                    self.logger.info(f"Binance connected via {host} (no key required)")
                    return True
                self.logger.info(f"{host} ping -> HTTP {resp.status_code}, trying next...")
            except Exception as e:
                self.logger.info(f"{host} unreachable: {e}, trying next...")

        # Kraken fallback check
        try:
            resp = requests.get("https://api.kraken.com/0/public/Time", timeout=6)
            if resp.status_code == 200:
                self._working_url = "kraken"
                self.logger.info("Binance blocked - falling back to Kraken public API")
                return True
        except Exception:
            pass

        self.logger.warning(
            "All market data sources unreachable. Running on simulated data.\n"
            "  If on a corporate/restricted network, try a personal connection."
        )
        return False

    def get_candles(self, days: int = 10, quiet: bool = False) -> pd.DataFrame:
        url = self._working_url or self.BINANCE_HOSTS[0]

        if url == "kraken":
            return self._get_kraken(days, quiet=quiet)

        try:
            end_ms   = int(datetime.now(timezone.utc).timestamp() * 1000)
            start_ms = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp() * 1000)

            all_candles = []
            batch_start = start_ms

            while batch_start < end_ms:
                resp = requests.get(
                    f"{url}/api/v3/klines",
                    params={
                        "symbol":    "BTCUSDT",
                        "interval":  "15m",
                        "startTime": batch_start,
                        "endTime":   end_ms,
                        "limit":     1000,
                    },
                    timeout=20,
                )
                if resp.status_code == 451:
                    self.logger.warning(f"{url} returned 451 (geo-blocked) - trying Kraken")
                    return self._get_kraken(days)
                resp.raise_for_status()
                batch = resp.json()
                if not batch:
                    break
                all_candles.extend(batch)
                batch_start = batch[-1][0] + 1
                if len(batch) < 1000:
                    break

            if len(all_candles) < 50:
                self.logger.warning(
                    f"Only {len(all_candles)} candles from {url} - using simulated data"
                )
                return self._generate_realistic_data(days)

            df = pd.DataFrame(all_candles, columns=[
                "open_time", "open", "high", "low", "close", "volume",
                "close_time", "quote_volume", "trades",
                "taker_buy_base", "taker_buy_quote", "ignore"
            ])
            df = df[["open_time", "open", "high", "low", "close", "volume"]].copy()
            df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
            df = df.set_index("open_time")
            for col in ["open", "high", "low", "close", "volume"]:
                df[col] = df[col].astype(float)
            df.sort_index(inplace=True)

            if not quiet:
                self.logger.info(
                    f"Loaded {len(df)} real BTCUSDT candles ({days}d 15-min) from {url}"
                )
            return df

        except Exception as e:
            self.logger.error(f"Fetch failed ({url}): {e} - using simulated data")
            return self._generate_realistic_data(days)

    def _get_kraken(self, days: int, quiet: bool = False) -> pd.DataFrame:
        """Kraken public OHLC as final fallback - XBT/USD, 15-min interval."""
        try:
            since = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp())
            resp  = requests.get(
                "https://api.kraken.com/0/public/OHLC",
                params={"pair": "XBTUSD", "interval": 15, "since": since},
                timeout=20,
            )
            resp.raise_for_status()
            result = resp.json()
            if result.get("error"):
                raise ValueError(f"Kraken error: {result['error']}")

            # Kraken returns {'result': {'XXBTZUSD': [[time, open, high, low, close, vwap, vol, count]]}}
            pair_data = list(result["result"].values())[0]
            df = pd.DataFrame(pair_data, columns=[
                "time", "open", "high", "low", "close", "vwap", "volume", "count"
            ])
            df["time"] = pd.to_datetime(df["time"].astype(int), unit="s", utc=True)
            df = df.set_index("time")
            for col in ["open", "high", "low", "close", "volume"]:
                df[col] = df[col].astype(float)
            df.sort_index(inplace=True)

            if len(df) < 50:
                self.logger.warning(f"Kraken returned only {len(df)} candles - using simulated data")
                return self._generate_realistic_data(days)

            if not quiet:
                self.logger.info(f"Loaded {len(df)} real XBTUSD candles ({days}d 15-min) from Kraken")
            return df

        except Exception as e:
            self.logger.error(f"Kraken fetch failed: {e} - using simulated data")
            return self._generate_realistic_data(days)

    def _generate_realistic_data(self, days: int) -> pd.DataFrame:
        """Fallback simulated data if Binance is unreachable."""
        np.random.seed(42)
        periods    = days * 24 * 4
        initial    = 65000
        annual_vol = 0.60
        drift      = 0.0001
        dt         = 1 / (365 * 24 * 4)
        vol_15min  = annual_vol * np.sqrt(dt)

        returns = np.random.normal(drift * dt, vol_15min, periods)
        for i in range(1, periods):
            if abs(returns[i - 1]) > 2 * vol_15min:
                returns[i] *= 1.5

        prices = initial * np.exp(np.cumsum(returns))
        idx    = pd.date_range(end=datetime.now(timezone.utc), periods=periods, freq="15min", tz="UTC")

        return pd.DataFrame({
            "open":   prices * (1 + np.random.normal(0, 0.0005, periods)),
            "high":   prices * (1 + abs(np.random.normal(0, 0.001, periods))),
            "low":    prices * (1 - abs(np.random.normal(0, 0.001, periods))),
            "close":  prices,
            "volume": np.random.lognormal(10, 1, periods),
        }, index=idx)


# ── Predictor ─────────────────────────────────────────────────────────────────

class RobustPredictor:
    """
    Wave-riding edition: features tuned for momentum detection rather than
    50/50 directional calls. Goal is identifying when the market is underpricing
    a move (contract at 15-30c but true prob 35-50%).
    """

    FEATURE_NAMES = [
        "returns", "range", "body",
        "sma_ratio", "ema_ratio",
        "rsi_14", "macd",
        "atr_ratio",
        # Momentum-specific additions
        "consec_dir",     # consecutive candles in same direction (-N to +N)
        "vol_surge",      # volume vs 20-period average
        "body_expansion", # body growing (momentum accelerating)?
        "rsi_slope",      # RSI trending up or down over last 3 bars
    ]

    def __init__(self, config: Config, logger: KalshiLogger):
        self.config       = config
        self.logger       = logger
        self.model        = None
        self.feature_cols = self.FEATURE_NAMES[:]

    def _compute_features(self, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        d["returns"]   = d["close"].pct_change()
        d["range"]     = (d["high"] - d["low"]) / d["close"]
        d["body"]      = abs(d["close"] - d["open"]) / d["close"]
        d["sma_ratio"] = d["close"] / ta.trend.sma_indicator(d["close"], window=20)
        d["ema_ratio"] = d["close"] / ta.trend.ema_indicator(d["close"], window=12)
        d["rsi_14"]    = ta.momentum.rsi(d["close"], window=14)
        d["macd"]      = ta.trend.macd_diff(d["close"])
        d["atr_ratio"] = (
            ta.volatility.average_true_range(d["high"], d["low"], d["close"]) / d["close"]
        )

        # Consecutive same-direction candles (+3 = 3 up, -3 = 3 down)
        direction = np.sign(d["close"] - d["open"])
        consec = []
        count  = 0
        prev   = 0
        for v in direction:
            if v == prev and v != 0:
                count += v  # accumulate signed
            elif v != 0:
                count = int(v)
            prev = v
            consec.append(count)
        d["consec_dir"] = consec

        # Volume surge vs rolling 20-bar average
        vol_ma = d["volume"].rolling(20).mean()
        d["vol_surge"] = d["volume"] / vol_ma.replace(0, np.nan)

        # Body expansion: current body vs prev body (>1 = accelerating)
        d["body_expansion"] = d["body"] / d["body"].shift(1).replace(0, np.nan)

        # RSI slope: RSI now minus RSI 3 bars ago
        d["rsi_slope"] = d["rsi_14"] - d["rsi_14"].shift(3)

        return d

    def prepare_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Training only - adds target, drops NaNs, returns numpy arrays.
        Returning arrays (not DataFrames) means predict() passing arrays
        never triggers the 'feature names mismatch' sklearn warning."""
        d = self._compute_features(df)
        d["target"] = (d["close"].shift(-1) > d["close"]).astype(int)
        d_clean = d.dropna()
        if len(d_clean) < self.config.MIN_TRAIN_SAMPLES:
            raise ValueError(f"Need {self.config.MIN_TRAIN_SAMPLES} samples, got {len(d_clean)}")
        return d_clean[self.feature_cols].values, d_clean["target"].values

    def train(self, df: pd.DataFrame) -> bool:
        try:
            X, y = self.prepare_data(df)
            tscv = TimeSeriesSplit(n_splits=5)
            scores = []
            rf_params = dict(
                n_estimators=100, max_depth=5,
                min_samples_split=40, min_samples_leaf=15,
                max_features="sqrt", random_state=42, class_weight="balanced",
            )
            for train_idx, test_idx in tscv.split(X):
                m = RandomForestClassifier(**rf_params)
                m.fit(X[train_idx], y[train_idx])
                scores.append(accuracy_score(y[test_idx], m.predict(X[test_idx])))

            avg_cv = np.mean(scores)
            self.model = RandomForestClassifier(**rf_params)
            self.model.fit(X, y)
            train_acc = accuracy_score(y, self.model.predict(X))
            self.logger.info(f"CV Accuracy: {avg_cv:.1%} | Train Accuracy: {train_acc:.1%}")
            if train_acc - avg_cv > 0.15:
                self.logger.warning("Possible overfitting (gap > 15%) - predictions shrunk toward 0.5")
            return True
        except Exception as e:
            self.logger.error(f"Training failed: {e}")
            return False

    def predict(self, df: pd.DataFrame) -> Dict:
        _neutral = {
            "direction": "NEUTRAL", "confidence": 0.5,
            "prob_up": 0.5, "prob_down": 0.5,
            "edge": 0.0, "uncertainty": 1.0,
            "momentum_score": 0.0,
        }
        if self.model is None:
            return _neutral
        try:
            feat = self._compute_features(df)
            feat = feat.dropna(subset=self.feature_cols)
            if feat.empty:
                return _neutral

            latest = feat[self.feature_cols].iloc[-1:].values
            predictions   = np.array([t.predict(latest) for t in self.model.estimators_])
            prob_up_raw   = float(np.mean(predictions))
            std_dev       = float(np.std(predictions))
            prob_up_adj   = 0.5 + (prob_up_raw - 0.5) * (1 - std_dev)
            prob_down_adj = 1 - prob_up_adj
            confidence    = max(prob_up_adj, prob_down_adj)
            direction     = "UP" if prob_up_adj > 0.5 else "DOWN"

            # Momentum score from the raw feature values
            row            = feat.iloc[-1]
            momentum_score = self._momentum_score(row, direction)

            return {
                "direction":      direction,
                "confidence":     confidence,
                "prob_up":        prob_up_adj,
                "prob_down":      prob_down_adj,
                "edge":           confidence - 0.5,
                "uncertainty":    std_dev,
                "momentum_score": momentum_score,
                "_row":           row,          # raw feature row — live loop uses this
                                                # to recompute score with ignore_vol=True
            }
        except Exception as e:
            self.logger.error(f"Prediction error: {e}")
            return _neutral

    def _momentum_score(self, row: pd.Series, direction: str,
                        ignore_vol: bool = False) -> float:
        """
        0.0 - 1.0 score measuring how strongly momentum supports the direction.
        Combines: consecutive candles, volume surge, RSI slope, body expansion.

        ignore_vol=True: skip the vol_surge component. Use in live mode when the
        Kalshi order book is available — book spread/depth already handles liquidity,
        so including vol_surge here double-penalises quiet-volume setups that are
        perfectly fillable. Redistributes that 0.15 weight to the other components
        so the scale stays comparable.
        """
        score = 0.5  # neutral baseline

        # Consecutive candles in direction (capped at 5)
        # Weight boosted slightly when vol component is removed
        consec_w = 0.23 if ignore_vol else 0.20
        consec = row.get("consec_dir", 0)
        if direction == "UP":
            if consec > 0:
                score += min(consec / 5, 1) * consec_w   # tailwind: add
            elif consec < 0:
                score -= min(-consec / 5, 1) * consec_w  # headwind: penalize
        if direction == "DOWN":
            if consec < 0:
                score += min(-consec / 5, 1) * consec_w  # tailwind: add
            elif consec > 0:
                score -= min(consec / 5, 1) * consec_w   # headwind: penalize

        # Volume surge — skipped in live mode when book data is present
        if not ignore_vol:
            vol = row.get("vol_surge", 1.0)
            if pd.notna(vol) and vol > 1.0:
                score += min((vol - 1.0) / 2.0, 1.0) * 0.15

        # RSI slope momentum — weight boosted when vol component removed
        rsi_w = 0.17 if ignore_vol else 0.10
        rsi_slope = row.get("rsi_slope", 0)
        if pd.notna(rsi_slope):
            if direction == "UP"   and rsi_slope > 0: score += min(rsi_slope / 10, 1) * rsi_w
            if direction == "DOWN" and rsi_slope < 0: score += min(-rsi_slope / 10, 1) * rsi_w

        # Body expansion (candles getting bigger = acceleration)
        # Weight boosted when vol component removed
        bexp_w = 0.10 if ignore_vol else 0.05
        bexp = row.get("body_expansion", 1.0)
        if pd.notna(bexp) and bexp > 1.2:
            score += min((bexp - 1.0) / 3.0, 1.0) * bexp_w

        return min(max(score, 0.0), 1.0)


# ── Hold Quality Model ────────────────────────────────────────────────────────

class HoldQualityModel:
    """
    Second RF trained on completed trade history to predict whether a new
    entry will hit TP (label=1) or expire worthless (label=0).

    Features are all entry-time observable: contract price, momentum score,
    model_prob, EV edge, vol_surge, regime, and time-in-session.

    Only activates after HQ_MIN_TRADES completed trades exist. Until then
    every entry passes (score=1.0) so early runs are unaffected.
    """

    def __init__(self, config: Config, logger: KalshiLogger):
        self.config     = config
        self.logger     = logger
        self.model      = None
        self._n_trained = 0

    def _trade_to_features(self, trade: Dict) -> Optional[List[float]]:
        try:
            ts   = datetime.fromisoformat(trade["time"])
            hour = ts.hour + ts.minute / 60.0
            return [
                trade.get("entry_price",    0.20),
                trade.get("model_prob",      0.50),
                trade.get("ev_edge",         0.10),
                trade.get("momentum_score",  0.65),
                trade.get("vol_surge",       1.0),
                trade.get("regime",          0.0),
                np.sin(2 * np.pi * hour / 24),
                np.cos(2 * np.pi * hour / 24),
            ]
        except Exception:
            return None

    def fit(self, trades: List[Dict]) -> bool:
        """Re-train on completed trade history."""
        if len(trades) < self.config.HQ_MIN_TRADES:
            return False
        rows, labels = [], []
        for t in trades:
            feat = self._trade_to_features(t)
            if feat is not None:
                rows.append(feat)
                labels.append(1 if "TP" in t.get("exit_type", "") else 0)
        if len(rows) < self.config.HQ_MIN_TRADES:
            return False
        X, y = np.array(rows), np.array(labels)
        try:
            rf = RandomForestClassifier(
                n_estimators=80, max_depth=4,
                min_samples_split=10, min_samples_leaf=5,
                max_features="sqrt", random_state=42,
                class_weight="balanced",
            )
            rf.fit(X, y)
            self.model      = rf
            self._n_trained = len(y)
            self.logger.info(
                f"HoldQuality retrained: {len(y)} trades | "
                f"TP rate {float(np.mean(y)):.1%}"
            )
            return True
        except Exception as e:
            self.logger.error(f"HoldQuality training failed: {e}")
            return False

    def score(self, entry_price: float, model_prob: float, ev_edge: float,
              momentum_score: float, vol_surge: float, regime: float,
              candle_time: datetime) -> float:
        """Returns P(TP) for this entry. Returns 1.0 until model has enough data."""
        if self.model is None or self._n_trained < self.config.HQ_MIN_TRADES:
            return 1.0
        hour = candle_time.hour + candle_time.minute / 60.0
        feat = np.array([[
            entry_price, model_prob, ev_edge,
            momentum_score, vol_surge, regime,
            np.sin(2 * np.pi * hour / 24),
            np.cos(2 * np.pi * hour / 24),
        ]])
        try:
            return float(self.model.predict_proba(feat)[0][1])
        except Exception:
            return 1.0


class MomentumScorer:
    """
    Estimates the Kalshi market's implied probability for each side
    based on recent price action - simulating how market makers price
    the contract given visible momentum.

    The gap between market_implied and model_prob is the edge we harvest.
    """

    def market_implied_prob(self, df: pd.DataFrame, lookback: int = 6) -> Dict[str, float]:
        """
        Estimate what Kalshi would price YES/NO at right now.
        Logic: market makers watch last N candles and adjust from 50/50.
        Strong downtrend -> YES (up) gets cheap (15-25c), NO gets expensive (75-85c).
        """
        if len(df) < lookback:
            return {"yes": 0.50, "no": 0.50}

        recent    = df["close"].iloc[-lookback:]
        returns   = recent.pct_change().dropna()
        net_ret   = float(returns.sum())
        vol       = float(returns.std()) if len(returns) > 1 else 0.001
        z_score   = net_ret / (vol + 1e-9)

        # Sigmoid mapping from z-score to market-implied YES probability
        # z >> 0  = strong uptrend  -> market prices YES high (expensive)
        # z << 0  = strong downtrend -> market prices YES low (cheap = 15-30c)
        market_yes = float(1 / (1 + np.exp(-z_score * 0.8)))

        # Clamp to realistic market range (10c - 90c)
        market_yes = max(0.10, min(0.90, market_yes))
        return {"yes": market_yes, "no": 1 - market_yes}

    def find_cheap_side(self, market_prices: Dict[str, float],
                        config: Config) -> Tuple[Optional[PositionType], float]:
        """
        Returns which side (YES/NO) is in the target price zone, and its price.
        Returns (None, 0) if neither side is in range.
        """
        yes_p = market_prices["yes"]
        no_p  = market_prices["no"]

        lo, hi = config.CONTRACT_PRICE_MIN, config.CONTRACT_PRICE_MAX

        if lo <= yes_p <= hi:
            return PositionType.YES, yes_p
        if lo <= no_p  <= hi:
            return PositionType.NO,  no_p
        return None, 0.0


# ── Kalshi API client ─────────────────────────────────────────────────────────

class KalshiClient:
    """
    Minimal Kalshi REST client for live order placement.
    Auth uses HMAC-SHA256 on the request path + timestamp.
    Set KALSHI_API_KEY and KALSHI_PRIVATE_KEY in .env to enable.
    """

    def __init__(self, config: Config, logger: KalshiLogger):
        self.config  = config
        self.logger  = logger
        self.session = requests.Session()
        self.enabled = bool(
            config.KALSHI_API_KEY and (
                config.KALSHI_PRIVATE_KEY or
                os.getenv("KALSHI_PRIVATE_KEY_FILE", "").strip() or
                os.path.exists(os.path.join(
                    os.path.dirname(os.path.abspath(__file__)), "kalshi_private.pem"
                ))
            )
        )
        self._balance_cache: float = 0.0
        self._balance_ts:    float = 0.0
        self._BALANCE_TTL:   float = 15.0   # seconds between real balance fetches

        if not self.enabled:
            self.logger.warning("No Kalshi API keys - live trading disabled")

    def _load_private_key(self):
        """
        Load RSA private key. Checks sources in order:
          1. KALSHI_PRIVATE_KEY_FILE env var — absolute path to .pem (most reliable)
          2. kalshi_private.pem in same folder as script (auto-detect)
          3. KALSHI_PRIVATE_KEY env var — raw PEM string or base64

        Recommended: add this to .env with the full absolute path:
          KALSHI_PRIVATE_KEY_FILE=C:\\Users\\kyler\\Documents\\Scripts\\Kalshi\\kalshi_private.pem
        """
        import textwrap

        # ── Source 1: explicit file path ──────────────────────────────────────
        key_file = os.getenv("KALSHI_PRIVATE_KEY_FILE", "").strip()

        # ── Source 2: auto-detect kalshi_private.pem next to script ──────────
        if not key_file:
            auto = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "kalshi_private.pem"
            )
            if os.path.exists(auto):
                key_file = auto

        if key_file:
            if not os.path.exists(key_file):
                raise ValueError(
                    f"Private key file not found: '{key_file}'\n"
                    f"Add KALSHI_PRIVATE_KEY_FILE=<full path> to your .env"
                )
            with open(key_file, "rb") as f:
                pem = f.read()
            # Normalise line endings — Windows saves .pem files with \r\n
            # which the cryptography library rejects as MalformedFraming.
            pem = pem.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
            return serialization.load_pem_private_key(
                pem, password=None, backend=default_backend()
            )

        # ── Source 3: raw PEM string from KALSHI_PRIVATE_KEY ─────────────────
        raw = self.config.KALSHI_PRIVATE_KEY.strip()

        # If it looks like a filename, treat it as a path.
        # Resolve relative to the script's directory first, then try as-is.
        if raw.endswith(".pem") and not raw.startswith("-----"):
            candidate = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), raw
            )
            if not os.path.exists(candidate):
                candidate = raw   # try as absolute path
            if os.path.exists(candidate):
                with open(candidate, "rb") as f:
                    pem = f.read()
                pem = pem.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
                return serialization.load_pem_private_key(
                    pem, password=None, backend=default_backend()
                )
            raise ValueError(
                f"KALSHI_PRIVATE_KEY='{raw}' looks like a filename but was not found.\n"
                f"Looked in: {os.path.dirname(os.path.abspath(__file__))}"
            )

        if not raw:
            raise ValueError(
                "No private key found. Add to your .env:\n"
                "KALSHI_PRIVATE_KEY_FILE=C:\\Users\\kyler\\Documents\\Scripts\\Kalshi\\kalshi_private.pem"
            )

        if raw.startswith("-----"):
            pem = raw.replace("\\n", "\n").encode()
            return serialization.load_pem_private_key(
                pem, password=None, backend=default_backend()
            )

        # Base64url → standard base64
        b64 = (raw
               .replace(" ", "").replace("\n", "").replace("\r", "")
               .replace("-", "+").replace("_", "/"))
        b64 += "=" * (-len(b64) % 4)
        wrapped = "\n".join(textwrap.wrap(b64, 64))

        for header, footer in [
            (b"-----BEGIN PRIVATE KEY-----\n",     b"\n-----END PRIVATE KEY-----\n"),
            (b"-----BEGIN RSA PRIVATE KEY-----\n", b"\n-----END RSA PRIVATE KEY-----\n"),
        ]:
            try:
                return serialization.load_pem_private_key(
                    header + wrapped.encode() + footer,
                    password=None, backend=default_backend()
                )
            except Exception:
                continue

        raise ValueError(
            f"Could not parse KALSHI_PRIVATE_KEY. Key length: {len(raw)} chars.\n"
            f"Use KALSHI_PRIVATE_KEY_FILE=<full path> to point directly to your .pem file."
        )

    def _sign(self, method: str, path: str) -> Dict[str, str]:
        """
        Kalshi RSA-PSS SHA256 signing (NOT PKCS#1 v1.5).
        Message: timestamp_ms + METHOD + /trade-api/v2 + path_without_query_params
        Kalshi always expects the full path including /trade-api/v2 in the signature.
        Callers may pass the short path (e.g. /portfolio/balance) or the full path —
        we normalise here so both work.
        """
        if not RSA_AVAILABLE:
            raise RuntimeError("Run: pip install cryptography")
        ts          = str(int(datetime.now(timezone.utc).timestamp() * 1000))
        # Normalise: strip query params, ensure /trade-api/v2 prefix exactly once
        path_no_qs  = path.split("?")[0]
        if not path_no_qs.startswith("/trade-api/v2"):
            path_no_qs = "/trade-api/v2" + path_no_qs
        msg         = (ts + method.upper() + path_no_qs).encode("utf-8")
        private_key = self._load_private_key()
        sig_b64     = base64.b64encode(
            private_key.sign(
                msg,
                asym_padding.PSS(
                    mgf=asym_padding.MGF1(hashes.SHA256()),
                    salt_length=asym_padding.PSS.DIGEST_LENGTH,
                ),
                hashes.SHA256(),
            )
        ).decode("utf-8")
        return {
            "KALSHI-ACCESS-KEY":       self.config.KALSHI_API_KEY,
            "KALSHI-ACCESS-TIMESTAMP": ts,
            "KALSHI-ACCESS-SIGNATURE": sig_b64,
            "Content-Type":            "application/json",
        }

    def get_btc_market(self) -> Optional[Dict]:
        """Fetch the active BTC 15-min market closest to expiry."""
        if not self.enabled:
            return None
        path = "/markets?event_ticker=KXBTC"
        try:
            r = self.session.get(
                self.config.KALSHI_BASE_URL + path,
                headers=self._sign("GET", path),
                timeout=10,
            )
            r.raise_for_status()
            markets = r.json().get("markets", [])
            now = datetime.now(timezone.utc)
            for m in markets:
                close_time = m.get("close_time", "")
                if close_time:
                    ct = datetime.fromisoformat(close_time.replace("Z", "+00:00"))
                    if timedelta(0) < ct - now < timedelta(minutes=15):
                        return m
            return markets[0] if markets else None
        except Exception as e:
            self.logger.error(f"Market fetch failed: {e}")
            return None

    def get_live_prices(self) -> Optional[Dict]:
        """
        Fetch real YES/NO prices from the active Kalshi BTC 15-min market.
        Series ticker: KXBTC15M (confirmed working).
        Picks the market with the smallest positive minutes_left.
        """
        if not self.enabled:
            return None

        path = f"/markets?series_ticker={self.config.KALSHI_BTC_SERIES}&status=open"
        try:
            r = self.session.get(
                self.config.KALSHI_BASE_URL + path,
                headers=self._sign("GET", path),   # _sign strips query params internally
                timeout=8,
            )
            if r.status_code == 401:
                self.logger.error(f"get_live_prices: 401 Unauthorized — check API key/signature")
                return None
            if r.status_code == 404:
                self.logger.error(f"get_live_prices: 404 — series ticker '{self.config.KALSHI_BTC_SERIES}' not found")
                return None
            r.raise_for_status()
            markets = r.json().get("markets", [])
        except Exception as e:
            self.logger.error(f"get_live_prices failed: {e}")
            return None

        if not markets:
            self.logger.warning(
                f"get_live_prices: API returned 0 markets for series "
                f"'{self.config.KALSHI_BTC_SERIES}' — check KALSHI_BTC_SERIES in .env"
            )
            return None

        now = datetime.now(timezone.utc)
        best = None
        best_mins = float("inf")
        for m in markets:
            close_time = m.get("close_time", "")
            if not close_time:
                continue
            try:
                ct = datetime.fromisoformat(close_time.replace("Z", "+00:00"))
                mins_left = (ct - now).total_seconds() / 60
                if 0 < mins_left < best_mins:
                    best_mins = mins_left
                    best = m
            except Exception:
                continue

        if not best:
            return None

        def _to_price(field) -> Optional[float]:
            """
            Return a 0.0-1.0 price from the market object, or None.
            Kalshi v2 returns prices in one of three formats depending on endpoint:
              int   74    = 74 cents  → divide by 100
              float 0.74  = already 0-1 decimal → use as-is
              None / 0    = missing → skip
            """
            v = best.get(field)
            if v is None:
                return None
            try:
                fv = float(v)
                if fv <= 0:
                    return None
                # Heuristic: values > 1.0 are cent integers
                return fv / 100.0 if fv > 1.0 else fv
            except Exception:
                return None

        # Kalshi v2 list endpoint uses _dollars suffix fields (confirmed via debug)
        yes_bid_p = _to_price("yes_bid_dollars")
        yes_ask_p = _to_price("yes_ask_dollars")
        mark_p    = _to_price("last_price_dollars")

        # Priority: live bid/ask mid > ask alone > bid alone > stale last_price
        if yes_bid_p and yes_ask_p:
            yes_price = (yes_bid_p + yes_ask_p) / 2.0
        elif yes_ask_p:
            yes_price = yes_ask_p
        elif yes_bid_p:
            yes_price = yes_bid_p
        elif mark_p:
            yes_price = mark_p
        else:
            return None

        yes_price = max(0.01, min(0.99, yes_price))
        return {
            "yes":          round(yes_price, 4),
            "no":           round(1.0 - yes_price, 4),
            "yes_bid_p":    round(yes_bid_p, 4) if yes_bid_p else 0,
            "yes_ask_p":    round(yes_ask_p, 4) if yes_ask_p else 0,
            "ticker":       best.get("ticker", ""),
            "mins_left":    round(best_mins, 1),
        }
    def get_market_price(self, ticker: str) -> Optional[float]:
        """Fetch current YES mark price for a specific contract (0.0-1.0)."""
        if not self.enabled:
            return None
        path = f"/markets/{ticker}"
        try:
            r = self.session.get(
                self.config.KALSHI_BASE_URL + path,
                headers=self._sign("GET", f"/trade-api/v2/markets/{ticker}"),
                timeout=8,
            )
            r.raise_for_status()
            m = r.json().get("market", {})
            def _p(field):
                v = m.get(field)
                if v is None:
                    return None
                try:
                    fv = float(v)
                    return fv if fv <= 1.0 else fv / 100.0
                except Exception:
                    return None
            bid = _p("yes_bid_dollars")
            ask = _p("yes_ask_dollars")
            if bid and ask:
                return (bid + ask) / 2
            return _p("last_price_dollars")
        except Exception:
            return None

    def get_orderbook(self, ticker: str) -> Dict:
        """
        Fetch the Kalshi order book for a specific market ticker.

        Kalshi orderbook format:
          yes: [[price_cents, quantity], ...]  — YES bids, descending (best first)
          no:  [[price_cents, quantity], ...]  — NO  bids, descending (best first)

        Because YES + NO = 100c always:
          best YES ask = 100 - best NO bid  (cheapest YES someone will sell)
          best YES bid = top of yes list    (most someone will pay for YES)

        Returns a dict with:
          yes_bid_cents, yes_ask_cents, spread_cents,
          yes_ask_depth (contracts at best YES ask),
          yes_bid_depth (contracts at best YES bid),
          no_bid_cents, no_ask_cents,
          no_ask_depth (contracts at best NO ask),
          raw_yes, raw_no  (full level lists for inspection)
          ok (bool) — False if fetch failed or book is empty
        """
        empty = {
            "ok": False, "yes_bid_cents": 0, "yes_ask_cents": 0,
            "spread_cents": 99, "yes_ask_depth": 0, "yes_bid_depth": 0,
            "no_bid_cents": 0, "no_ask_cents": 0, "no_ask_depth": 0,
            "raw_yes": [], "raw_no": [],
        }
        if not self.enabled:
            return empty

        path = f"/markets/{ticker}/orderbook"
        try:
            r = self.session.get(
                self.config.KALSHI_BASE_URL + path,
                headers=self._sign("GET", f"/trade-api/v2{path}"),
                timeout=8,
            )
            r.raise_for_status()
            book = r.json().get("orderbook", {})
        except Exception as e:
            self.logger.error(f"Orderbook fetch failed ({ticker}): {e}")
            return empty

        raw_yes = book.get("yes", [])  # [[price_cents, qty], ...]  YES bids desc
        raw_no  = book.get("no",  [])  # [[price_cents, qty], ...]  NO  bids desc

        if not raw_yes and not raw_no:
            return empty

        # Best YES bid — highest price anyone will pay for YES
        yes_bid_cents = raw_yes[0][0] if raw_yes else 0
        yes_bid_depth = raw_yes[0][1] if raw_yes else 0

        # Best YES ask — lowest price anyone will sell YES
        # = 100 - (best NO bid)
        no_bid_cents  = raw_no[0][0] if raw_no else 100
        no_bid_depth  = raw_no[0][1] if raw_no else 0
        yes_ask_cents = 100 - no_bid_cents
        yes_ask_depth = no_bid_depth  # depth on YES ask side = NO bid depth

        # Best NO ask — lowest price anyone will sell NO = 100 - best YES bid
        no_ask_cents  = 100 - yes_bid_cents
        no_ask_depth  = yes_bid_depth

        spread_cents  = max(0, yes_ask_cents - yes_bid_cents)

        return {
            "ok":             True,
            "yes_bid_cents":  yes_bid_cents,
            "yes_ask_cents":  yes_ask_cents,
            "yes_bid_depth":  yes_bid_depth,
            "yes_ask_depth":  yes_ask_depth,
            "no_bid_cents":   no_bid_cents,
            "no_ask_cents":   no_ask_cents,
            "no_ask_depth":   no_ask_depth,
            "spread_cents":   spread_cents,
            "raw_yes":        raw_yes,
            "raw_no":         raw_no,
        }

    def get_positions(self) -> List[Dict]:
        """Fetch all open positions from /portfolio/positions."""
        if not self.enabled:
            return []
        path = "/portfolio/positions"
        try:
            r = self.session.get(
                self.config.KALSHI_BASE_URL + path,
                headers=self._sign("GET", f"/trade-api/v2{path}"),
                timeout=10,
            )
            r.raise_for_status()
            return r.json().get("market_positions", [])
        except Exception as e:
            self.logger.error(f"Positions fetch failed: {e}")
            return []

    def place_order(self, ticker: str, side: PositionType,
                    contracts: int, limit_price_cents: int,
                    action: str = "buy") -> Optional[Dict]:
        """Place a limit buy or sell order."""
        if not self.enabled:
            self.logger.warning("Live trading disabled - no API keys")
            return None
        path = "/portfolio/orders"
        body = {
            "ticker":    ticker,
            "side":      side.value.lower(),
            "action":    action,
            "count":     contracts,
            "type":      "limit",
            "yes_price": limit_price_cents if side == PositionType.YES else 100 - limit_price_cents,
        }
        try:
            r = self.session.post(
                self.config.KALSHI_BASE_URL + path,
                headers=self._sign("POST", f"/trade-api/v2{path}"),
                json=body,
                timeout=10,
            )
            r.raise_for_status()
            order = r.json().get("order", {})
            self.logger.success(
                f"Order {action}: {side.value} {contracts}x {ticker} @ {limit_price_cents}¢"
            )
            return order
        except Exception as e:
            print(flush=True)  # newline so \r status line cannot overwrite the error
            self.logger.error(f"Order failed ({action}): {e}")
            if hasattr(r, "status_code"):
                self.logger.error(f"  HTTP {r.status_code}: {r.text[:200]}")
            return None

    def sell_position(self, ticker: str, side: PositionType,
                      contracts: int, limit_price_cents: int) -> Optional[Dict]:
        """Convenience wrapper for sell orders."""
        return self.place_order(ticker, side, contracts, limit_price_cents, action="sell")

    def get_balance(self) -> float:
        """Return available balance in dollars. Cached for 15s to reduce API calls."""
        if not self.enabled:
            return 0.0
        import time as _time
        now = _time.time()
        if self._balance_cache > 0 and (now - self._balance_ts) < self._BALANCE_TTL:
            return self._balance_cache
        path = "/portfolio/balance"
        try:
            r = self.session.get(
                self.config.KALSHI_BASE_URL + path,
                headers=self._sign("GET", f"/trade-api/v2{path}"),
                timeout=10,
            )
            r.raise_for_status()
            cents = r.json().get("balance", 0) or 0
            self._balance_cache = float(cents) / 100
            self._balance_ts    = now
            return self._balance_cache
        except Exception as e:
            self.logger.error(f"get_balance failed: {e}")
            return self._balance_cache or 0.0


# ── Simulator ─────────────────────────────────────────────────────────────────

class KalshiSimulator:
    def __init__(self, config: Config):
        self.config = config

    def contract_cost(self, market_price: float, minutes_remaining: int) -> float:
        """
        Apply spread on top of market-implied price.
        Spread widens in last 5 minutes (market makers protect themselves).
        """
        spread = 0.06 if minutes_remaining <= 5 else 0.03
        return min(market_price + spread / 2, 0.95)


# ── Position Monitor ──────────────────────────────────────────────────────────

class PositionMonitor:
    """
    Runs on a background thread during live trading.
    Every POLL_INTERVAL seconds it:
      1. Fetches all open positions from Kalshi
      2. Gets the current mark price for each
      3. Tracks a peak price per position
      4. Fires a sell when:
           - Trail: price pulls back TRAIL_PCT from peak AND above TRAIL_MIN_GAIN
           - Hard TP: price hits TAKE_PROFIT_MULT * net_cost
           - Expiry guard: <2 min left and position still open (avoid expiry fee)
      5. Handles daily loss limit — pauses entry if daily P&L < -MAX_DAILY_LOSS_PCT

    Thread-safe: uses a lock for the positions dict.
    """

    POLL_INTERVAL = 20   # seconds between mark-price checks

    def __init__(self, config: Config, client, logger: KalshiLogger):
        self.config   = config
        self.client   = client
        self.logger   = logger

        # ticker -> position state
        # { ticker: { side, contracts, entry_price, net_cost, peak_price,
        #             entry_time, tp_ceil, trail_armed } }
        self._positions: Dict[str, Dict] = {}
        self._lock      = threading.Lock()
        self._stop_flag = threading.Event()
        self._thread: Optional[threading.Thread] = None

        # Daily P&L tracking
        self._session_start_balance: Optional[float] = None
        self._daily_loss_tripped = False

        # Telegram notifier (mirrors KalshiLogger send pattern)
        self._tg_token = os.getenv("TELEGRAM_BOT_TOKEN", "")
        self._tg_chat  = os.getenv("TELEGRAM_CHAT_ID", "")

    # ── Public API ────────────────────────────────────────────────────────────

    def register(self, ticker: str, side: PositionType,
                 contracts: int, entry_price: float,
                 model_prob: float = 0.65, vol_surge: float = 1.0,
                 minutes_remaining: int = 7):
        """
        Called by run_live() immediately after a successful order fill.
        Registers the position so the monitor thread can track it.
        The tp_ceil is computed dynamically per-trade using the same formula
        as the backtest, so live and simulated exits stay in sync.
        """
        net_cost  = entry_price + self.config.FEE_PER_CONTRACT
        # Dynamic TP: same formula as _simulate_exit / _dynamic_tp_mult
        price_t  = min(1.0, max(0.0, (entry_price - 0.12) / (0.25 - 0.12)))
        base     = 5.0 - price_t * 2.0
        vol_t    = min(1.0, max(0.0, (vol_surge - 0.5) / (8.0 - 0.5)))
        vol_adj  = 0.5 - vol_t * 1.0
        prob_t   = min(1.0, max(0.0, (model_prob - 0.55) / (0.85 - 0.55)))
        prob_adj = 0.4 - prob_t * 0.8
        time_adj = 0.0 if minutes_remaining >= 10 else (-0.3 if minutes_remaining >= 5 else -0.6)
        tp_mult  = max(1.8, min(6.0, base + vol_adj + prob_adj + time_adj))
        tp_ceil  = min(net_cost * tp_mult, 0.95)
        with self._lock:
            self._positions[ticker] = {
                "side":         side,
                "contracts":    contracts,
                "entry_price":  entry_price,
                "net_cost":     net_cost,
                "peak_price":   entry_price,
                "tp_ceil":      tp_ceil,
                "trail_armed":  False,
                "entry_time":   datetime.now(timezone.utc),
                "closed":       False,
            }
        self.logger.info(
            f"[Monitor] Registered {ticker} | {side.value} {contracts}x "
            f"@ {entry_price:.0%} | TP ceil {tp_ceil:.0%} | "
            f"Trail activates @ {net_cost * self.config.TRAIL_MIN_GAIN:.0%}"
        )

    def start(self):
        """Start the background monitoring thread."""
        self._stop_flag.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="PositionMonitor")
        self._thread.start()
        self.logger.info("[Monitor] Position monitor started")

    def stop(self):
        """Signal the thread to stop and wait for it."""
        self._stop_flag.set()
        if self._thread:
            self._thread.join(timeout=10)
        self.logger.info("[Monitor] Position monitor stopped")

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for p in self._positions.values() if not p["closed"])

    def is_daily_loss_tripped(self) -> bool:
        return self._daily_loss_tripped

    def set_session_balance(self, balance: float):
        """Called once at live session start to anchor daily loss tracking."""
        self._session_start_balance = balance

    # ── Background loop ───────────────────────────────────────────────────────

    def _loop(self):
        while not self._stop_flag.is_set():
            try:
                self._check_positions()
                self._check_daily_loss()
            except Exception as e:
                self.logger.error(f"[Monitor] Loop error: {e}")
            self._stop_flag.wait(self.POLL_INTERVAL)

    def _check_positions(self):
        with self._lock:
            open_tickers = [t for t, p in self._positions.items() if not p["closed"]]

        if not open_tickers:
            return

        for ticker in open_tickers:
            with self._lock:
                pos = self._positions.get(ticker)
                if not pos or pos["closed"]:
                    continue

            mark = self.client.get_market_price(ticker)
            if mark is None:
                continue

            with self._lock:
                pos  = self._positions[ticker]
                side = pos["side"]
                # For NO contracts the price we track is the NO side price
                track_price = mark if side == PositionType.YES else (1.0 - mark)
                track_price = max(track_price, 0.01)

                # Update peak
                if track_price > pos["peak_price"]:
                    pos["peak_price"] = track_price

                peak      = pos["peak_price"]
                net_cost  = pos["net_cost"]
                tp_ceil   = pos["tp_ceil"]
                contracts = pos["contracts"]
                entry_time = pos["entry_time"]

            # ── Exit conditions ───────────────────────────────────────────
            exit_reason = None
            exit_price  = None

            # 1. Hard ceiling TP
            if track_price >= tp_ceil:
                exit_reason = f"Hard TP @ {track_price:.0%}"
                exit_price  = track_price

            # 2. Trailing TP — armed once price crosses TRAIL_MIN_GAIN
            elif track_price >= net_cost * self.config.TRAIL_MIN_GAIN - 1e-9:
                trail_exit = peak * (1 - self.config.TRAIL_PCT)
                if track_price <= trail_exit:
                    exit_reason = f"Trail TP @ {track_price:.0%} (peak {peak:.0%})"
                    exit_price  = track_price
                else:
                    # Just arm it
                    with self._lock:
                        self._positions[ticker]["trail_armed"] = True

            # 3. Expiry salvage — recover residual value from clearly losing positions
            # Fires when: contract is worth < SALVAGE_PCT of entry price AND
            # we are within SALVAGE_MIN_MINUTES of expiry.
            # Selling at current price recovers (price - fee) per contract,
            # which is always better than holding a near-certain loser to zero.
            minutes_left = 15 - (datetime.now(timezone.utc).minute % 15)
            window_age   = (datetime.now(timezone.utc) - entry_time).total_seconds() / 60
            salvage_thresh = pos["entry_price"] * self.config.SALVAGE_PCT
            if (exit_reason is None
                    and minutes_left <= self.config.SALVAGE_MIN_MINUTES
                    and window_age >= 2
                    and track_price < salvage_thresh
                    and track_price > self.config.FEE_PER_CONTRACT):
                exit_reason = f"Salvage @ {track_price:.0%} ({minutes_left}min left)"
                exit_price  = track_price

            # 4. Expiry guard — sell profitable positions if <2 min left
            if exit_reason is None and minutes_left <= 2 and window_age >= 2:
                if track_price > net_cost:
                    exit_reason = f"Expiry guard @ {track_price:.0%} ({minutes_left}min left)"
                    exit_price  = track_price

            if exit_reason and exit_price:
                self._execute_exit(ticker, pos, exit_price, exit_reason)

    def _execute_exit(self, ticker: str, pos: Dict, exit_price: float, reason: str):
        """Fire the sell order and mark position as closed."""
        side      = pos["side"]
        contracts = pos["contracts"]
        net_cost  = pos["net_cost"]
        pnl       = contracts * (exit_price - net_cost - self.config.FEE_PER_CONTRACT)

        sell_price_cents = int(exit_price * 100)
        self.logger.info(
            f"[Monitor] EXIT {ticker} | {reason} | "
            f"{contracts}x @ {exit_price:.0%} | "
            f"P&L ${pnl:+.2f}"
        )

        result = self.client.sell_position(ticker, side, contracts, sell_price_cents)

        if result is not None:
            with self._lock:
                self._positions[ticker]["closed"] = True
            self._notify(
                f"EXIT {side.value} {ticker}\n"
                f"Reason: {reason}\n"
                f"P&L: ${pnl:+.2f}\n"
                f"Contracts: {contracts}x @ {exit_price:.0%}"
            )
        else:
            # Sell failed — retry on next poll
            self.logger.warning(f"[Monitor] Sell failed for {ticker} — will retry")

    def _check_daily_loss(self):
        """Trip the daily loss flag if session P&L < -MAX_DAILY_LOSS_PCT of start balance."""
        if self._session_start_balance is None or self._daily_loss_tripped:
            return
        current = self.client.get_balance()
        if current <= 0:
            return
        loss_pct = (self._session_start_balance - current) / self._session_start_balance
        if loss_pct >= self.config.MAX_DAILY_LOSS_PCT:
            self._daily_loss_tripped = True
            msg = (
                f"[Monitor] DAILY LOSS LIMIT HIT — "
                f"down {loss_pct:.1%} from session start ${self._session_start_balance:.2f}. "
                f"No new entries until next session."
            )
            self.logger.warning(msg)
            self._notify(f"DAILY LOSS LIMIT\nDown {loss_pct:.1%} today\nNo new entries until tomorrow")

    def _notify(self, text: str):
        """Send Telegram message — same pattern as the rest of the bot."""
        if not self._tg_token or not self._tg_chat:
            return
        try:
            requests.post(
                f"https://api.telegram.org/bot{self._tg_token}/sendMessage",
                json={"chat_id": self._tg_chat, "text": f"[WaveRider]\n{text}"},
                timeout=5,
            )
        except Exception:
            pass


# ── Bot ───────────────────────────────────────────────────────────────────────

class KalshiBot:
    def __init__(self, config: Config):
        self.config    = config
        self.logger    = KalshiLogger()
        self.data      = BinanceData(self.logger)
        self.predictor = RobustPredictor(config, self.logger)
        self.scorer    = MomentumScorer()
        self.simulator = KalshiSimulator(config)
        self.client    = KalshiClient(config, self.logger)
        self.hq_model  = HoldQualityModel(config, self.logger)
        self.monitor   = PositionMonitor(config, self.client, self.logger)
        self.balance   = config.INITIAL_BALANCE
        self._print_banner()
        self._validate_config()

        # Test Finnhub at startup - finds working symbol, surfaces plan issues early
        working = self.data.test_connection()
        if not working:
            self.logger.warning(
                "Running on SIMULATED data. All market data sources are currently unreachable."
            )

    def _print_banner(self):
        print("""
+----------------------------------------------+
|        KALSHI BITCOIN BOT - WAVE RIDER        |
|  Buy 15-30c contracts | Ride momentum edge   |
+----------------------------------------------+""")

    def _validate_config(self):
        """Warn on config values that would break Kelly compounding or risk management."""
        c = self.config
        warnings = []

        if c.CONTRACT_PRICE_MAX > 0.25:
            warnings.append(
                f"CONTRACT_PRICE_MAX={c.CONTRACT_PRICE_MAX:.0%} includes 27-32c bucket"
                f" (backtested 0% WR). Recommend 0.25 max."
            )
        if c.MAX_RISK_PCT > 0.10:
            warnings.append(
                f"MAX_RISK_PCT={c.MAX_RISK_PCT:.0%} is aggressive. "
                f"Stay at 6% until you have 100+ live trades."
            )
        if c.CB_TIER1 >= c.CB_TIER2 or c.CB_TIER2 >= c.CB_TIER3:
            warnings.append(
                f"Circuit breaker tiers must be increasing: "
                f"{c.CB_TIER1:.0%} < {c.CB_TIER2:.0%} < {c.CB_TIER3:.0%} - check config."
            )
        if c.KELLY_FRACTION > 1.0:
            warnings.append("KELLY_FRACTION > 1.0 is full Kelly or beyond - very high variance.")

        for w in warnings:
            self.logger.warning(f"[CONFIG] {w}")

    def get_minutes_remaining(self) -> int:
        now = datetime.now(timezone.utc)
        return 15 - (now.minute % 15)

    def should_trade(
        self,
        prediction: Dict,
        cheap_side: Optional[PositionType],
        contract_price: float,
        minutes_remaining: int,
        window_entries: int = 0,
        volume_surge: float = 1.0,
        candle_time: Optional[datetime] = None,
        book: Optional[Dict] = None,
    ) -> Tuple[bool, str]:
        """
        Entry criteria - fee-aware, book-filtered, window-entry-limited.
        No stop loss: cheap binary contracts are held to expiry on losses.
        The 3-5x win/loss ratio only works if you hold losing contracts to zero.
        A SL at 7c on a 22c entry guarantees you lose 65% of cost on moves that
        regularly happen in normal 15-min BTC volatility.

        book: dict from KalshiClient.get_orderbook(). When present (live mode),
              replaces the Binance vol_surge liquidity proxy with real book data.
        """
        if cheap_side is None:

            return False, f"No contract in {self.config.CONTRACT_PRICE_MIN:.0%}-{self.config.CONTRACT_PRICE_MAX:.0%} range"

        # ── Market divergence gate ────────────────────────────────────────────
        # When the OTHER side is priced very high, the market has already resolved
        # Market conflict gate — live mode only (requires real Kalshi book prices).
        # In backtest, contract prices come from momentum estimates where both sides
        # always sum to 1.0, so 1 - contract_price always exceeds the threshold
        # and blocks every trade. The gate only makes sense when YES/NO ask prices
        # reflect actual order book certainty, not a momentum model output.
        if self.config.MAX_MARKET_PRICE_PCT < 1.0 and book and book.get("ok"):
            if cheap_side == PositionType.NO:
                other_price = book["yes_ask_cents"] / 100
            else:
                other_price = book["no_ask_cents"] / 100
            if other_price > self.config.MAX_MARKET_PRICE_PCT:
                return False, (
                    f"Market conflict: {'YES' if cheap_side == PositionType.NO else 'NO'} "
                    f"at {other_price:.0%} > max {self.config.MAX_MARKET_PRICE_PCT:.0%} "
                    f"— near-resolved contract"
                )

        if minutes_remaining <= self.config.LAST_ENTRY_CUTOFF:
            return False, f"Only {minutes_remaining}min left - no new entries"

        # Early-window cutoff: skip the first N minutes of a fresh candle.
        # minutes_remaining counts DOWN from 15, so a candle that just opened
        # has ~15 min remaining. Elapsed = 15 - minutes_remaining.
        if self.config.ENTRY_OPEN_CUTOFF > 0:
            elapsed_mins = 15 - minutes_remaining
            if elapsed_mins < self.config.ENTRY_OPEN_CUTOFF:
                return False, (
                    f"Too early in window ({elapsed_mins:.0f}min elapsed, "
                    f"wait {self.config.ENTRY_OPEN_CUTOFF}min)"
                )

        if window_entries >= self.config.MAX_ENTRIES_PER_WINDOW:
            return False, f"Window entry limit ({self.config.MAX_ENTRIES_PER_WINDOW}) reached"

        # ── Liquidity check ───────────────────────────────────────────────────
        # Live mode: use real Kalshi order book (spread + depth at our side's ask).
        # Backtest : fall back to Binance vol_surge proxy (no book data available).
        if book and book.get("ok"):
            spread = book["spread_cents"]
            if cheap_side == PositionType.YES:
                depth = book["yes_ask_depth"]
                ask_c = book["yes_ask_cents"]
            else:
                depth = book["no_ask_depth"]
                ask_c = book["no_ask_cents"]

            if spread > self.config.MAX_SPREAD_CENTS:
                return False, (
                    f"Wide spread ({spread}c > max {self.config.MAX_SPREAD_CENTS}c) "
                    f"— illiquid book"
                )
            if depth < self.config.MIN_BOOK_DEPTH:
                return False, (
                    f"Thin book ({depth} contracts at {ask_c}c ask, "
                    f"need {self.config.MIN_BOOK_DEPTH})"
                )
        elif self.config.VOLUME_FILTER:
            # Backtest / no-API fallback: Binance vol_surge proxy
            if volume_surge < self.config.MIN_VOLUME_SURGE:
                return False, (f"Low volume ({volume_surge:.2f}x avg, "
                               f"min {self.config.MIN_VOLUME_SURGE:.2f}x)"
                               )

        model_dir  = "UP" if cheap_side == PositionType.YES else "DOWN"
        model_prob = prediction["prob_up"] if cheap_side == PositionType.YES                      else prediction["prob_down"]

        if prediction["direction"] != model_dir:
            return False, f"Model says {prediction['direction']}, need {model_dir}"

        if model_prob < self.config.MIN_MODEL_PROB:
            return False, f"Model prob {model_prob:.1%} < {self.config.MIN_MODEL_PROB:.1%}"

        net_cost   = contract_price + self.config.FEE_PER_CONTRACT
        fee_adj_ev = model_prob - (net_cost / self.config.CONTRACT_PAYOUT)
        if fee_adj_ev < self.config.MIN_EV_EDGE:
            return False, f"Fee-adj EV {fee_adj_ev:.1%} < {self.config.MIN_EV_EDGE:.1%}"

        mscore = prediction.get("momentum_score", 0.0)
        if mscore < self.config.MIN_MOMENTUM_SCORE:
            return False, f"Momentum {mscore:.2f} < {self.config.MIN_MOMENTUM_SCORE:.2f}"

        return True, (
            f"BUY {cheap_side.value} at {contract_price:.0%}+{self.config.FEE_PER_CONTRACT:.0%}fee | "
            f"model={model_prob:.0%} fee-adj-ev={fee_adj_ev:+.0%} "
            f"mom={mscore:.2f} vol={volume_surge:.2f}x"
        )

    def _circuit_breaker_scale(self, equity: float, peak_equity: float) -> Tuple[float, str]:
        """
        Returns (size_scale, tier_label) based on rolling drawdown from equity peak.
          DD <= CB_TIER1 (10%): full size
          DD <= CB_TIER2 (15%): CB_SCALE1 (50%) of full size
          DD <= CB_TIER3 (20%): CB_SCALE2 (25%) of full size
          DD >  CB_TIER3 (20%): paused entirely
        """
        dd = (peak_equity - equity) / peak_equity if peak_equity > equity else 0.0
        c  = self.config
        if dd > c.CB_TIER3:
            return 0.0,  f"PAUSED  (DD {dd:.1%})"
        if dd > c.CB_TIER2:
            return c.CB_SCALE2, f"25% size (DD {dd:.1%})"
        if dd > c.CB_TIER1:
            return c.CB_SCALE1, f"50% size (DD {dd:.1%})"
        return 1.0, "full"

    def _size_position(self, equity: float, entry_price: float,
                       model_prob: float, momentum_score: float,
                       cb_scale: float = 1.0,
                       ev_edge: float = 0.0) -> Tuple[int, float]:
        """
        EV-aware Kelly sizing. Contracts scale with equity, momentum, and edge.

        ev_edge (fee-adjusted expected value) lifts two levers proportionally:
          1. Kelly multiplier  — more contracts on high-conviction setups
          2. Risk-pct cap      — allows slightly more exposure when edge is strong

        Both scale linearly from (EV_SCALE_MIN_EDGE, base) to (EV_SCALE_MAX_EDGE, max).
        cb_scale from _circuit_breaker_scale overrides everything during drawdowns.
        """
        if cb_scale == 0.0:
            return 0, 0.0

        c        = self.config
        payout   = c.CONTRACT_PAYOUT
        net_odds = (payout - entry_price) / entry_price
        kelly_f  = (model_prob * net_odds - (1 - model_prob)) / net_odds
        kelly_f  = max(kelly_f, 0.0)

        # EV scaling factor — 0.0 at min edge, 1.0 at max edge
        ev_t = min(1.0, max(0.0,
            (ev_edge - c.EV_SCALE_MIN_EDGE) /
            max(c.EV_SCALE_MAX_EDGE - c.EV_SCALE_MIN_EDGE, 1e-9)
        ))
        # Kelly multiplier: 1.0x at min EV, EV_SCALE_KELLY at max EV
        kelly_boost = 1.0 + ev_t * (c.EV_SCALE_KELLY - 1.0)
        # Risk cap: MAX_RISK_PCT at min EV, EV_SCALE_CAP at max EV
        ev_cap = c.MAX_RISK_PCT + ev_t * (c.EV_SCALE_CAP - c.MAX_RISK_PCT)

        adjusted_f = kelly_f * c.KELLY_FRACTION * momentum_score * kelly_boost * cb_scale
        risk_pct   = max(c.MIN_RISK_PCT * cb_scale,
                         min(adjusted_f, ev_cap * cb_scale))

        contracts = max(1, int(equity * risk_pct / entry_price))
        if c.MAX_CONTRACTS > 0:
            contracts = min(contracts, c.MAX_CONTRACTS)
        return contracts, risk_pct

    # ── Backtest ──────────────────────────────────────────────────────────────

    def _dynamic_tp_mult(self, entry_price: float, net_cost: float,
                          model_prob: float, vol_surge: float,
                          minutes_remaining: int) -> float:
        """
        Compute a per-trade TP ceiling multiplier based on four inputs:

          Entry price  -- cheaper contracts have more room to run before expiry.
                          A 13c contract can realistically reach 85-90c (6-7x).
                          A 24c contract peaks around 70-80c (3-3.5x).
                          Base multiplier scales linearly: 5.0x at 12c -> 3.0x at 25c.

          Vol surge    -- high BTC volume means fast moves that may reverse quickly.
                          Take profits sooner when the market is surging (lower mult).
                          Let trades breathe in quiet markets (higher mult).

          Model prob   -- high-confidence trades resolve quickly and don't need a
                          big move to confirm. Tight TP. Low-confidence trades need
                          a larger move to overcome uncertainty: loose TP.

          Time left    -- less window time = less room for a big move. Tighten TP
                          when entering late so we don't miss a profitable exit.

        Returns: multiplier in range [1.8, 6.0], clamped to keep tp_ceil <= 0.95.
        """
        # Base: 5.0x at 12c entry, 3.0x at 25c entry (linear)
        price_t = min(1.0, max(0.0, (entry_price - 0.12) / (0.25 - 0.12)))
        base    = 5.0 - price_t * 2.0

        # Vol adjustment: +0.5 at vol<=0.5, -0.5 at vol>=8
        vol_t   = min(1.0, max(0.0, (vol_surge - 0.5) / (8.0 - 0.5)))
        vol_adj = 0.5 - vol_t * 1.0

        # Prob adjustment: +0.4 at prob<=0.55, -0.4 at prob>=0.85
        prob_t   = min(1.0, max(0.0, (model_prob - 0.55) / (0.85 - 0.55)))
        prob_adj = 0.4 - prob_t * 0.8

        # Time adjustment: tighten TP when little window remains
        if minutes_remaining >= 10:
            time_adj = 0.0
        elif minutes_remaining >= 5:
            time_adj = -0.3
        else:
            time_adj = -0.6

        return max(1.8, min(6.0, base + vol_adj + prob_adj + time_adj))

    def _simulate_exit(
        self,
        side: PositionType,
        entry_price: float,
        contracts: int,
        candle_open: float,
        candle_high: float,
        candle_low: float,
        candle_close: float,
        model_prob: float = 0.65,
        vol_surge: float = 1.0,
        minutes_remaining: int = 7,
    ) -> Tuple[float, str]:
        """
        Simulate intra-candle exit. Three paths in priority order:

          1. Hard TP      -- contract hits dynamic tp_ceil (big BTC move).
          2. Trail TP     -- armed once peak > TRAIL_MIN_GAIN * net_cost, fires on
                             TRAIL_PCT pullback from peak. Catches reversals.
          3. Salvage exit -- if close_contract < entry * SALVAGE_PCT and the entry
                             was within SALVAGE_MIN_MINUTES of expiry: sell to
                             recover residual value. Better than expiring at zero.
          4. Binary expiry -- full $1 win or $0 loss at settlement.

        Sensitivity: 8 cents of contract price movement per 1% BTC spot move.
          Hard TP (3.5x, net_cost~0.24) fires on ~7.8% BTC move in 15 min.
          Trail arms (1.10x) on ~0.55% BTC move -- normal intraday volatility.
          Trail fires when price pulls back TRAIL_PCT (18%) from its intra-candle peak.
        """
        c            = self.config
        net_cost     = entry_price + c.FEE_PER_CONTRACT
        # Dynamic TP: multiplier driven by entry price, vol, model confidence,
        # and time remaining -- so cheap volatile low-confidence trades get
        # more room to run, while expensive calm high-confidence trades exit sooner.
        # sim_minutes=7 is the backtest average; live path uses actual minutes_remaining.
        tp_mult      = self._dynamic_tp_mult(
            entry_price, net_cost,
            model_prob=model_prob,
            vol_surge=vol_surge,
            minutes_remaining=minutes_remaining,
        )
        tp_ceil      = min(net_cost * tp_mult, 0.95)
        sensitivity  = 10.0  # cents of contract move per 1% BTC spot move
        # 8c/% was too conservative -- empirically a 20c contract moves ~10c
        # per 1% BTC spot move (similar to OTM option delta scaling).
        # At 10c/%: trail arms at ~0.38% BTC move, hard TP at ~3-5% move.

        up_pct    = (candle_high  - candle_open) / candle_open
        dn_pct    = (candle_low   - candle_open) / candle_open
        close_pct = (candle_close - candle_open) / candle_open

        if side == PositionType.YES:
            favorable_pct  =  up_pct
            close_move_pct =  close_pct
        else:
            favorable_pct  =  abs(dn_pct)
            close_move_pct = -close_pct

        peak_contract  = min(entry_price + sensitivity * favorable_pct,   0.97)
        close_contract = min(entry_price + sensitivity * close_move_pct,  0.97)
        close_contract = max(close_contract, 0.01)

        # Stall: how far did the contract retrace from its intra-candle peak?
        # Use peak-to-close reversal (not candle low), because the live monitor
        # tracks the contract price path and would see the full pullback from high
        # to wherever price settled at close. This is what triggers the trail.
        # reversal_ratio=1.0 means close fully reversed the favorable move.
        reversal_ratio = min(
            (favorable_pct - close_move_pct) / max(favorable_pct, 0.001),
            1.0
        )
        reversal_ratio = max(reversal_ratio, 0.0)
        stall_contract = peak_contract - reversal_ratio * (peak_contract - close_contract) * 0.85
        stall_contract = max(stall_contract, close_contract)

        # -- Path 1: Hard ceiling TP ------------------------------------------
        if peak_contract >= tp_ceil:
            pnl = contracts * (tp_ceil - net_cost - c.FEE_PER_CONTRACT)
            return pnl, f"TP@{tp_ceil:.0%}"

        # -- Path 2: Trailing TP ----------------------------------------------
        # Arms once peak > TRAIL_MIN_GAIN * net_cost.
        # Fires when stall_contract drops TRAIL_PCT below peak.
        # ONLY exits if stall_contract > net_cost + exit_fee (profitable after all fees).
        # If the reversal brings price back to or below breakeven, hold to expiry --
        # binary expiry might still pay $1 if BTC recovers; a guaranteed small loss is
        # always worse than a 37% chance of a full win.
        trail_arm_price  = net_cost * c.TRAIL_MIN_GAIN
        trail_exit_price = peak_contract * (1.0 - c.TRAIL_PCT)
        breakeven_exit   = net_cost + c.FEE_PER_CONTRACT  # min exit to be profitable
        if (peak_contract >= trail_arm_price - 1e-9
                and stall_contract <= trail_exit_price
                and stall_contract > breakeven_exit):
            exit_p = min(stall_contract, 0.97)
            pnl = contracts * (exit_p - net_cost - c.FEE_PER_CONTRACT)
            return pnl, f"Trail@{exit_p:.0%}(pk{peak_contract:.0%})"

        # -- Path 3: Expiry salvage -------------------------------------------
        # If the contract has lost most of its value by close AND the simulated
        # entry point was late enough in the window (minutes_remaining was low),
        # sell to recover the residual value rather than holding to zero.
        #
        # close_contract represents what the position is worth at candle close.
        # For a losing trade, this approaches 0 as expiry nears.
        # Selling at close_contract saves (close_contract - exit_fee) per contract
        # vs losing the full net_cost at binary expiry.
        #
        # Condition: close_contract < entry * SALVAGE_PCT
        #   = contract lost (1-SALVAGE_PCT)% of its entry value by close.
        #   = BTC moved ~(entry*(1-SALVAGE_PCT))/sensitivity % against us.
        #   At 0.40 and sens=10: fires when BTC moved ~1.2% against a 20c entry.
        #
        # Gate: only simulated when entry was within SALVAGE_MIN_MINUTES of expiry.
        #   In live mode this fires naturally -- the monitor polls every 5s and
        #   will see the contract price drop below threshold with time remaining.
        salvage_trigger = entry_price * c.SALVAGE_PCT
        if (close_contract < salvage_trigger
                and close_contract > c.FEE_PER_CONTRACT
                and minutes_remaining <= c.SALVAGE_MIN_MINUTES):
            salvage_exit = close_contract
            pnl = contracts * (salvage_exit - net_cost - c.FEE_PER_CONTRACT)
            return pnl, f"Salvage@{salvage_exit:.0%}"

        # -- Path 4: Binary expiry --------------------------------------------
        # Contract held to settlement: full $1 payout on win, full loss on loss.
        # Reached here only when: no TP, no trail, and no salvage triggered.
        if side == PositionType.YES:
            win = candle_close > candle_open
        else:
            win = candle_close < candle_open
        pnl = contracts * (c.CONTRACT_PAYOUT - net_cost) if win else contracts * (-net_cost)
        return pnl, "expiry"

    def run_backtest(self, days: int = 15):
        self.logger.info("=" * 60)
        self.logger.info(
            f"BACKTEST: {days} days | Wave Rider | "
            f"TP={self.config.TAKE_PROFIT_MULT}x (no SL) | "
            f"Fee={self.config.FEE_PER_CONTRACT:.0%}/contract | "
            f"Volume filter={'ON' if self.config.VOLUME_FILTER else 'OFF'}"
        )
        self.logger.info(
            f"Target: {self.config.CONTRACT_PRICE_MIN:.0%}-"
            f"{self.config.CONTRACT_PRICE_MAX:.0%} | "
            f"Max {self.config.MAX_ENTRIES_PER_WINDOW} entries/window | "
            f"No entry <{self.config.LAST_ENTRY_CUTOFF}min remaining"
        )
        self.logger.info("=" * 60)

        df = self.data.get_candles(days=days + 5)
        train_size = 5 * 24 * 4
        train_df   = df.iloc[:train_size]
        test_df    = df.iloc[train_size:]

        if not self.predictor.train(train_df):
            self.logger.error("Training failed - aborting")
            return

        equity      = self.config.INITIAL_BALANCE
        peak_equity = equity
        trades: List[Dict] = []
        equity_curve = [equity]
        skipped: Dict[str, int] = {}

        # Track per-window state for multi-entry logic
        current_window_id    = None
        window_entries       = 0
        cb_reset_date        = None   # rolling CB window tracker
        cb_equity_window     = []     # (date, equity) pairs for rolling window

        for i in range(50, len(test_df) - 1):
            candle       = test_df.iloc[i]
            candle_open  = float(candle["open"])
            candle_high  = float(candle["high"])
            candle_low   = float(candle["low"])
            candle_close = float(candle["close"])
            candle_time  = test_df.index[i]

            # Each 15-min candle is its own window; track entries per window
            # (In backtest we treat each candle as a fresh window opportunity)
            window_id = candle_time.floor("15min")
            if window_id != current_window_id:
                current_window_id = window_id
                window_entries    = 0

            # Simulate varying minutes-remaining (uniformly distributed in window)
            # We skip the last LAST_ENTRY_CUTOFF minutes, so use 7.5 as average
            sim_minutes = max(self.config.LAST_ENTRY_CUTOFF + 1, 7)

            window    = test_df.iloc[: i + 1]
            prediction    = self.predictor.predict(window)
            market_prices = self.scorer.market_implied_prob(window)
            cheap_side, market_price = self.scorer.find_cheap_side(market_prices, self.config)

            # Extract volume surge from the latest row for the liquidity filter
            vol_surge = float(prediction.get("vol_surge_raw", 1.0))
            # vol_surge is in prediction only if we add it; fall back to computing here
            if "vol_surge_raw" not in prediction:
                try:
                    vol_20  = test_df["volume"].iloc[max(0, i-19):i+1].mean()
                    vol_now = float(test_df["volume"].iloc[i])
                    vol_surge = vol_now / vol_20 if vol_20 > 0 else 1.0
                except Exception:
                    vol_surge = 1.0

            should, reason = self.should_trade(
                prediction, cheap_side, market_price, sim_minutes, window_entries, vol_surge,
                candle_time=candle_time,
            )
            if not should:
                key = reason.split("|")[0].strip()
                skipped[key] = skipped.get(key, 0) + 1
                continue

            # 3-day rolling CB peak: track equity over the last 3 calendar days.
            # peak_equity = max equity seen in that rolling window.
            # This protects against multi-day losing streaks (fixed: all-time
            # peak never resets) without being too lenient (fixed: daily reset
            # that let 58% drawdowns accumulate unchecked).
            candle_date = candle_time.date()
            if candle_date != cb_reset_date:
                cb_reset_date = candle_date
                cb_equity_window.append((candle_date, equity))
                # Keep only last 3 days in window
                cb_equity_window = [(d, e) for d, e in cb_equity_window
                                    if (candle_date - d).days < 3]
                # Peak is the highest equity seen in the rolling window
                peak_equity = max(e for _, e in cb_equity_window)

            cb_scale, cb_tier = self._circuit_breaker_scale(equity, peak_equity)
            if cb_scale == 0.0:
                key = f"CB paused (DD>{self.config.CB_TIER3:.0%})"
                skipped[key] = skipped.get(key, 0) + 1
                continue

            entry_price = self.simulator.contract_cost(market_price, sim_minutes)
            model_prob  = prediction["prob_up"] if cheap_side == PositionType.YES \
                          else prediction["prob_down"]
            mscore      = prediction.get("momentum_score", 0.65)

            # Size based on fee-adjusted cost so Kelly accounts for the real outlay
            net_cost_per = entry_price + self.config.FEE_PER_CONTRACT
            ev_edge_bt   = model_prob - (net_cost_per / self.config.CONTRACT_PAYOUT)
            contracts, kelly_pct = self._size_position(
                equity, net_cost_per, model_prob, mscore, cb_scale,
                ev_edge=ev_edge_bt,
            )

            # Simulate intra-candle TP/SL exit
            pnl, exit_type = self._simulate_exit(
                cheap_side, entry_price, contracts,
                candle_open, candle_high, candle_low, candle_close,
                model_prob=model_prob,
                vol_surge=vol_surge,
                minutes_remaining=sim_minutes,
            )

            equity += pnl
            if equity > peak_equity:
                peak_equity = equity
            equity_curve.append(equity)
            window_entries += 1

            trades.append({
                "time":           candle_time.isoformat(),
                "side":           cheap_side.value,
                "contracts":      int(contracts),
                "market_price":   round(float(market_price), 4),
                "entry_price":    round(float(entry_price), 4),
                "net_cost":       round(float(net_cost_per), 4),
                "cost":           round(float(contracts * net_cost_per), 4),
                "exit_type":      exit_type,
                "win":            pnl > 0,
                "pnl":            round(float(pnl), 4),
                "equity":         round(float(equity), 4),
                "model_prob":     round(float(model_prob), 4),
                "ev_edge":        round(float(model_prob - (net_cost_per / self.config.CONTRACT_PAYOUT)), 4),
                "momentum_score": round(float(mscore), 4),
                "vol_surge":      round(float(vol_surge), 3),
                "kelly_pct":      round(float(kelly_pct), 4),
                "cb_tier":        cb_tier,
                "window_entry_n": window_entries,
            })

        self._report_results(trades, equity_curve, skipped)

    # ── Live loop ─────────────────────────────────────────────────────────────

    def run_live(self):
        if not self.client.enabled:
            self.logger.error("Live mode requires KALSHI_API_KEY and KALSHI_PRIVATE_KEY")
            return
        if not RSA_AVAILABLE:
            self.logger.error("pip install cryptography  — required for live RSA signing")
            return

        with SleepBlocker():
            self._run_live_inner()

    def _run_live_inner(self):
        self.logger.info("Live mode — training on last 15 days of BTC candles...")
        df = self.data.get_candles(days=15)
        if not self.predictor.train(df):
            self.logger.error("Training failed — aborting")
            return

        # Seed HQ model from any existing trade history on disk
        if os.path.exists(self.config.TRADE_HISTORY):
            try:
                with open(self.config.TRADE_HISTORY, encoding="utf-8") as f:
                    hist = json.load(f)
                self.hq_model.fit(hist.get("trades", []))
            except Exception:
                pass

        self.logger.success(
            f"Model trained. Live loop running. "
            f"Max positions: {self.config.MAX_POSITIONS} | "
            f"Daily loss limit: {self.config.MAX_DAILY_LOSS_PCT:.0%} | "
            f"Trail: {self.config.TRAIL_PCT:.0%} pullback from peak. "
            f"Ctrl+C to stop."
        )

        # Anchor session balance for daily loss tracking
        session_balance = self.client.get_balance() or self.config.INITIAL_BALANCE
        self.monitor.set_session_balance(session_balance)
        self.monitor.start()

        peak_equity          = session_balance
        last_trade_window    = None
        live_window_entries  = 0    # tracks entries in current 15-min window
        live_current_window  = None # which window live_window_entries counts
        live_trades: List[Dict] = []   # accumulate for HQ retraining
        hq_retrain_every  = 20
        # Periodic RF model retrain — BTC regime shifts during the day,
        # so a model trained at 9am on overnight candles drifts by afternoon.
        # Every 4 hours, pull fresh candles and retrain from scratch.
        model_retrain_interval = 4 * 3600   # seconds
        last_model_retrain     = time.time()

        try:
            while True:
                try:
                    now          = datetime.now(timezone.utc)
                    minutes_left = self.get_minutes_remaining()
                    now_window   = now - timedelta(
                        minutes=now.minute % 15,
                        seconds=now.second,
                        microseconds=now.microsecond,
                    )

                    # Reset per-window entry counter when a new window starts
                    if now_window != live_current_window:
                        live_current_window = now_window
                        live_window_entries = 0

                    # ── Status heartbeat every poll ───────────────────────
                    live_balance = self.client.get_balance() or session_balance
                    if live_balance > peak_equity:
                        peak_equity = live_balance
                    cb_scale, cb_tier = self._circuit_breaker_scale(live_balance, peak_equity)

                    df_live       = self.data.get_candles(days=3, quiet=True)
                    prediction    = self.predictor.predict(df_live) if not df_live.empty else {}

                    # ── Periodic model retrain ────────────────────────────────
                    # Retrain every 4 hours on fresh candles. BTC intraday regime
                    # shifts (e.g. US open vs afternoon drift) mean a morning-trained
                    # model loses edge by the afternoon.
                    if time.time() - last_model_retrain >= model_retrain_interval:
                        self.logger.info("Scheduled model retrain (4hr interval)...")
                        retrain_df = self.data.get_candles(days=15, quiet=True)
                        if not retrain_df.empty and self.predictor.train(retrain_df):
                            self.logger.info("Model retrained successfully.")
                        else:
                            self.logger.warning("Retrain failed — keeping prior model.")
                        last_model_retrain = time.time()

                    # ── Real Kalshi prices (not estimated from BTC candles) ───
                    # market_implied_prob() estimates prices from momentum math —
                    # it doesn't match the actual Kalshi order book and causes
                    # valid trades to be skipped. Fetch real prices first,
                    # fall back to estimate only if API unavailable.
                    live_prices = self.client.get_live_prices()
                    if live_prices:
                        market_prices = {
                            "yes": live_prices["yes"],
                            "no":  live_prices["no"],
                        }
                        # Override minutes_left with actual market close time
                        if live_prices["mins_left"] > 0:
                            minutes_left = live_prices["mins_left"]
                    else:
                        # Fallback to estimated prices — API unavailable or returned no markets.
                        # Errors from get_live_prices() are printed by the method itself.
                        market_prices = (self.scorer.market_implied_prob(df_live)
                                         if not df_live.empty
                                         else {"yes": 0.5, "no": 0.5})

                    # ── Real Kalshi order book — fetch unconditionally ────────
                    # Always fetch the book as soon as we have a ticker.
                    # The book's ask prices are always live; market object bid/ask
                    # can lag behind (last_price is the last TRADE, not current market).
                    # After the book arrives we update market_prices from it so
                    # find_cheap_side sees the real current ask, not a stale mid.
                    book = {}
                    ticker_now = live_prices.get("ticker", "") if live_prices else ""
                    if ticker_now:
                        book = self.client.get_orderbook(ticker_now)
                        if book.get("ok"):
                            # YES ask = what you pay to buy YES right now (always live)
                            # NO  ask = 100 - best YES bid  (what you pay to buy NO)
                            yes_ask_c = book["yes_ask_cents"]
                            no_ask_c  = book["no_ask_cents"]
                            if yes_ask_c > 0 and no_ask_c > 0:
                                market_prices = {
                                    "yes": round(yes_ask_c / 100, 4),
                                    "no":  round(no_ask_c  / 100, 4),
                                }

                    cheap_side, market_price = self.scorer.find_cheap_side(market_prices, self.config)

                    # Binance vol_surge — kept for status display and backtest fallback
                    vol_surge = 1.0
                    try:
                        vol_20    = df_live["volume"].iloc[-20:].mean()
                        vol_now   = float(df_live["volume"].iloc[-1])
                        vol_surge = vol_now / vol_20 if vol_20 > 0 else 1.0
                    except Exception:
                        pass

                    # ── Book-aware momentum score ─────────────────────────────
                    # When the Kalshi book is live, recompute momentum without the
                    # vol_surge component — book spread/depth already handles liquidity,
                    # so vol_surge would double-penalise quiet-but-fillable setups.
                    # The 0.15 weight is redistributed to consec, RSI slope, body expansion.
                    if book and book.get("ok") and "_row" in prediction:
                        book_mscore = self.predictor._momentum_score(
                            prediction["_row"],
                            prediction.get("direction", "UP"),
                            ignore_vol=True,
                        )
                        prediction = {**prediction, "momentum_score": book_mscore}

                    should, reason = self.should_trade(
                        prediction, cheap_side, market_price, minutes_left,
                        window_entries=live_window_entries, volume_surge=vol_surge,
                        candle_time=now, book=book,
                    )

                    # ── Single-line overwriting status — no log spam ──────
                    price_src = "real" if live_prices else "est"
                    time_str  = _est_str(now)

                    _poll = (self.config.POLL_FAST
                             if self.config.LAST_ENTRY_CUTOFF < minutes_left <= self.config.POLL_ZONE_MINS
                             else self.config.POLL_IDLE)

                    # Book summary for status line
                    if book and book.get("ok"):
                        spd = book["spread_cents"]
                        if cheap_side == PositionType.YES:
                            dep = book["yes_ask_depth"]
                            ask = book["yes_ask_cents"]
                        elif cheap_side == PositionType.NO:
                            dep = book["no_ask_depth"]
                            ask = book["no_ask_cents"]
                        else:
                            dep, ask = 0, 0
                        book_str = f"spd:{spd}c dep:{dep}@{ask}c"
                    else:
                        book_str = f"vol:{vol_surge:.2f}x"

                    status = (
                        f"[{time_str}] "
                        f"BAL=${live_balance:.2f} | "
                        f"YES={market_prices['yes']:.0%} NO={market_prices['no']:.0%} [{price_src}] | "
                        f"mom={prediction.get('momentum_score',0):.2f} {book_str} "
                        f"CB={cb_tier} | {minutes_left}min | poll:{_poll}s | "
                        f"{'>> '+reason if should else reason.split('(')[0].strip()}"
                    )
                    # Pad to terminal width so prior longer lines are fully erased
                    print(f"\r{status:<140}", end="", flush=True)

                    # ── Entry gate checks ─────────────────────────────────
                    entry_blocked  = False
                    blocked_reason = ""

                    if self.monitor.is_daily_loss_tripped():
                        entry_blocked  = True
                        blocked_reason = "daily loss limit hit"
                        self.logger.warning("Daily loss limit — no new entries today")

                    if self.monitor.active_count() >= self.config.MAX_POSITIONS:
                        entry_blocked  = True
                        blocked_reason = f"max positions ({self.config.MAX_POSITIONS}) open"

                    if now_window == last_trade_window:
                        entry_blocked  = True
                        blocked_reason = "already traded this window"

                    if not should or entry_blocked or cb_scale == 0.0:
                        # Show why the gate blocked even though signal was green
                        if should and entry_blocked:
                            gate_status = status.rstrip() + f"  [GATE: {blocked_reason}]"
                            print(f"\r{gate_status:<160}", end="", flush=True)
                        if self.config.LAST_ENTRY_CUTOFF < minutes_left <= self.config.POLL_ZONE_MINS:
                            time.sleep(self.config.POLL_FAST)
                        else:
                            time.sleep(self.config.POLL_IDLE)
                        continue

                    # ── HQ model gate ─────────────────────────────────────
                    entry_price  = self.simulator.contract_cost(market_price, minutes_left)
                    model_prob   = prediction["prob_up"] if cheap_side == PositionType.YES \
                                   else prediction["prob_down"]
                    mscore       = prediction.get("momentum_score", 0.65)
                    net_cost_per = entry_price + self.config.FEE_PER_CONTRACT
                    ev_edge      = model_prob - (net_cost_per / self.config.CONTRACT_PAYOUT)

                    regime = 0.0
                    try:
                        feat_df = self.predictor._compute_features(df_live)
                        if not feat_df.empty and "regime" in feat_df.columns:
                            regime = float(feat_df["regime"].iloc[-1])
                    except Exception:
                        pass

                    hq_score = self.hq_model.score(
                        entry_price, model_prob, ev_edge,
                        mscore, vol_surge, regime, now,
                    )
                    if hq_score < self.config.HQ_MIN_PROB:
                        if self.config.LAST_ENTRY_CUTOFF < minutes_left <= self.config.POLL_ZONE_MINS:
                            time.sleep(self.config.POLL_FAST)
                        else:
                            time.sleep(self.config.POLL_IDLE)
                        continue

                    # ── Size + place order ───────────────────────────────
                    # ticker_now already comes from live_prices at the top of
                    # the loop — no need for a second get_btc_market() call.
                    if not ticker_now:
                        self.logger.warning("No ticker from live prices — skipping")
                        time.sleep(self.config.POLL_IDLE)
                        continue

                    contracts, kelly_pct = self._size_position(
                        live_balance, net_cost_per, model_prob, mscore, cb_scale,
                        ev_edge=ev_edge,
                    )
                    price_cents = int(entry_price * 100)

                    # ── Place order ───────────────────────────────────────
                    order = self.client.place_order(
                        ticker=ticker_now,
                        side=cheap_side,
                        contracts=contracts,
                        limit_price_cents=price_cents,
                    )

                    # Lock this window regardless of order outcome.
                    # If the order failed, retrying every 5s won't fix it —
                    # it'll just spam the API until the window closes.
                    last_trade_window    = now_window
                    live_window_entries += 1

                    if order:
                        # Register with position monitor for trailing TP
                        self.monitor.register(
                            ticker=ticker_now,
                            side=cheap_side,
                            contracts=contracts,
                            entry_price=entry_price,
                            model_prob=model_prob,
                            vol_surge=vol_surge,
                            minutes_remaining=minutes_left,
                        )
                        # ── Trade alert — hard to miss ────────────────────────
                        payout_target = net_cost_per * self.config.TAKE_PROFIT_MULT
                        risk_dollars  = round(contracts * net_cost_per, 2)
                        win_dollars   = round(contracts * (self.config.CONTRACT_PAYOUT - net_cost_per), 2)
                        book_line = ""
                        if book and book.get("ok"):
                            if cheap_side == PositionType.YES:
                                dep = book["yes_ask_depth"]
                                ask = book["yes_ask_cents"]
                            else:
                                dep = book["no_ask_depth"]
                                ask = book["no_ask_cents"]
                            book_line = (
                                f"  Book    : spread {book['spread_cents']}c  |  "
                                f"{dep} contracts @ {ask}c ask\n"
                            )
                        alert = _green(
                            f"\n{'='*60}\n"
                            f"  TRADE PLACED\n"
                            f"  {cheap_side.value}  {contracts} contract(s)  @  {price_cents}c\n"
                            f"  Ticker  : {ticker_now}\n"
                            f"  Risk    : ${risk_dollars}  |  Win: ${win_dollars}\n"
                            f"  Model   : {model_prob:.0%}  EV: {ev_edge:+.0%}  Mom: {mscore:.2f}\n"
                            f"  Kelly   : {kelly_pct:.1%}  HQ: {hq_score:.2f}\n"
                            f"{book_line}"
                            f"  TP target: {payout_target:.0%}  Trail: {self.config.TRAIL_PCT:.0%} pullback\n"
                            f"  Time    : {time_str}\n"
                            f"{'='*60}"
                        )
                        print(alert, flush=True)
                        # Accumulate for HQ retraining (exit_type filled later)
                        live_trades.append({
                            "time":           now.isoformat(),
                            "entry_price":    round(entry_price, 4),
                            "model_prob":     round(model_prob, 4),
                            "ev_edge":        round(ev_edge, 4),
                            "momentum_score": round(mscore, 4),
                            "vol_surge":      round(vol_surge, 3),
                            "regime":         round(regime, 1),
                            "exit_type":      "pending",
                            "win":            False,
                            "pnl":            0.0,
                        })
                        # Periodically retrain HQ on live trade history
                        if len(live_trades) % hq_retrain_every == 0:
                            self.hq_model.fit(live_trades)

                    if not order:
                        print(_red(f"\n[ORDER FAILED] Signal was valid — check [ERR] above. "
                                   f"Window locked to prevent retry spam."), flush=True)

                    # Back off after placing (or attempting) a trade.
                    # Sleep long enough to clear the current window without hammering.
                    secs_in_window = (now.minute % 15) * 60 + now.second
                    secs_left_in_window = max(0, 15 * 60 - secs_in_window)
                    sleep_time = max(self.config.POLL_DONE,
                                     secs_left_in_window + self.config.POLL_FAST)
                    time.sleep(min(sleep_time, 900))  # cap at 15 min

                except Exception as e:
                    self.logger.error(f"Live loop error: {e}")
                    time.sleep(self.config.POLL_IDLE)

        except KeyboardInterrupt:
            self.logger.info("Ctrl+C — shutting down cleanly...")
        finally:
            self.monitor.stop()
            self.logger.info("Live mode stopped. All monitor threads joined.")

            # ── Persist live trades to disk ──────────────────────────────────
            # Merge into existing trade history so HQ model survives restarts.
            if live_trades:
                try:
                    existing = {"trades": [], "summary": {}}
                    if os.path.exists(self.config.TRADE_HISTORY):
                        with open(self.config.TRADE_HISTORY, encoding="utf-8") as f:
                            existing = json.load(f)
                    existing_trades = existing.get("trades", [])
                    existing_trades.extend(live_trades)
                    existing["trades"] = existing_trades
                    with open(self.config.TRADE_HISTORY, "w", encoding="utf-8") as f:
                        json.dump(existing, f, indent=2)
                    self.logger.success(
                        f"Saved {len(live_trades)} live trade(s) → {self.config.TRADE_HISTORY}"
                    )
                except Exception as e:
                    self.logger.error(f"Failed to save live trades: {e}")

    # ── Report ────────────────────────────────────────────────────────────────

    def _report_results(self, trades: List[Dict], equity_curve: List[float],
                        skipped: Dict[str, int] = None):
        if not trades:
            self.logger.warning("No trades executed - filters may be too tight")
            if skipped:
                print("\nTop skip reasons:")
                for r, c in sorted(skipped.items(), key=lambda x: -x[1])[:5]:
                    print(f"  {c:>5}x  {r}")
            return

        wins      = sum(1 for t in trades if t["win"])
        losses    = len(trades) - wins
        win_rate  = wins / len(trades)
        total_pnl = sum(t["pnl"] for t in trades)
        final_eq  = equity_curve[-1]
        total_ret = (final_eq / self.config.INITIAL_BALANCE) - 1

        peak = self.config.INITIAL_BALANCE
        max_dd = 0.0
        for eq in equity_curve:
            if eq > peak: peak = eq
            dd = (peak - eq) / peak
            if dd > max_dd: max_dd = dd

        gross_profit  = sum(t["pnl"] for t in trades if t["pnl"] > 0)
        gross_loss    = abs(sum(t["pnl"] for t in trades if t["pnl"] < 0))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")
        avg_entry  = sum(t.get("net_cost", t["entry_price"]) for t in trades) / len(trades)
        avg_ev     = sum(t["ev_edge"] for t in trades) / len(trades)
        avg_mom    = sum(t["momentum_score"] for t in trades) / len(trades)
        avg_kelly  = sum(t.get("kelly_pct", 0) for t in trades) / len(trades)
        breakeven_wr = avg_entry / self.config.CONTRACT_PAYOUT

        # TP/SL/expiry breakdown
        tp_trades  = [t for t in trades if "TP" in t.get("exit_type", "expiry")]
        sl_trades  = [t for t in trades if "SL" in t.get("exit_type", "expiry")]
        exp_trades = [t for t in trades if t.get("exit_type", "expiry") == "expiry"]
        total_fees = sum(t.get("contracts", 0) * self.config.FEE_PER_CONTRACT for t in trades)

        self.logger.success(f"Backtest complete - {len(trades)} trades")

        print(f"\n{'='*60}")
        print("WAVE RIDER RESULTS")
        print(f"{'='*60}")
        print(f"Initial Equity:    ${self.config.INITIAL_BALANCE:>10,.2f}")
        print(f"Final Equity:      ${final_eq:>10,.2f}")
        ret_str = f"Total Return:      {total_ret:>10.2%}"
        print(_green(ret_str) if total_ret > 0 else _red(ret_str))
        print(f"Total P&L:         ${total_pnl:>10,.2f}")
        print(f"Total Fees Paid:   ${total_fees:>10,.2f}  (${self.config.FEE_PER_CONTRACT:.2f}/contract)")

        print(f"\nExit Breakdown:")
        for label, bucket in [("Take Profit", tp_trades), ("Stop Loss", sl_trades), ("Held to Expiry", exp_trades)]:
            if not bucket: continue
            bwr  = sum(1 for t in bucket if t["win"]) / len(bucket)
            bpnl = sum(t["pnl"] for t in bucket)
            print(f"  {label:<16}: {len(bucket):>4} trades | WR {bwr:.0%} | P&L ${bpnl:>+,.2f}")

        print(f"\nStrategy Quality:")
        print(f"  Avg net cost:    {avg_entry:>8.0%}  (entry + fee)")
        print(f"  Avg EV edge:     {avg_ev:>8.1%}")
        print(f"  Avg mom score:   {avg_mom:>8.2f}")
        print(f"  Avg Kelly risk:  {avg_kelly:>8.1%}  (floor {self.config.MIN_RISK_PCT:.1%}, base cap {self.config.MAX_RISK_PCT:.1%}, EV cap {self.config.EV_SCALE_CAP:.1%})")

        print(f"\nTrade Stats:")
        print(f"  Wins:            {wins:>8}")
        print(f"  Losses:          {losses:>8}")
        print(f"  Win Rate:        {win_rate:>8.1%}")
        print(f"  Breakeven WR:    {breakeven_wr:>8.1%}  (at avg {avg_entry:.0%} entry)")

        print(f"\nRisk Metrics:")
        print(f"  Max Drawdown:    {max_dd:>8.2%}")
        print(f"  Profit Factor:   {profit_factor:>8.2f}")

        # Kelly distribution: how often did each risk band fire?
        kelly_vals = [t.get("kelly_pct", 0) for t in trades]
        at_floor  = sum(1 for k in kelly_vals if k <= self.config.MIN_RISK_PCT + 0.001)
        at_cap    = sum(1 for k in kelly_vals if k >= self.config.MAX_RISK_PCT - 0.001)  # near base cap or above
        at_mid    = len(trades) - at_floor - at_cap
        print(f"\nKelly Sizing Distribution:")
        print(f"  At floor (<={self.config.MIN_RISK_PCT:.1%}): {at_floor:>4} trades ({at_floor/len(trades):.0%})")
        print(f"  Mid range:         {at_mid:>4} trades ({at_mid/len(trades):.0%})")
        print(f"  At/above base cap (>={self.config.MAX_RISK_PCT:.1%}): {at_cap:>4} trades ({at_cap/len(trades):.0%})")

        # Win rate for high-Kelly vs low-Kelly trades
        high_k = [t for t in trades if t.get("kelly_pct", 0) >= self.config.MAX_RISK_PCT * 0.8]
        low_k  = [t for t in trades if t.get("kelly_pct", 0) <= self.config.MIN_RISK_PCT * 2]
        if high_k:
            hk_wr  = sum(1 for t in high_k if t["win"]) / len(high_k)
            hk_pnl = sum(t["pnl"] for t in high_k)
            print(f"  High-Kelly WR:     {hk_wr:.1%} on {len(high_k)} trades | P&L ${hk_pnl:>+,.2f}")
        if low_k:
            lk_wr  = sum(1 for t in low_k if t["win"]) / len(low_k)
            lk_pnl = sum(t["pnl"] for t in low_k)
            print(f"  Low-Kelly WR:      {lk_wr:.1%} on {len(low_k)} trades | P&L ${lk_pnl:>+,.2f}")

        for label, lo, hi in [("15-20c", 0.15, 0.20), ("20-27c", 0.20, 0.27), ("27-32c", 0.27, 0.32)]:
            bucket = [t for t in trades if lo <= t["entry_price"] < hi]
            if bucket:
                bwr  = sum(1 for t in bucket if t["win"]) / len(bucket)
                bpnl = sum(t["pnl"] for t in bucket)
                print(f"  {label}: {len(bucket):>4} trades | WR {bwr:.1%} | P&L ${bpnl:>+,.2f}")

        # Circuit breaker activity
        cb_paused   = sum(1 for t in trades if t.get("cb_tier","").startswith("PAUSED"))
        cb_reduced  = sum(1 for t in trades if "size" in t.get("cb_tier",""))
        cb_full     = len(trades) - cb_paused - cb_reduced
        print(f"\nCircuit Breaker Activity:")
        print(f"  Full size:  {cb_full:>4} trades ({cb_full/len(trades):.0%})")
        print(f"  Reduced:    {cb_reduced:>4} trades ({cb_reduced/len(trades):.0%})")
        print(f"  Paused:     {cb_paused:>4} trades ({cb_paused/len(trades):.0%})")

        # Compounding health: risk % should stay roughly constant (true Kelly)
        early_risk = sum(t["kelly_pct"] for t in trades[:len(trades)//3]) / max(1, len(trades)//3)
        late_risk  = sum(t["kelly_pct"] for t in trades[-len(trades)//3:]) / max(1, len(trades)//3)
        print(f"\nKelly Compounding Health:")
        print(f"  Avg risk% (first third):  {early_risk:.1%}")
        print(f"  Avg risk% (last third):   {late_risk:.1%}")
        if late_risk < early_risk * 0.5:
            # Check if it's circuit breaker (correct) or a different problem
            cb_reduced_late = sum(1 for t in trades[-len(trades)//3:] if t.get("cb_tier","full") != "full")
            if cb_reduced_late > len(trades)//6:
                print(_yellow("  [CB] Risk% fell due to drawdown - circuit breaker working correctly"))
            else:
                print(_yellow("  [!] Risk% collapsed unexpectedly - check position sizing config"))
        elif late_risk >= early_risk * 0.9:
            print(_green("  [OK] Risk% stable - true compounding active"))

        if skipped:
            print(f"\nTop skip reasons ({sum(skipped.values())} candles skipped):")
            for r, c in sorted(skipped.items(), key=lambda x: -x[1])[:4]:
                print(f"  {c:>5}x  {r}")

        print(f"{'='*60}\n")

        results = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "strategy":  "wave_rider",
            "config": {
                "price_min":      self.config.CONTRACT_PRICE_MIN,
                "price_max":      self.config.CONTRACT_PRICE_MAX,
                "min_model_prob": self.config.MIN_MODEL_PROB,
                "min_ev_edge":    self.config.MIN_EV_EDGE,
                "min_momentum":   self.config.MIN_MOMENTUM_SCORE,
                "kelly_fraction": self.config.KELLY_FRACTION,
                "cb_tier1":        self.config.CB_TIER1,
            },
            "summary": {
                "total_trades":  len(trades),
                "win_rate":      round(win_rate, 4),
                "total_return":  round(total_ret, 4),
                "max_drawdown":  round(max_dd, 4),
                "profit_factor": round(profit_factor, 4) if profit_factor != float("inf") else None,
                "final_equity":  round(final_eq, 2),
                "avg_entry":     round(avg_entry, 4),
                "avg_ev_edge":   round(avg_ev, 4),
                "avg_kelly_pct": round(avg_kelly, 4),
            },
            "trades": trades,
        }
        with open(self.config.TRADE_HISTORY, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        self.logger.success(f"Results saved -> {self.config.TRADE_HISTORY}")


# ── Entry point ───────────────────────────────────────────────────────────────

_ENV_TEMPLATE = r"""# ============================================================
# KALSHI WAVE RIDER BOT — .env configuration
# All values are optional. Defaults shown. Uncomment to override.
# Place this file in the same folder as Daytrader.py
# ============================================================

# ── Kalshi API credentials (required for live mode) ──────────
KALSHI_API_KEY=your_api_key_here
# Use full absolute path — putting the filename alone won't work if run from another directory
KALSHI_PRIVATE_KEY_FILE=C:\Users\kyler\Documents\Scripts\Kalshi\kalshi_private.pem

# ── Entry filter ─────────────────────────────────────────────
CONTRACT_PRICE_MIN=0.12        # min contract price to enter (0.0 – 1.0)
CONTRACT_PRICE_MAX=0.25        # max contract price (27-32c has poor WR)
MIN_MODEL_PROB=0.35            # min RF model probability required
MIN_EV_EDGE=0.10               # min fee-adjusted expected value edge
MIN_MOMENTUM_SCORE=0.65        # min momentum score — validated at 44.6% WR
                               # 0.57 = 1 consec candle + slight RSI tick (live w/ book)
                               # 0.65 = 2-3 consec + vol surge (backtest validated)
LAST_ENTRY_CUTOFF=4            # stop entering if < N minutes remain in window
ENTRY_OPEN_CUTOFF=0            # skip first N minutes of each window — 0 = enter immediately

# ── Poll rate (live mode, seconds) ───────────────────────────
POLL_FAST=5                    # poll interval inside the action zone (seconds)
POLL_IDLE=20                   # poll interval outside the action zone (seconds)
POLL_DONE=60                   # sleep after placing a trade — skips to next window
POLL_ZONE_MINS=12              # action zone opens when <= N minutes remain in window

# ── Fees ─────────────────────────────────────────────────────
FEE_PER_CONTRACT=0.02          # Kalshi fee per contract ($)

# ── Take profit ──────────────────────────────────────────────
TAKE_PROFIT_MULT=3.5           # hard TP ceiling as multiple of net cost
TRAIL_PCT=0.18                 # trailing stop: sell if price pulls back 18% from peak
TRAIL_MIN_GAIN=2.00            # arm trail at 2x net cost — proven 0% WR at 1.10, use 2.00
STOP_LOSS_ENABLED=false        # not recommended for binary contracts

# ── Kalshi order book quality (live mode) ────────────────────
MAX_SPREAD_CENTS=8             # max bid-ask spread in cents — 8c is a reasonable ceiling
MIN_BOOK_DEPTH=2               # min contracts at best ask on our side

# ── Volume filter (backtest only — live uses book data) ───────
VOLUME_FILTER=true
MIN_VOLUME_SURGE=0.30

# ── Position limits ───────────────────────────────────────────
MAX_ENTRIES_PER_WINDOW=2       # max entries per 15-min window — 1 is safer early on

# ── Kelly position sizing ─────────────────────────────────────
# IMPORTANT: update INITIAL_BALANCE to your current Kalshi balance before starting.
# The circuit breaker uses this as the floor for peak equity.
# If set to 1000 and your balance is 110, the CB thinks you're at 89% DD permanently.
INITIAL_BALANCE=109.90         # ← UPDATE THIS before each session
KELLY_FRACTION=0.50            # fractional Kelly (0.5 = half-Kelly)
MAX_RISK_PCT=0.04              # base risk cap per trade
MIN_RISK_PCT=0.005             # floor: always risk at least 0.5%

# ── EV-scaled sizing ──────────────────────────────────────────
EV_SCALE_MIN_EDGE=0.10
EV_SCALE_MAX_EDGE=0.50
EV_SCALE_KELLY=1.50
EV_SCALE_CAP=0.07              # risk cap at max EV

# ── Drawdown circuit breaker ──────────────────────────────────
CB_TIER1=0.13                  # DD > 13%: reduce to 50% size
CB_TIER2=0.17                  # DD > 17%: reduce to 25% size
CB_TIER3=0.25                  # DD > 25%: pause entirely
CB_SCALE1=0.50
CB_SCALE2=0.25

# ── Market conflict gate ──────────────────────────────────────
# Live only — blocks entries where opposite side is priced above this.
# 0.70 = skip NO trades when YES > 70% (near-resolved contract).
# Live session data: YES=72%, YES=76%, YES=78% entries all expired at 99%.
MAX_MARKET_PRICE_PCT=0.70

# ── Hold quality model ────────────────────────────────────────
HQ_MIN_PROB=0.40               # min HQ score to allow entry (0 = disabled)
HQ_MIN_TRADES=30               # trades needed before HQ model activates

# ── Live trading safety ───────────────────────────────────────
MAX_DAILY_LOSS_PCT=0.10        # halt new entries if down 10% from session open
MAX_POSITIONS=3                # max concurrent open positions
MAX_CONTRACTS=75               # hard ceiling per trade (Kalshi book depth)

# ── Telegram alerts (optional) ────────────────────────────────
# Sends trade placed / exit / daily loss limit alerts.
# Get token: @BotFather on Telegram. Get chat ID: @userinfobot.
TELEGRAM_BOT_TOKEN=
TELEGRAM_CHAT_ID=

# ── Model retraining (live mode) ──────────────────────────────
# The bot retrains the RF model every 4 hours automatically.
# Tune this if you want more/less frequent retrains.
# MODEL_RETRAIN_HOURS=4  (hardcoded — not yet .env configurable)
"""


def _print_env_template():
    print("\n" + "=" * 60)
    print(".env TEMPLATE  (copy → paste → fill in your keys)")
    print("=" * 60)
    print(_ENV_TEMPLATE)
    print("=" * 60 + "\n")


def main():
    print("=" * 60)
    print("KALSHI BITCOIN BOT - WAVE RIDER")
    print("=" * 60)

    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    env_exists = os.path.exists(env_path)

    config = Config()

    # ── Startup diagnostics ────────────────────────────────────────────────────
    print(f"\n  .env : {env_path if env_exists else 'NOT FOUND — using all defaults'}")
    print(f"  Data : Binance public API (no key needed)")
    print(f"  API  : {'SET (' + config.KALSHI_API_KEY[:6] + '...)' if config.KALSHI_API_KEY else 'NOT SET — live mode disabled'}")
    print(f"  KEY  : {'SET' if config.KALSHI_PRIVATE_KEY else 'NOT SET — live mode disabled'}")
    print(f"  Bal  : ${config.INITIAL_BALANCE:.2f}  |  Kelly {config.KELLY_FRACTION:.0%}  |  "
          f"MaxRisk {config.MAX_RISK_PCT:.1%}  |  CB {config.CB_TIER1:.0%}/{config.CB_TIER2:.0%}/{config.CB_TIER3:.0%}")
    print(f"  Price: {config.CONTRACT_PRICE_MIN:.0%}–{config.CONTRACT_PRICE_MAX:.0%}  |  "
          f"MinProb {config.MIN_MODEL_PROB:.0%}  |  MinEV {config.MIN_EV_EDGE:.0%}  |  "
          f"Mom {config.MIN_MOMENTUM_SCORE:.2f} "
          f"(live: book-aware, no vol penalty  |  backtest: vol-inclusive)")
    print(f"  MarketConflict: other side <= {config.MAX_MARKET_PRICE_PCT:.0%} "
          f"({'active' if config.MAX_MARKET_PRICE_PCT < 1.0 else 'disabled'})")
    print(f"  Entry: open_cutoff={config.ENTRY_OPEN_CUTOFF}min  late_cutoff={config.LAST_ENTRY_CUTOFF}min  "
          f"zone={config.POLL_ZONE_MINS}min")
    print(f"  Poll : fast={config.POLL_FAST}s  idle={config.POLL_IDLE}s  done={config.POLL_DONE}s")
    print(f"  Book : max_spread={config.MAX_SPREAD_CENTS}c  min_depth={config.MIN_BOOK_DEPTH} contracts")
    print()

    mode = input("\nMode - [b]acktest / [l]ive / [e]nv template? (default: b): ").strip().lower()
    if mode == "e":
        _print_env_template()
        return
    bot  = KalshiBot(config)

    if mode == "l":
        bot.run_live()
    else:
        days = input("Backtest days (default 15): ").strip()
        bot.run_backtest(days=int(days) if days.isdigit() else 15)


if __name__ == "__main__":
    try:
        import pandas, numpy, sklearn, ta, requests
    except ImportError:
        print("Installing dependencies...")
        os.system("pip install pandas numpy scikit-learn ta requests colorama python-dotenv")
        sys.exit(0)

    main()