"""
NN Trader V2 — long/flat daily-bar neural-network paper-trading bot.

Install:
    python -m pip install yfinance scikit-learn pandas numpy joblib alpaca-py

Environment (Alpaca paper account):
    ALPACA_KEY=...
    ALPACA_SECRET=...

Examples:
    python nn_trader_v2.py train SPY
    python nn_trader_v2.py backtest SPY
    python nn_trader_v2.py trade SPY

Important:
    - Trading is paper-only by default. This file deliberately refuses live trading.
    - Run trade only after the US market has closed and the daily bar is complete.
    - The backtest models a signal formed after close, entered at the next session's
      open, and held until the following session's open. It is still a simplified
      simulation; it cannot reproduce real fills, spreads, market impact, taxes,
      corporate-action timing, or broker outages.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.metrics import accuracy_score, brier_score_loss
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# ------------------------------ Configuration ------------------------------

@dataclass(frozen=True)
class Config:
    buy_threshold: float = 0.55
    transaction_cost: float = 0.0010       # 10 bps per position change, one-way
    max_position_pct: float = 0.20         # maximum cash/equity allocation per trade
    training_years: int = 15
    live_data_years: int = 2
    walk_forward_splits: int = 5
    min_train_rows: int = 750
    max_iter: int = 400
    random_state: int = 42
    max_data_age_days: int = 7
    paper_trading: bool = True


CFG = Config()
FEATURES = [
    "r1", "r5", "r10", "r20",
    "vol10", "vol20", "rsi", "ma_ratio", "vol_chg",
]
MODEL_DIR = Path("models")
LOG_DIR = Path("logs")


def setup_logging() -> None:
    LOG_DIR.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(LOG_DIR / "nn_trader_v2.log", encoding="utf-8"),
        ],
    )


def validate_symbol(symbol: str) -> str:
    symbol = symbol.strip().upper()
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9.\-]{0,14}", symbol):
        raise ValueError(f"Invalid ticker symbol: {symbol!r}")
    return symbol


def model_path(symbol: str) -> Path:
    MODEL_DIR.mkdir(exist_ok=True)
    return MODEL_DIR / f"{symbol}_model.joblib"


# ------------------------------- Market data -------------------------------

def load_data(symbol: str, years: int = CFG.training_years) -> pd.DataFrame:
    """Download adjusted daily OHLCV data and normalize yfinance column formats."""
    symbol = validate_symbol(symbol)
    raw = yf.download(
        symbol,
        period=f"{years}y",
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=False,
    )

    if raw is None or raw.empty:
        raise ValueError(f"No market data returned for {symbol}")

    # yfinance may return either flat columns or a MultiIndex, depending on version.
    if isinstance(raw.columns, pd.MultiIndex):
        if symbol in raw.columns.get_level_values(-1):
            raw.columns = raw.columns.get_level_values(0)
        else:
            raw.columns = raw.columns.get_level_values(0)

    raw.columns = [str(col).strip().title() for col in raw.columns]
    required = {"Open", "High", "Low", "Close", "Volume"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"{symbol}: missing required columns: {sorted(missing)}")

    df = raw.loc[:, ["Open", "High", "Low", "Close", "Volume"]].copy()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["Open", "Close", "Volume"])

    if df.empty:
        raise ValueError(f"{symbol}: no valid OHLCV rows after cleaning")
    if (df[["Open", "Close"]] <= 0).any().any():
        raise ValueError(f"{symbol}: found non-positive prices")
    if (df["Volume"] < 0).any():
        raise ValueError(f"{symbol}: found negative volume")

    return df


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build features using information available at that day's close."""
    if not {"Close", "Volume"}.issubset(df.columns):
        raise ValueError("Feature input must contain Close and Volume")

    close = df["Close"].astype(float)
    volume = df["Volume"].astype(float)
    ret = close.pct_change()

    features = pd.DataFrame(index=df.index)
    for window in (1,  5, 10, 20):
        features[f"r{window}"] = close.pct_change(window)

    features["vol10"] = ret.rolling(10, min_periods=10).std()
    features["vol20"] = ret.rolling(20, min_periods=20).std()

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).rolling(14, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    # Explicit handling for monotonic rises/falls and flat periods.
    rsi = rsi.mask((loss == 0) & (gain > 0), 100)
    rsi = rsi.mask((gain == 0) & (loss > 0), 0)
    rsi = rsi.mask((gain == 0) & (loss == 0), 50)
    features["rsi"] = rsi

    features["ma_ratio"] = close / close.rolling(50, min_periods=50).mean() - 1
    features["vol_chg"] = volume.pct_change(5).replace([np.inf, -np.inf], np.nan)

    return features[FEATURES].replace([np.inf, -np.inf], np.nan)


def make_supervised_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Row t features are known after close t.
    Target/return is open(t+2) / open(t+1) - 1:
    enter at the next session's open and hold to the following session's open.
    """
    features = make_features(df)
    next_open = df["Open"].shift(-1)
    following_open = df["Open"].shift(-2)
    forward_return = following_open / next_open - 1.0

    data = features.copy()
    data["fwd"] = forward_return
    data["y"] = (forward_return > 0).astype("float")
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    data["y"] = data["y"].astype(int)

    if len(data) < CFG.min_train_rows:
        raise ValueError(
            f"Only {len(data)} usable rows; need at least {CFG.min_train_rows}. "
            "Try a longer history or review the ticker."
        )
    if data["y"].nunique() < 2:
        raise ValueError("Training data contains only one target class")
    return data


# ------------------------------- Model --------------------------------------

def build_model() -> object:
    # early_stopping=False avoids sklearn's random internal validation split.
    # Model selection is performed using chronological walk-forward folds.
    classifier = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        solver="adam",
        alpha=1e-2,
        learning_rate_init=1e-3,
        early_stopping=False,
        max_iter=CFG.max_iter,
        n_iter_no_change=25,
        random_state=CFG.random_state,
    )
    return make_pipeline(StandardScaler(), classifier)


def positive_probability(model: object, X: pd.DataFrame) -> np.ndarray:
    probabilities = model.predict_proba(X)
    classes = model[-1].classes_
    positive_index = np.flatnonzero(classes == 1)
    if len(positive_index) != 1:
        raise ValueError("Model was not trained with a positive class")
    return probabilities[:, int(positive_index[0])]


# ------------------------------ Backtesting ---------------------------------

def max_drawdown(returns: pd.Series) -> float:
    equity = (1.0 + returns).cumprod()
    peak = equity.cummax()
    drawdown = equity / peak - 1.0
    return float(drawdown.min()) if len(drawdown) else 0.0


def performance_report(returns: pd.Series, positions: pd.Series) -> dict:
    returns = returns.dropna()
    if returns.empty:
        raise ValueError("No returns available for performance report")

    equity = (1.0 + returns).cumprod()
    years = max(len(returns) / 252.0, 1 / 252.0)
    total_return = float(equity.iloc[-1] - 1.0)
    cagr = float(equity.iloc[-1] ** (1.0 / years) - 1.0) if equity.iloc[-1] > 0 else -1.0
    daily_vol = float(returns.std(ddof=1)) if len(returns) > 1 else 0.0
    sharpe = (
        float(np.sqrt(252) * returns.mean() / daily_vol)
        if daily_vol > 0 else 0.0
    )
    return {
        "total_return": total_return,
        "cagr": cagr,
        "max_drawdown": max_drawdown(returns),
        "sharpe": sharpe,
        "annualized_volatility": daily_vol * np.sqrt(252),
        "time_in_market": float(positions.reindex(returns.index).mean()),
        "observations": int(len(returns)),
    }


def walk_forward_backtest(data: pd.DataFrame, symbol: str) -> tuple[pd.Series, pd.Series]:
    """Expanding-window chronological evaluation; each row is predicted once."""
    n = len(data)
    first_test = max(CFG.min_train_rows, int(n * 0.60))
    if first_test >= n - 1:
        raise ValueError("Not enough rows for a walk-forward test")

    test_blocks = np.array_split(np.arange(first_test, n), CFG.walk_forward_splits)
    probability_parts = []
    actual_parts = []
    return_parts = []

    for fold, indices in enumerate(test_blocks, start=1):
        if len(indices) == 0:
            continue
        # Purge the final two training rows: their two-session forward labels
        # can overlap the first test observations.
        train_end = max(0, int(indices[0]) - 2)
        train = data.iloc[:train_end]
        test = data.iloc[indices]
        if train["y"].nunique() < 2:
            logging.warning("Skipping fold %d: training data has one class", fold)
            continue

        model = build_model()
        model.fit(train[FEATURES], train["y"])
        probabilities = positive_probability(model, test[FEATURES])

        probability_parts.append(pd.Series(probabilities, index=test.index))
        actual_parts.append(test["y"])
        return_parts.append(test["fwd"])
        logging.info(
            "%s fold %d: trained on %d rows, tested on %d rows",
            symbol, fold, len(train), len(test),
        )

    if not probability_parts:
        raise ValueError("No valid walk-forward folds were produced")

    p = pd.concat(probability_parts).sort_index()
    y = pd.concat(actual_parts).reindex(p.index)
    fwd = pd.concat(return_parts).reindex(p.index)

    positions = (p > CFG.buy_threshold).astype(int)
    # Charge one-way cost whenever exposure changes, including final exit.
    changes = positions.diff().abs()
    changes.iloc[0] = abs(int(positions.iloc[0]))
    # Assume the test portfolio is liquidated at the end of the test window.
    changes.iloc[-1] += abs(int(positions.iloc[-1]))
    strategy_returns = positions * fwd - changes * CFG.transaction_cost

    accuracy = accuracy_score(y, (p > 0.5).astype(int))
    brier = brier_score_loss(y, p)
    strategy_metrics = performance_report(strategy_returns, positions)
    buy_hold_metrics = performance_report(fwd, pd.Series(1, index=fwd.index))

    logging.info("%s walk-forward accuracy: %.3f; Brier score: %.4f", symbol, accuracy, brier)
    logging.info("Strategy metrics: %s", strategy_metrics)
    logging.info("Buy-and-hold metrics: %s", buy_hold_metrics)
    logging.info("Walk-forward trades/position changes: %d", int(changes.sum()))

    return strategy_returns, positions


def train(symbol: str) -> None:
    symbol = validate_symbol(symbol)
    df = load_data(symbol, CFG.training_years)
    data = make_supervised_data(df)

    walk_forward_backtest(data, symbol)

    # Refit on all labelled rows for the next live signal.
    model = build_model()
    model.fit(data[FEATURES], data["y"])

    artifact = {
        "model": model,
        "symbol": symbol,
        "features": FEATURES,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "last_training_bar": str(data.index[-1]),
        "config": asdict(CFG),
    }
    destination = model_path(symbol)
    joblib.dump(artifact, destination)
    logging.info("Saved model: %s", destination)


def backtest(symbol: str) -> None:
    symbol = validate_symbol(symbol)
    df = load_data(symbol, CFG.training_years)
    data = make_supervised_data(df)
    returns, positions = walk_forward_backtest(data, symbol)
    report = performance_report(returns, positions)
    print(f"\n{symbol} walk-forward strategy")
    for key, value in report.items():
        if isinstance(value, float):
            print(f"{key:26s}: {value:.3%}" if "return" in key or "drawdown" in key
                  or "volatility" in key or "market" in key else f"{key:26s}: {value:.3f}")
        else:
            print(f"{key:26s}: {value}")


# ------------------------------ Paper trading -------------------------------

def load_model_artifact(symbol: str) -> dict:
    path = model_path(symbol)
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}. Run train {symbol} first.")

    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or "model" not in artifact:
        raise ValueError("Unexpected model file format; retrain using NN Trader V2")
    if artifact.get("symbol") != symbol:
        raise ValueError("Saved model symbol does not match requested symbol")
    if artifact.get("features") != FEATURES:
        raise ValueError("Saved model feature list differs from current code; retrain")
    return artifact


def trade(symbol: str) -> None:
    """Run one guarded paper-trading decision. No live-trading mode is provided."""
    symbol = validate_symbol(symbol)

    if not CFG.paper_trading:
        raise RuntimeError("This build supports paper trading only")

    key = os.getenv("ALPACA_KEY")
    secret = os.getenv("ALPACA_SECRET")
    if not key or not secret:
        raise EnvironmentError("Set ALPACA_KEY and ALPACA_SECRET environment variables")

    try:
        from alpaca.trading.client import TradingClient
        from alpaca.trading.enums import OrderSide, TimeInForce, QueryOrderStatus
        from alpaca.trading.requests import MarketOrderRequest, GetOrdersRequest
    except ImportError as exc:
        raise ImportError("Install Alpaca SDK with: pip install alpaca-py") from exc

    artifact = load_model_artifact(symbol)
    df = load_data(symbol, CFG.live_data_years)

    # Use the latest available completed daily bar. Alpaca clock prevents
    # trading on an in-progress US session; schedule this job after the close.
    client = TradingClient(key, secret, paper=True)
    clock = client.get_clock()
    if clock.is_open:
        raise RuntimeError("US market is open; refusing to trade on a potentially incomplete daily bar")

    latest_bar = pd.Timestamp(df.index[-1])
    latest_date = latest_bar.date()
    today_utc = datetime.now(timezone.utc).date()
    age_days = (today_utc - latest_date).days
    if age_days > CFG.max_data_age_days:
        raise RuntimeError(
            f"Latest Yahoo Finance bar is {age_days} days old ({latest_date}); refusing to trade"
        )

    features = make_features(df).replace([np.inf, -np.inf], np.nan).dropna()
    if features.empty:
        raise ValueError("Insufficient clean data to generate a trading signal")
    X = features.iloc[[-1]]

    model = artifact["model"]
    probability = float(positive_probability(model, X)[0])
    want_long = probability > CFG.buy_threshold

    # Position lookup failure is fatal: never interpret an API outage as flat.
    positions = client.get_all_positions()
    matching = [p for p in positions if p.symbol.upper() == symbol]
    holding_qty = float(matching[0].qty) if matching else 0.0
    if holding_qty < 0:
        raise RuntimeError(f"{symbol} has a short position; this long/flat bot will not alter it")
    holding = holding_qty > 0

    # Avoid duplicate or conflicting orders for this ticker.
    open_orders = client.get_orders(
        filter=GetOrdersRequest(
            status=QueryOrderStatus.OPEN,
            symbols=[symbol],
        )
    )
    if open_orders:
        logging.warning("%s has %d open order(s); no new order submitted", symbol, len(open_orders))
        return

    # Deterministic per-symbol/per-bar ID provides an additional duplicate guard.
    client_order_id = f"nnv2-{symbol}-{latest_date.strftime('%Y%m%d')}"
    account = client.get_account()

    logging.info(
        "%s signal: P(up)=%.3f, holding=%s, qty=%s, bar=%s, paper=True",
        symbol, probability, holding, holding_qty, latest_date,
    )

    if want_long and not holding:
        cash = float(account.cash)
        equity = float(account.equity)
        budget = min(cash, equity) * CFG.max_position_pct
        if not np.isfinite(budget) or budget < 1.0:
            raise RuntimeError(f"Insufficient available cash for a trade: ${cash:.2f}")

        request = MarketOrderRequest(
            symbol=symbol,
            notional=round(budget, 2),
            side=OrderSide.BUY,
            time_in_force=TimeInForce.DAY,
            client_order_id=client_order_id,
        )
        order = client.submit_order(request)
        logging.info("BUY order submitted: id=%s status=%s notional=$%.2f",
                     order.id, order.status, budget)

    elif not want_long and holding:
        # Alpaca close_position submits the closing order. Open-order check above
        # prevents stacking a second order while another order is pending.
        order = client.close_position(symbol)
        logging.info("CLOSE order submitted: id=%s status=%s", order.id, order.status)
    else:
        logging.info("No action required")


# ---------------------------------- CLI --------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "backtest", "trade"))
    parser.add_argument("symbol", help="Ticker symbol, e.g. SPY")
    args = parser.parse_args()

    setup_logging()
    symbol = validate_symbol(args.symbol)

    try:
        if args.command == "train":
            train(symbol)
        elif args.command == "backtest":
            backtest(symbol)
        elif args.command == "trade":
            trade(symbol)
        return 0
    except Exception:
        logging.exception("Command failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
