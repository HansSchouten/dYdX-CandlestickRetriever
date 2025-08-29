#!/usr/bin/env python
# coding: utf-8

import json
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone, date
import numpy as np
import requests
import pandas as pd
import preprocessing as pp

API_BASE = "https://indexer.dydx.trade/v4/"

LABELS = [
    'open_time',
    'open',
    'high',
    'low',
    'close',
    'volume',
    'quote_asset_volume'
]

def get_markets():
    """Return list of market tickers like 'BTC-USD' from dYdX Indexer."""
    url = f'{API_BASE}/perpetualMarkets'
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    data = r.json()
    # Response has { "markets": { "BTC-USD": {...}, "ETH-USD": {...}, ... } }
    markets = list(data.get('markets', {}).keys())
    # Keep only "-USD" markets (most markets are USD-quoted)
    markets = [m for m in markets if m.endswith('-USD')]
    # remove all markets of which the base is longer than 10 characters
    markets = [m for m in markets if len(m.split('-')[0]) <= 10]
    # convert to list of (base, quote) tuples
    markets = [tuple(m.split('-')) for m in markets]
    return markets

def _map_interval(interval: str) -> str:
    i = interval.lower()
    if i in ("1m","1min","1minute"): return "1MIN"
    if i in ("5m","5min"):           return "5MIN"
    if i in ("15m","15min"):         return "15MIN"
    if i in ("30m","30min"):         return "30MIN"
    if i in ("1h","1hr","60m"):      return "1HOUR"
    if i in ("4h","240m"):           return "4HOUR"
    if i in ("1d","1day","24h"):     return "1DAY"
    return interval.upper()

def _iso_to_ms(iso_str: str) -> int:
    # dYdX uses Zulu timestamps; convert to ms since epoch UTC
    return int(datetime.fromisoformat(iso_str.replace("Z","+00:00")).timestamp() * 1000)

def fetch_latest_candles(symbol: str, interval="1m", limit=1000, retries=5, timeout=30) -> pd.DataFrame:
    """
    Fetch the latest N (~1000 max) candles for a symbol like 'BTC-USD' from dYdX.
    Returns a DataFrame with LABELS columns, sorted ascending by open_time.
    """
    params = {
        "resolution": _map_interval(interval),
        "limit": min(int(limit), 1000)
    }
    url = f"{API_BASE}/candles/perpetualMarkets/{symbol}"

    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            r.raise_for_status()
            payload = r.json()
            candles = payload.get("candles", payload.get("data", []))
            break
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout, ConnectionResetError):
            if attempt == retries - 1:
                return pd.DataFrame([], columns=LABELS)
            time.sleep(5)  # brief backoff (no long sleeps since this runs on a schedule)
        except Exception:
            if attempt == retries - 1:
                return pd.DataFrame([], columns=LABELS)
            time.sleep(5)
    else:
        return pd.DataFrame([], columns=LABELS)

    if not candles:
        return pd.DataFrame([], columns=LABELS)

    rows = []
    for c in candles:
        started_iso = c.get("startedAt") or c.get("started_at")
        if not started_iso:
            continue
        rows.append([
            _iso_to_ms(started_iso),
            float(c.get("open")),
            float(c.get("high")),
            float(c.get("low")),
            float(c.get("close")),
            float(c.get("baseTokenVolume", c.get("volume", 0.0))),  # base
            float(c.get("usdVolume", c.get("quoteVolume", 0.0)))    # USD
        ])

    if not rows:
        return pd.DataFrame([], columns=LABELS)

    df = pd.DataFrame(rows, columns=LABELS).sort_values("open_time").reset_index(drop=True)
    # enforce dtypes
    df["open_time"] = df["open_time"].astype(np.int64)
    for col in ["open","high","low","close","volume","quote_asset_volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

def upsert_last_1000_to_csv(base: str, quote: str, interval="1m"):
    """
    - Loads existing CSV if present.
    - Fetches the latest ~1000 candles from dYdX.
    - Merges, de-dupes on open_time, sorts ascending.
    - Writes CSV + parquet via your pp.* helpers.
    Returns number of NEW rows added.
    """
    symbol = f"{base}-{quote}"

    # Load existing data if present
    try:
        existing = pd.read_csv(f"data/{base}-{quote}.csv")
        if set(LABELS).issubset(existing.columns):
            existing = existing[LABELS]
        else:
            # If schema mismatch, start fresh
            existing = pd.DataFrame([], columns=LABELS)
        old_count = len(existing.index)
    except FileNotFoundError:
        existing = pd.DataFrame([], columns=LABELS)
        old_count = 0

    # Fetch the last ~1000 candles from indexer
    latest = fetch_latest_candles(symbol, interval=interval, limit=1000)

    # remove last row, since it might be incomplete
    if not latest.empty:
        latest = latest.iloc[:-1]

    if latest.empty and existing.empty:
        print(f"No data for {symbol} {interval}.")
        return 0
    if latest.empty:
        # nothing new fetched, keep old file
        print(f"No new candles returned for {symbol} {interval}.")
        return 0

    # Merge + dedupe
    combined = pd.concat([existing, latest], ignore_index=True)
    combined = combined.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)

    # Optional: trim to keep file small (e.g., keep only last 2M rows). Comment out if unwanted.
    # combined = combined.iloc[-2_000_000:]

    # Your cleaning/parquet hooks
    cleaned = pp.quick_clean(combined)
    pp.write_raw_to_parquet(cleaned, f"compressed/{base}-{quote}.parquet")

    # Write CSV
    cleaned.to_csv(f"data/{base}-{quote}.csv", index=False)

    new_rows = max(0, len(cleaned.index) - old_count)
    # print(f"Wrote {new_rows} new rows for {symbol} {interval}. Total rows: {len(cleaned.index)}")
    return new_rows


def main():
    """Main loop; loop over all currency pairs that exist on the exchange. Once done upload the
    compressed (Parquet) dataset to Kaggle.
    """

    # get all pairs currently available
    filtered_pairs = get_markets()

    # make sure data folders exist
    os.makedirs('data', exist_ok=True)
    os.makedirs('compressed', exist_ok=True)

    # do a full update on all pairs
    n_count = len(filtered_pairs)
    for n, pair in enumerate(filtered_pairs, 1):
        try:
            base, quote = pair
            new_lines = upsert_last_1000_to_csv(base=base, quote=quote)
            if new_lines > 0:
                print(f'{datetime.now()} {n}/{n_count} Wrote {new_lines} new lines to file for {base}-{quote}')
            else:
                print(f'{datetime.now()} {n}/{n_count} Already up to date with {base}-{quote}')
        except Exception as e:
            print(f'Error with {pair}: {e}')
            continue


if __name__ == '__main__':
    main()
