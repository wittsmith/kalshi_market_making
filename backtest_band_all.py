#!/usr/bin/env python3
"""
Backtest All Markets In 45–55¢ Band

Runs ImprovedBacktestEngine on every ticker whose trading concentrates in a
target price band (default 0.45–0.55). Uses actual trade prints and band-gated
quoting behavior (set in config/improved_model_config.yaml).

Outputs a CSV with per-ticker results and saves optional trade/quote histories.

Usage:
  python backtest_band_all.py \
    --data data/raw/kalshi_trades_real.parquet \
    --lower 0.45 --upper 0.55 --min-trades 100 --min-band-pct 0.5 \
    --output backtest_45_55_results.csv
"""

from __future__ import annotations

import argparse
import os
import sys
import pandas as pd
import numpy as np
from datetime import timedelta

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from improved_backtest import ImprovedBacktestEngine


def select_band_markets(df: pd.DataFrame, lower: float, upper: float, min_trades: int, min_band_pct: float) -> pd.DataFrame:
    df = df.copy()
    df['p_yes'] = df['yes_price'] / 100.0
    grp = df.groupby('ticker')
    rows = []
    for ticker, g in grp:
        n = len(g)
        if n < min_trades:
            continue
        in_band = (g['p_yes'].between(lower, upper)).mean()
        if in_band < min_band_pct:
            continue
        rows.append({
            'ticker': ticker,
            'total_trades': n,
            'percent_in_band': in_band,
            'avg_price': g['p_yes'].mean(),
            'trades_first': g['created_time'].min(),
            'trades_last': g['created_time'].max(),
        })
    return pd.DataFrame(rows).sort_values(['percent_in_band', 'total_trades'], ascending=[False, False]).reset_index(drop=True)


def prep_engine_input(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values('created_time').copy()
    g['mid'] = g['yes_price'] / 100.0
    last_ts = g['created_time'].max()
    # Approximate time to cutoff as time to last print (hours)
    g['time_to_cutoff'] = (last_ts - g['created_time']).dt.total_seconds() / 3600.0
    # Shape for engine
    backtest_cols = ['created_time', 'mid', 'time_to_cutoff', 'ticker', 'count', 'taker_side', 'yes_price', 'no_price']
    out = g[backtest_cols].copy()
    out.columns = ['ts', 'mid', 'time_to_cutoff', 'ticker', 'size', 'side', 'yes_price', 'no_price']
    return out


def run_backtests(df: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    results = []
    engine = ImprovedBacktestEngine()
    for i, ticker in enumerate(tickers, 1):
        g = df[df['ticker'] == ticker].copy()
        if len(g) == 0:
            continue
        data = prep_engine_input(g)
        res = engine.run_backtest(data)
        res_row = {
            'ticker': ticker,
            'total_return': res['total_return'],
            'sharpe_ratio': res['sharpe_ratio'],
            'max_drawdown': res['max_drawdown'],
            'total_trades': res['total_trades'],
            'total_fees': res['total_fees'],
            'final_value': res['final_value'],
            'final_cash': res['final_cash'],
            'final_inventory': res['final_inventory'],
            'band_active_ratio': res.get('band_active_ratio'),
        }
        results.append(res_row)
    return pd.DataFrame(results)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/raw/kalshi_trades_real.parquet')
    ap.add_argument('--lower', type=float, default=0.45)
    ap.add_argument('--upper', type=float, default=0.55)
    ap.add_argument('--min-trades', type=int, default=100)
    ap.add_argument('--min-band-pct', type=float, default=0.5, help='Min fraction of trades in band to include')
    ap.add_argument('--limit', type=int, default=100, help='Max markets to run')
    ap.add_argument('--output', default='backtest_45_55_results.csv')
    args = ap.parse_args()

    # Load data
    df = pd.read_parquet(args.data)
    df['created_time'] = pd.to_datetime(df['created_time'], errors='coerce')

    # Select markets in band
    selected = select_band_markets(df, args.lower, args.upper, args.min_trades, args.min_band_pct)
    if selected.empty:
        print('❌ No markets match the band criteria')
        return 1
    print(f"Found {len(selected)} eligible markets; running up to {args.limit}")

    tickers = selected['ticker'].head(args.limit).tolist()

    # Run backtests
    results_df = run_backtests(df, tickers)
    results_df = results_df.merge(selected[['ticker', 'percent_in_band', 'avg_price', 'total_trades']], on='ticker', how='left')
    results_df = results_df.sort_values('total_return', ascending=False)
    results_df.to_csv(args.output, index=False)
    print(f"✅ Saved results to {args.output} (rows: {len(results_df)})")
    print(results_df.head(10).to_string(index=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

