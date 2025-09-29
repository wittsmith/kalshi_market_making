#!/usr/bin/env python3
"""
Market Screening for 45–55¢ Band

Scans historical trade data to find liquid markets whose trading activity
clusters around the 0.45–0.55 price band (most liquid zone for binary markets).

Outputs a CSV ranked by:
- percent_of_trades_in_band
- total_trades
- avg_price_distance_to_0p5

Usage:
  python market_screening.py --lower 0.45 --upper 0.55 --output screen_45_55_markets.csv
"""

import argparse
import pandas as pd
import numpy as np


def screen_markets(path: str, lower: float, upper: float) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df['created_time'] = pd.to_datetime(df['created_time'], errors='coerce')

    # Work in probability space 0–1
    df['p_yes'] = df['yes_price'] / 100.0

    # Group by ticker and compute band metrics
    grouped = df.groupby('ticker')
    results = []

    for ticker, g in grouped:
        if len(g) < 50:
            continue
        p = g['p_yes']
        in_band = (p.between(lower, upper)).mean()
        avg_price = p.mean()
        vol = p.std()
        total_trades = len(g)
        total_volume = g['count'].sum() if 'count' in g.columns else np.nan
        first_ts = g['created_time'].min()
        last_ts = g['created_time'].max()
        duration_hours = (last_ts - first_ts).total_seconds() / 3600 if pd.notna(first_ts) and pd.notna(last_ts) else np.nan
        trades_per_hour = total_trades / duration_hours if duration_hours and duration_hours > 0 else np.nan

        results.append({
            'ticker': ticker,
            'percent_of_trades_in_band': in_band,
            'avg_price': avg_price,
            'avg_price_distance_to_0p5': abs(avg_price - 0.5),
            'price_std': vol,
            'total_trades': total_trades,
            'total_volume': total_volume,
            'trades_per_hour': trades_per_hour,
            'first_trade': first_ts,
            'last_trade': last_ts,
        })

    res = pd.DataFrame(results)
    if res.empty:
        return res

    # Rank by liquidity and band concentration
    res = res.sort_values(
        by=['percent_of_trades_in_band', 'total_trades', 'trades_per_hour'],
        ascending=[False, False, False]
    ).reset_index(drop=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/raw/kalshi_trades_real.parquet', help='Path to Parquet trades')
    ap.add_argument('--lower', type=float, default=0.45, help='Lower bound of price band')
    ap.add_argument('--upper', type=float, default=0.55, help='Upper bound of price band')
    ap.add_argument('--output', default='screen_45_55_markets.csv', help='Output CSV')
    args = ap.parse_args()

    df = screen_markets(args.data, args.lower, args.upper)
    if df.empty:
        print('❌ No markets met criteria')
        return 1
    df.to_csv(args.output, index=False)
    print(f'✅ Saved screening results to {args.output} (rows: {len(df)})')
    print('Top 10:')
    print(df.head(10)[['ticker','percent_of_trades_in_band','total_trades','trades_per_hour','avg_price']])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

