#!/usr/bin/env python3
"""
Quick check of mid invariants on backtest outputs.

Reads quotes.csv and trades.csv from a results directory and computes:
- Fraction of sells with ask below market mid at fill time
- Fraction of buys with bid above market mid at fill time

Usage:
  python scripts/check_mid_invariants.py [details_dir]

Defaults to 'all_markets_details' if no directory is provided.
"""

import sys
import os
import pandas as pd


def main():
    details_dir = sys.argv[1] if len(sys.argv) > 1 else 'all_markets_details'
    qpath = os.path.join(details_dir, 'quotes.csv')
    tpath = os.path.join(details_dir, 'trades.csv')

    if not os.path.exists(qpath) or not os.path.exists(tpath):
        print(f"Missing quotes.csv or trades.csv in {details_dir}")
        sys.exit(1)

    quotes = pd.read_csv(qpath)
    trades = pd.read_csv(tpath)

    # Parse timestamps if present
    for df in (quotes, trades):
        if 'timestamp' in df.columns:
            try:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
            except Exception:
                pass

    # Minimal columns
    need_q = {'ticker','timestamp','diag_bid_minus_mid','diag_ask_minus_mid'}
    need_t = {'ticker','timestamp','side'}
    if not need_q.issubset(quotes.columns):
        print("quotes.csv missing required diag columns (diag_bid_minus_mid, diag_ask_minus_mid)")
        sys.exit(1)
    if not need_t.issubset(trades.columns):
        print("trades.csv missing required columns (side)")
        sys.exit(1)

    merged = trades[['ticker','timestamp','side']].merge(
        quotes[['ticker','timestamp','diag_bid_minus_mid','diag_ask_minus_mid']],
        on=['ticker','timestamp'], how='inner'
    )

    sells = merged[merged['side'] == 'sell']
    buys = merged[merged['side'] == 'buy']

    def frac(condition_series):
        s = condition_series.dropna()
        return float((s.astype(bool)).mean()) if len(s) else float('nan')

    sell_bad = frac(sells['diag_ask_minus_mid'] < 0) if not sells.empty else float('nan')
    buy_bad = frac(buys['diag_bid_minus_mid'] > 0) if not buys.empty else float('nan')

    print(f"Details dir: {details_dir}")
    print(f"Sells: n={len(sells):d}, fraction ask<mid = {sell_bad:.3%}")
    print(f"Buys:  n={len(buys):d}, fraction bid>mid = {buy_bad:.3%}")


if __name__ == '__main__':
    main()

