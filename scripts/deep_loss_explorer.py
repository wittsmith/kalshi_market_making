#!/usr/bin/env python3
"""
Deep Loss Explorer

Analyze the losing side (adverse markouts) from an all-markets run with --details.

Inputs (details_dir):
- trades_with_markouts.csv (preferred) OR trades.csv + quotes.csv to reconstruct

Outputs:
- Prints worst markets and trades by markout and by net edge
- Saves CSVs with a chosen prefix inside details_dir

Usage:
  python scripts/deep_loss_explorer.py \
    --details-dir all_markets_details \
    --horizon 5 --quantile 0.10 --top 25

Optional:
  --ticker KXNFLSPREAD-...     # restrict analysis to a single market
  --output-prefix custom_name   # default: deep_loss_h{H}_q{QQ}
"""

from __future__ import annotations

import argparse
import os
import sys
import numpy as np
import pandas as pd


def load_trades_with_markouts(details_dir: str) -> pd.DataFrame:
    tmk = os.path.join(details_dir, 'trades_with_markouts.csv')
    if os.path.exists(tmk):
        t = pd.read_csv(tmk)
        # Coerce timestamp
        if 'timestamp' in t.columns:
            t['timestamp'] = pd.to_datetime(t['timestamp'], errors='coerce')
        return t

    # Reconstruct from trades + quotes
    trades_path = os.path.join(details_dir, 'trades.csv')
    quotes_path = os.path.join(details_dir, 'quotes.csv')
    if not (os.path.exists(trades_path) and os.path.exists(quotes_path)):
        raise FileNotFoundError('trades_with_markouts.csv not found and cannot reconstruct (missing trades.csv/quotes.csv).')

    trades = pd.read_csv(trades_path)
    quotes = pd.read_csv(quotes_path)
    for df in (trades, quotes):
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')

    quotes = quotes.sort_values(['ticker','timestamp']).drop_duplicates(subset=['ticker','timestamp'], keep='last').copy()
    mid_col = 'market_mid' if 'market_mid' in quotes.columns else 'mid'
    for k in [1,5,10,30,50]:
        quotes[f'mid_lead_{k}'] = quotes.groupby('ticker')[mid_col].shift(-k)

    enrich_cols = ['ticker','timestamp','bid','ask','_band_active','_risk_off','momentum',
                   'diag_arrival_rate','diag_volatility_contribution','diag_min_ticks_applied_bid','diag_min_ticks_applied_ask',
                   'diag_center_offset','diag_bid_minus_mid','diag_ask_minus_mid']
    enrich_cols += [c for c in quotes.columns if c.startswith('mid_lead_')]
    q = quotes[[c for c in enrich_cols if c in quotes.columns]].copy()
    t = trades.merge(q, on=['ticker','timestamp'], how='left')
    return t


def ensure_markout(t: pd.DataFrame, horizon: int) -> pd.DataFrame:
    col = f'markout_{horizon}'
    if col in t.columns:
        return t
    need = f'mid_lead_{horizon}'
    if need not in t.columns:
        raise ValueError(f'{col} not present and {need} not available to compute markout.')
    t = t.copy()
    t['side_sign'] = t['side'].map({'buy': 1, 'sell': -1}).astype(float)
    t[col] = t['side_sign'] * (t[need] - t['mid_at_fill'])
    return t


def enrich_flags(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    # Equal-touch
    if {'bid','ask','side','price'}.issubset(t.columns):
        eps = 1e-8
        t['equal_touch'] = np.where(
            t['side'].eq('sell'), np.isfinite(t['ask']) & ((np.abs(t['price'] - t['ask']) <= eps)),
            np.isfinite(t['bid']) & ((np.abs(t['price'] - t['bid']) <= eps))
        )
    # Min-ticks bound flag on filled side
    if 'diag_min_ticks_applied_bid' in t.columns or 'diag_min_ticks_applied_ask' in t.columns:
        bind_side = np.where(t['side'].eq('sell'), t.get('diag_min_ticks_applied_ask'), t.get('diag_min_ticks_applied_bid'))
        t['min_ticks_bound_on_fill'] = bind_side
    # Net edge
    if 'edge_value' in t.columns and 'fee' in t.columns:
        t['net_edge'] = t['edge_value'] - t['fee']
    return t


def analyze_deep_losses(t: pd.DataFrame, horizon: int, quantile: float, top: int, out_dir: str, prefix: str):
    mk_col = f'markout_{horizon}'
    mk = pd.to_numeric(t[mk_col], errors='coerce')
    cutoff = mk.quantile(quantile) if np.isfinite(mk).any() else np.nan
    deep = t[mk <= cutoff].copy()

    # Worst markets by deep-loss exposure
    worst_mkt = deep.groupby('ticker').agg(
        deep_trades=('ticker','count'),
        deep_mean_markout=(mk_col,'mean'),
        deep_total_net_edge=('net_edge','sum') if 'net_edge' in deep.columns else ('ticker','count'),
        deep_mean_capture=('spread_capture','mean') if 'spread_capture' in deep.columns else (mk_col,'mean'),
        deep_mean_qdist=('quote_distance','mean') if 'quote_distance' in deep.columns else (mk_col,'mean'),
    ).sort_values(['deep_total_net_edge','deep_mean_markout'], ascending=[True, True]).head(top)

    # Worst trades
    worst_trades_by_mk = deep.sort_values(mk_col).head(top)
    worst_trades_by_ne = t.sort_values('net_edge').head(top) if 'net_edge' in t.columns else pd.DataFrame()

    # Side breakdown (buy vs sell)
    side_brk = deep.groupby('side').agg(
        fills=('side','count'),
        mean_markout=(mk_col,'mean'),
        mean_capture=('spread_capture','mean') if 'spread_capture' in deep.columns else (mk_col,'mean'),
        mean_qdist=('quote_distance','mean') if 'quote_distance' in deep.columns else (mk_col,'mean'),
        equal_touch_ratio=('equal_touch','mean') if 'equal_touch' in deep.columns else ('side','count'),
        min_ticks_bound_ratio=('min_ticks_bound_on_fill','mean') if 'min_ticks_bound_on_fill' in deep.columns else ('side','count'),
    ) if 'side' in deep.columns else pd.DataFrame()

    # Save
    worst_mkt.to_csv(os.path.join(out_dir, f'{prefix}_worst_markets.csv'))
    worst_trades_by_mk.to_csv(os.path.join(out_dir, f'{prefix}_worst_trades_by_markout.csv'), index=False)
    if not worst_trades_by_ne.empty:
        worst_trades_by_ne.to_csv(os.path.join(out_dir, f'{prefix}_worst_trades_by_net_edge.csv'), index=False)
    if not side_brk.empty:
        side_brk.to_csv(os.path.join(out_dir, f'{prefix}_side_breakdown.csv'))

    # Print summaries
    print(f"🔎 Deep-loss cutoff (q={quantile:.2f}) at {cutoff:.4f} for {mk_col}; tail rows: {len(deep)}/{len(t)}")
    print("\n🧨 Worst markets (by deep loss exposure):")
    print(worst_mkt.to_string())
    print("\nWorst trades by markout:")
    cols = ['timestamp','ticker','side','price',mk_col,'spread_capture','quote_distance','_band_active','_risk_off']
    cols = [c for c in cols if c in worst_trades_by_mk.columns]
    print(worst_trades_by_mk[cols].to_string(index=False))
    if not worst_trades_by_ne.empty:
        print("\nWorst trades by net edge:")
        cols2 = ['timestamp','ticker','side','price','net_edge','spread_capture','quote_distance']
        cols2 = [c for c in cols2 if c in worst_trades_by_ne.columns]
        print(worst_trades_by_ne[cols2].to_string(index=False))
    if not side_brk.empty:
        print("\nSide breakdown (deep tail):")
        print(side_brk.to_string())
    print(f"\n💾 Saved CSVs with prefix '{prefix}_*' in {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--details-dir', default='all_markets_details', help='Directory with all-markets --details outputs')
    ap.add_argument('--horizon', type=int, default=5, help='Markout horizon (1,5,10,30,50)')
    ap.add_argument('--quantile', type=float, default=0.10, help='Tail quantile for deep-loss cutoff')
    ap.add_argument('--top', type=int, default=25, help='Top-N to display/save')
    ap.add_argument('--ticker', default=None, help='Optional ticker filter')
    ap.add_argument('--output-prefix', default=None, help='Custom output prefix for saved CSVs')
    args = ap.parse_args()

    t = load_trades_with_markouts(args.details_dir)
    t = ensure_markout(t, args.horizon)
    t = enrich_flags(t)
    if args.ticker:
        t = t[t['ticker'] == args.ticker].copy()
        if t.empty:
            print(f"❌ No rows for ticker {args.ticker} in {args.details_dir}")
            sys.exit(1)
    prefix = args.output_prefix or f'deep_loss_h{args.horizon}_q{int(args.quantile*100)}'
    analyze_deep_losses(t, args.horizon, args.quantile, args.top, args.details_dir, prefix)


if __name__ == '__main__':
    main()
