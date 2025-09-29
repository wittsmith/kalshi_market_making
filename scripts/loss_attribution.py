#!/usr/bin/env python3
"""
Loss attribution on saved backtest outputs.

Reads a details directory (default: all_markets_details) and produces:
- loss_attribution_by_market.csv: per-ticker edge, fees, drift (markout) attribution
- loss_attribution_by_regime.csv: grouped by momentum/arrival quantiles and equality-touch
- Prints a concise summary to stdout

Usage:
  python scripts/loss_attribution.py [details_dir]
"""

import sys
import os
import numpy as np
import pandas as pd


def pct(series, q):
    try:
        return float(np.nanpercentile(series, q))
    except Exception:
        return float('nan')


def main():
    details_dir = sys.argv[1] if len(sys.argv) > 1 else 'all_markets_details'
    tpath = os.path.join(details_dir, 'trades_with_markouts.csv')
    qpath = os.path.join(details_dir, 'quotes.csv')

    if not os.path.exists(tpath) or not os.path.exists(qpath):
        print(f"Missing required files in {details_dir}: trades_with_markouts.csv and quotes.csv")
        sys.exit(1)

    trades = pd.read_csv(tpath)
    quotes = pd.read_csv(qpath)

    # Ensure types
    for df in (trades, quotes):
        if 'timestamp' in df.columns:
            try:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
            except Exception:
                pass

    # Per-market loss attribution
    ks = [1, 5, 10, 30, 50]
    cols = {
        'edge_value': 'sum',
        'fee': 'sum',
        'spread_capture': 'mean',
        'quote_distance': 'mean',
        'size': 'sum',
    }
    for k in ks:
        col = f'markout_{k}'
        if col in trades.columns:
            cols[col] = 'mean'
            trades[f'drift_{k}'] = trades['size'].astype(float) * trades[col].astype(float)
            cols[f'drift_{k}'] = 'sum'

    by_mkt = trades.groupby('ticker').agg(cols).reset_index()
    by_mkt = by_mkt.sort_values('edge_value', ascending=True)
    out1 = os.path.join(details_dir, 'loss_attribution_by_market.csv')
    by_mkt.to_csv(out1, index=False)

    print("Top 10 markets by negative drift_30 (approx adverse selection cost):")
    drift_col = 'drift_30' if 'drift_30' in by_mkt.columns else ('drift_5' if 'drift_5' in by_mkt.columns else None)
    if drift_col:
        print(by_mkt[['ticker', drift_col, 'edge_value', 'fee', 'spread_capture']].sort_values(drift_col).head(10).to_string(index=False))

    # Regime-based attribution
    # Join quotes at fill time for momentum/arrival diagnostics
    enrich_cols = ['ticker','timestamp','momentum','diag_momentum_multiplier','diag_arrival_rate','_band_active','diag_bid_minus_mid','diag_ask_minus_mid']
    qsub = quotes[[c for c in enrich_cols if c in quotes.columns]].copy()
    tt = trades.merge(qsub, on=['ticker','timestamp'], how='left')

    # Define regimes
    tt['abs_momentum'] = tt['momentum'].abs() if 'momentum' in tt.columns else np.nan
    # Quantiles for momentum and arrival
    if tt['abs_momentum'].notna().any():
        m_q25, m_q75 = tt['abs_momentum'].quantile([0.25, 0.75])
        tt['mom_regime'] = np.where(tt['abs_momentum'] >= m_q75, 'HIGH_MOM', np.where(tt['abs_momentum'] <= m_q25, 'LOW_MOM', 'MID_MOM'))
    else:
        tt['mom_regime'] = 'UNKNOWN'
    if 'diag_arrival_rate' in tt.columns and tt['diag_arrival_rate'].notna().any():
        a_q25, a_q75 = tt['diag_arrival_rate'].quantile([0.25, 0.75])
        tt['A_regime'] = np.where(tt['diag_arrival_rate'] >= a_q75, 'HIGH_A', np.where(tt['diag_arrival_rate'] <= a_q25, 'LOW_A', 'MID_A'))
    else:
        tt['A_regime'] = 'UNKNOWN'
    tt['equal_touch'] = tt['equal_touch'].astype(bool) if 'equal_touch' in tt.columns else False

    reg_rows = []
    def add_group(name, mask):
        g = tt[mask].copy()
        if g.empty:
            reg_rows.append({'regime': name, 'fills': 0})
            return
        row = {
            'regime': name,
            'fills': int(len(g)),
            'capture_mean': float(g['spread_capture'].mean()),
            'qdist_mean': float(g['quote_distance'].mean()) if 'quote_distance' in g else float('nan'),
            'eq_touch_ratio': float(g['equal_touch'].mean()),
        }
        for k in ks:
            col = f'markout_{k}'
            if col in g:
                row[f'markout_{k}_mean'] = float(g[col].mean())
        if drift_col and drift_col in g:
            row['drift_sum'] = float(g[drift_col].sum())
        reg_rows.append(row)

    add_group('ALL', np.ones(len(tt), dtype=bool))
    for r in ['HIGH_MOM','MID_MOM','LOW_MOM']:
        add_group(r, tt['mom_regime'] == r)
    for r in ['HIGH_A','MID_A','LOW_A']:
        add_group(r, tt['A_regime'] == r)
    add_group('EQUAL_TOUCH', tt['equal_touch'] == True)
    add_group('STRICT_ONLY', tt['equal_touch'] == False)
    add_group('BAND_ACTIVE', tt['_band_active'] == True if '_band_active' in tt else np.zeros(len(tt), dtype=bool))
    add_group('BAND_OFF', tt['_band_active'] == False if '_band_active' in tt else np.zeros(len(tt), dtype=bool))

    reg = pd.DataFrame(reg_rows)
    out2 = os.path.join(details_dir, 'loss_attribution_by_regime.csv')
    reg.to_csv(out2, index=False)
    print("\nRegime attribution (capture, markouts, drift):")
    print(reg.to_string(index=False))


if __name__ == '__main__':
    main()

