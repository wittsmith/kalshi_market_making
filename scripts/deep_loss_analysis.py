#!/usr/bin/env python3
"""
Deep loss analysis on saved backtest outputs.

Reads a details directory (default: all_markets_details) and builds
context-rich summaries to pinpoint where PnL is lost:

- Per-market attribution with drift (size * markout_k)
- Regime attribution by momentum/arrival quantiles and band/risk flags
- Conditional summaries by hour-of-day, mid-price buckets, spread/qdist deciles
- Flag-based summaries (max-spread clamp, mid-guard, center-clamp, momentum-suppressed)

Outputs CSVs into the details directory and prints concise top offenders.

Usage:
  python scripts/deep_loss_analysis.py [details_dir]
"""

from __future__ import annotations

import sys
import os
import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype


def safe_read_csv(path: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path, low_memory=False)
    except Exception:
        return pd.read_csv(path)


def pct(s: pd.Series, q: float) -> float:
    try:
        return float(np.nanpercentile(s, q))
    except Exception:
        return float('nan')


def add_decile(series: pd.Series, name: str) -> pd.Series:
    try:
        # Use rank to handle ties; add small noise to break large ties safely
        s = series.astype(float)
        return pd.qcut(s.rank(method='first'), 10, labels=[f"{name}_d{i}" for i in range(1, 11)])
    except Exception:
        return pd.Series(index=series.index, dtype='object')


def main():
    details_dir = sys.argv[1] if len(sys.argv) > 1 else 'all_markets_details'
    t_markouts = os.path.join(details_dir, 'trades_with_markouts.csv')
    quotes_path = os.path.join(details_dir, 'quotes.csv')
    trades_path = os.path.join(details_dir, 'trades.csv')

    if not (os.path.exists(t_markouts) and os.path.exists(quotes_path)):
        print(f"Missing inputs in {details_dir}. Need trades_with_markouts.csv and quotes.csv")
        sys.exit(1)

    trades = safe_read_csv(t_markouts)
    quotes = safe_read_csv(quotes_path)
    # Optional raw trades for cross-checks
    raw_trades = safe_read_csv(trades_path) if os.path.exists(trades_path) else pd.DataFrame()

    # Parse timestamps
    for df in (trades, quotes, raw_trades):
        if 'timestamp' in df.columns:
            try:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
            except Exception:
                pass

    # Merge context from quotes at the fill timestamp
    # Deduplicate quotes to avoid exploding rows in merge
    if {'ticker','timestamp'}.issubset(quotes.columns):
        quotes = quotes.sort_values(['ticker','timestamp']).drop_duplicates(subset=['ticker','timestamp'], keep='last')
    enrich_cols = [
        'bid','ask','spread','mid','_band_active','_risk_off','momentum','momentum_multiplier',
        'diag_arrival_rate','diag_core_sigma_term','diag_half_spread_core','diag_volatility_contribution',
        'diag_max_spread_applied','diag_mid_guard_bid_applied','diag_mid_guard_ask_applied',
        'diag_center_clamp_applied','diag_center_offset','diag_bid_minus_mid','diag_ask_minus_mid',
        'diag_momentum_additive','diag_momentum_suppressed_side','diag_momentum_active','diag_momentum_activation_abs'
    ]
    qcols = ['ticker','timestamp'] + [c for c in enrich_cols if c in quotes.columns]
    tt = trades.merge(quotes[qcols], on=['ticker','timestamp'], how='left')
    # Defensive: drop accidental duplicates
    tt = tt.drop_duplicates(subset=['ticker','timestamp','side','price','size','fee']) if {'side','price','size','fee'}.issubset(tt.columns) else tt.drop_duplicates()

    # Equal-touch at fill time
    if {'price','side','bid','ask'}.issubset(tt.columns):
        eps = 1e-9
        tt['equal_touch'] = np.where(
            tt['side'].eq('sell'), np.isfinite(tt['ask']) & (np.abs(tt['price'] - tt['ask']) <= eps),
            np.isfinite(tt['bid']) & (np.abs(tt['price'] - tt['bid']) <= eps)
        )
    else:
        tt['equal_touch'] = False

    # Hour-of-day and price buckets
    if 'timestamp' in tt.columns and is_datetime64_any_dtype(tt['timestamp']):
        # hour works for tz-aware and naive datetimes
        tt['hour'] = tt['timestamp'].dt.hour
    else:
        tt['hour'] = np.nan
    mid_col = 'mid_at_fill' if 'mid_at_fill' in tt.columns else ( 'mid' if 'mid' in tt.columns else None)
    if mid_col:
        def mid_bucket(m):
            try:
                if np.isnan(m):
                    return 'unknown'
            except Exception:
                return 'unknown'
            if m < 0.25: return '<0.25'
            if m < 0.45: return '0.25–0.45'
            if m <= 0.55: return '0.45–0.55'
            if m <= 0.75: return '0.55–0.75'
            return '>0.75'
        tt['mid_bucket'] = tt[mid_col].apply(mid_bucket)
    else:
        tt['mid_bucket'] = 'unknown'

    # Deciles for spread at quote time and quote distance at fill
    if 'spread' in tt.columns:
        tt['spread_decile'] = add_decile(tt['spread'], 'spread')
    if 'quote_distance' in tt.columns:
        tt['qdist_decile'] = add_decile(tt['quote_distance'], 'qdist')

    # Momentum / arrival regimes
    tt['abs_momentum'] = tt['momentum'].abs() if 'momentum' in tt.columns else np.nan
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

    # Momentum activation flag (from diagnostics if available)
    if 'diag_momentum_active' in tt.columns:
        tt['mom_active'] = tt['diag_momentum_active'].astype(bool)
    else:
        # Fallback: infer from additive/multiplier if present
        tt['mom_active'] = ((tt.get('diag_momentum_additive', 0).fillna(0) > 0) |
                            (tt.get('momentum_multiplier', 1).fillna(1) > 1))

    # Drift attribution
    horizons = [1,5,10,30,50]
    for k in horizons:
        mk = f'markout_{k}'
        if mk in tt.columns:
            tt[f'drift_{k}'] = tt.get('size', 1).astype(float) * tt[mk].astype(float)

    # Choose a primary drift horizon for weighting loss (prefer 30 → 10 → 5 → 1)
    drift_col = None
    for h in [30, 10, 5, 1]:
        if f'drift_{h}' in tt.columns:
            drift_col = f'drift_{h}'
            break
    if drift_col is None:
        # Fallback proxy using negative spread capture
        tt['drift_proxy'] = -tt.get('spread_capture', 0).astype(float) * tt.get('size', 1).astype(float)
        drift_col = 'drift_proxy'
    # Money lost (positive) = -min(drift, 0)
    tt['loss_amount'] = (-tt[drift_col]).clip(lower=0)
    # Money made (positive) = max(drift, 0)
    tt['gain_amount'] = tt[drift_col].clip(lower=0)

    # Per-market summary
    mkt_cols = {
        'edge_value': 'sum', 'fee': 'sum', 'spread_capture': 'mean', 'quote_distance': 'mean', 'size': 'sum'
    }
    for k in horizons:
        mk = f'markout_{k}'
        dk = f'drift_{k}'
        if mk in tt.columns: mkt_cols[mk] = 'mean'
        if dk in tt.columns: mkt_cols[dk] = 'sum'
    by_market = tt.groupby('ticker').agg(mkt_cols | {'loss_amount':'sum','gain_amount':'sum'}).reset_index()
    # Loss share by market
    total_loss = float(by_market['loss_amount'].sum()) if 'loss_amount' in by_market.columns else 0.0
    total_gain = float(by_market['gain_amount'].sum()) if 'gain_amount' in by_market.columns else 0.0
    if total_loss > 0:
        by_market['loss_share'] = by_market['loss_amount'] / total_loss
    if total_gain > 0:
        by_market['gain_share'] = by_market['gain_amount'] / total_gain
    # Order by drift_30 if present else by loss_amount desc
    sort_cols = by_market.filter(like='drift_30').columns.tolist()
    if sort_cols:
        by_market = by_market.sort_values(sort_cols[0])
    elif 'loss_amount' in by_market.columns:
        by_market = by_market.sort_values('loss_amount', ascending=False)
    by_market.to_csv(os.path.join(details_dir, 'deep_loss_by_market.csv'), index=False)

    # Regime-level summary
    def agg_table(df: pd.DataFrame, name: str) -> pd.DataFrame:
        cols = {
            'spread_capture': 'mean', 'quote_distance': 'mean', 'equal_touch': 'mean'
        }
        for k in horizons:
            mk = f'markout_{k}'
            dk = f'drift_{k}'
            if mk in df.columns: cols[mk] = 'mean'
            if dk in df.columns: cols[dk] = 'sum'
        # Weighted money loss
        cols['loss_amount'] = 'sum'
        cols['gain_amount'] = 'sum'
        g = df.groupby(name).agg(cols).reset_index().rename(columns={'equal_touch':'eq_touch_ratio'})
        g.insert(1, 'fills', df.groupby(name).size().values)
        # Shares
        if 'loss_amount' in g.columns:
            tot_loss = float(g['loss_amount'].sum())
            g['loss_share'] = g['loss_amount'] / tot_loss if tot_loss > 0 else 0.0
        if 'gain_amount' in g.columns:
            tot_gain = float(g['gain_amount'].sum())
            g['gain_share'] = g['gain_amount'] / tot_gain if tot_gain > 0 else 0.0
        g['fills_share'] = g['fills'] / g['fills'].sum()
        return g

    reg_tables = {
        'by_momentum': agg_table(tt, 'mom_regime'),
        'by_arrival': agg_table(tt, 'A_regime'),
        'by_band': agg_table(tt.assign(band=lambda d: np.where(d['_band_active']==True, 'BAND_ACTIVE', 'BAND_OFF') if '_band_active' in d else 'unknown'), 'band'),
    }
    for key, df in reg_tables.items():
        df.to_csv(os.path.join(details_dir, f'deep_loss_{key}.csv'), index=False)

    # Hour-of-day, mid buckets, deciles, flags
    def save_group(df, col, fname):
        if col in df.columns:
            agg = agg_table(df, col)
            agg.to_csv(os.path.join(details_dir, fname), index=False)

    save_group(tt, 'hour', 'deep_loss_by_hour.csv')
    save_group(tt, 'mid_bucket', 'deep_loss_by_mid_bucket.csv')
    save_group(tt, 'spread_decile', 'deep_loss_by_spread_decile.csv')
    save_group(tt, 'qdist_decile', 'deep_loss_by_qdist_decile.csv')
    # Activation-based split
    save_group(tt, 'mom_active', 'deep_loss_by_mom_active.csv')

    # Flags
    flags = []
    for c in ['diag_max_spread_applied','diag_mid_guard_bid_applied','diag_mid_guard_ask_applied','diag_center_clamp_applied']:
        if c in tt.columns:
            flags.append(c)
    if 'diag_momentum_suppressed_side' in tt.columns:
        tt['momentum_suppressed'] = tt['diag_momentum_suppressed_side'].notna()
        flags.append('momentum_suppressed')
    for f in flags:
        save_group(tt, f, f'deep_loss_flag_{f}.csv')

    # Print weighted diagnostics (by dollars lost)
    try:
        bm = reg_tables['by_momentum']
        if 'loss_share' in bm.columns:
            print("\nBy momentum (loss_share desc):")
            print(bm.sort_values('loss_share', ascending=False).to_string(index=False))
        if 'gain_share' in bm.columns:
            print("\nBy momentum (gain_share desc):")
            print(bm.sort_values('gain_share', ascending=False).to_string(index=False))
    except Exception:
        pass
    try:
        ba = reg_tables['by_arrival']
        if 'loss_share' in ba.columns:
            print("\nBy arrival (loss_share desc):")
            print(ba.sort_values('loss_share', ascending=False).to_string(index=False))
        if 'gain_share' in ba.columns:
            print("\nBy arrival (gain_share desc):")
            print(ba.sort_values('gain_share', ascending=False).to_string(index=False))
    except Exception:
        pass

    # Deciles and buckets sorted by loss share
    for col, fname in [('qdist_decile','deep_loss_by_qdist_decile.csv'),
                       ('spread_decile','deep_loss_by_spread_decile.csv'),
                       ('hour','deep_loss_by_hour.csv'),
                       ('mid_bucket','deep_loss_by_mid_bucket.csv')]:
        if col in tt.columns:
            df = agg_table(tt, col)
            df.to_csv(os.path.join(details_dir, fname), index=False)
            if 'loss_share' in df.columns:
                print(f"\n{col} (loss_share desc):")
                print(df.sort_values('loss_share', ascending=False).head(10).to_string(index=False))
            if 'gain_share' in df.columns:
                print(f"\n{col} (gain_share desc):")
                print(df.sort_values('gain_share', ascending=False).head(10).to_string(index=False))

    # Print concise top offenders
    print("Top 10 markets by most negative drift_30:")
    dcol = 'drift_30'
    if dcol in by_market.columns:
        cols = ['ticker', dcol, 'loss_amount', 'loss_share', 'gain_amount', 'gain_share', 'edge_value', 'fee', 'spread_capture']
        cols = [c for c in cols if c in by_market.columns]
        print(by_market[cols].sort_values(dcol).head(10).to_string(index=False))
        if 'loss_amount' in by_market.columns:
            print("\nTop 10 markets by total loss_amount:")
            print(by_market[['ticker','loss_amount','loss_share']].sort_values('loss_amount', ascending=False).head(10).to_string(index=False))
        if 'gain_amount' in by_market.columns:
            print("\nTop 10 markets by total gain_amount:")
            print(by_market[['ticker','gain_amount','gain_share']].sort_values('gain_amount', ascending=False).head(10).to_string(index=False))
    print("\nWorst contexts (HIGH_MOM & clamp):")
    mask = (tt['mom_regime'] == 'HIGH_MOM') & (tt.get('diag_max_spread_applied', False) == True)
    if mask.any():
        sub = tt[mask]
        def summarize(df: pd.DataFrame) -> dict:
            out = {
                'fills': int(len(df)),
                'capture_mean': float(df['spread_capture'].mean()),
                'qdist_mean': float(df['quote_distance'].mean()) if 'quote_distance' in df else float('nan'),
                'loss_sum': float(df['loss_amount'].sum()) if 'loss_amount' in df else float('nan'),
            }
            for k in horizons:
                mk = f'markout_{k}'
                if mk in df.columns:
                    out[f'markout_{k}_mean'] = float(df[mk].mean())
            return out

        # Overall summary
        print(summarize(sub))

        # Split by momentum suppression if present
        if 'momentum_suppressed' in sub.columns:
            sup_true = sub[sub['momentum_suppressed'] == True]
            sup_false = sub[sub['momentum_suppressed'] == False]
            print("  ↳ Suppressed:", summarize(sup_true))
            print("  ↳ Not suppressed:", summarize(sup_false))

            # Save CSV summary
            sup_rows = []
            for name, df in [('suppressed', sup_true), ('not_suppressed', sup_false)]:
                r = summarize(df)
                r['subset'] = name
                sup_rows.append(r)
            pd.DataFrame(sup_rows).to_csv(os.path.join(details_dir, 'deep_loss_high_mom_clamp_by_suppression.csv'), index=False)
    else:
        print("No rows matched.")

    # Combined multi-factor context (fill-time) — saved for reference only
    try:
        mom = tt['mom_regime'].fillna('UNK')
        A = tt['A_regime'].fillna('UNK')
        clamp = tt.get('diag_max_spread_applied', False).fillna(False)
        supp = tt.get('momentum_suppressed', False).fillna(False)
        tt['ctx'] = mom + '|' + A + '|clamp=' + clamp.astype(str) + '|supp=' + supp.astype(str)
        grp = {'loss_amount':'sum','gain_amount':'sum'}
        if 'spread_capture' in tt.columns:
            grp['spread_capture'] = 'mean'
        if 'quote_distance' in tt.columns:
            grp['quote_distance'] = 'mean'
        ctx_agg_fill = tt.groupby('ctx').agg(grp)
        ctx_agg_fill['fills'] = tt.groupby('ctx').size()
        ctx_agg_fill = ctx_agg_fill.reset_index().rename(columns={'spread_capture':'capture_mean','quote_distance':'qdist_mean'})
        ctx_agg_fill.to_csv(os.path.join(details_dir, 'deep_loss_combined_context_fill.csv'), index=False)
    except Exception:
        pass

    # Realized PnL attribution (entry→exit matching) per ticker with FIFO lots
    try:
        # Ensure needed columns
        tt['fee'] = tt.get('fee', 0).fillna(0).astype(float)
        tt['size'] = tt.get('size', 0).fillna(0).astype(float)
        # Build context key (reuse if present)
        if 'ctx' not in tt.columns:
            mom = tt['mom_regime'].fillna('UNK')
            A = tt['A_regime'].fillna('UNK')
            clamp = tt.get('diag_max_spread_applied', False).fillna(False)
            supp = tt.get('momentum_suppressed', False).fillna(False)
            tt['ctx'] = mom + '|' + A + '|clamp=' + clamp.astype(str) + '|supp=' + supp.astype(str)

        realized_rows = []

        def process_ticker(df_t):
            df_t = df_t.sort_values('timestamp')
            long_lots = []   # list of dicts: {'qty','price','fee_per_unit'}
            short_lots = []  # for shorts
            for _, r in df_t.iterrows():
                side = str(r.get('side',''))
                price = float(r.get('price', np.nan))
                qty = float(r.get('size', 0))
                if not np.isfinite(price) or qty <= 0:
                    continue
                fee_per_unit = float(r.get('fee', 0.0)) / qty if qty > 0 else 0.0
                ctx = r.get('ctx')
                ts = r.get('timestamp')
                if side == 'buy':
                    remaining = qty
                    # close shorts first
                    while remaining > 1e-12 and short_lots:
                        lot = short_lots[0]
                        matched = min(remaining, lot['qty'])
                        pnl_gross = (lot['price'] - price) * matched
                        pnl_fee = (lot['fee_per_unit'] + fee_per_unit) * matched
                        realized_rows.append({
                            'ticker': df_t['ticker'].iloc[0],
                            'timestamp_exit': ts,
                            'exit_side': 'buy',
                            'qty': matched,
                            'pnl_gross': pnl_gross,
                            'pnl_net': pnl_gross - pnl_fee,
                            'ctx_exit': ctx,
                        })
                        lot['qty'] -= matched
                        remaining -= matched
                        if lot['qty'] <= 1e-12:
                            short_lots.pop(0)
                    if remaining > 1e-12:
                        long_lots.append({'qty': remaining, 'price': price, 'fee_per_unit': fee_per_unit})
                elif side == 'sell':
                    remaining = qty
                    while remaining > 1e-12 and long_lots:
                        lot = long_lots[0]
                        matched = min(remaining, lot['qty'])
                        pnl_gross = (price - lot['price']) * matched
                        pnl_fee = (lot['fee_per_unit'] + fee_per_unit) * matched
                        realized_rows.append({
                            'ticker': df_t['ticker'].iloc[0],
                            'timestamp_exit': ts,
                            'exit_side': 'sell',
                            'qty': matched,
                            'pnl_gross': pnl_gross,
                            'pnl_net': pnl_gross - pnl_fee,
                            'ctx_exit': ctx,
                        })
                        lot['qty'] -= matched
                        remaining -= matched
                        if lot['qty'] <= 1e-12:
                            long_lots.pop(0)
                    if remaining > 1e-12:
                        short_lots.append({'qty': remaining, 'price': price, 'fee_per_unit': fee_per_unit})

        for tkr, df_t in tt.groupby('ticker'):
            process_ticker(df_t)

        if realized_rows:
            rp = pd.DataFrame(realized_rows)
            rp.to_csv(os.path.join(details_dir, 'realized_pnl_pairs.csv'), index=False)

            by_ctx = rp.groupby('ctx_exit').agg(
                fills=('ctx_exit','size'),
                pnl_net=('pnl_net','sum'),
                pnl_gross=('pnl_gross','sum'),
                qty=('qty','sum')
            ).reset_index().sort_values('pnl_net')
            by_ctx.to_csv(os.path.join(details_dir, 'realized_pnl_by_context.csv'), index=False)

            by_mkt = rp.groupby('ticker').agg(
                fills=('ticker','size'),
                pnl_net=('pnl_net','sum'),
                pnl_gross=('pnl_gross','sum'),
                qty=('qty','sum')
            ).reset_index().sort_values('pnl_net')
            by_mkt.to_csv(os.path.join(details_dir, 'realized_pnl_by_market.csv'), index=False)

            # Totals for quick sanity vs backtest headline
            total_net = float(rp['pnl_net'].sum())
            total_gross = float(rp['pnl_gross'].sum())
            print(f"\nΣ Realized PnL — gross: {total_gross:.2f}, net (after fees): {total_net:.2f}")

            # Exit-paired combined contexts using realized PnL as loss/gain amounts
            rp2 = rp.copy()
            rp2['loss_amount'] = (-rp2['pnl_net']).clip(lower=0)
            rp2['gain_amount'] = rp2['pnl_net'].clip(lower=0)
            ctxr = rp2.groupby('ctx_exit').agg(
                fills=('ctx_exit','size'),
                qty=('qty','sum'),
                pnl_gross=('pnl_gross','sum'),
                pnl_net=('pnl_net','sum'),
                loss_amount=('loss_amount','sum'),
                gain_amount=('gain_amount','sum'),
            ).reset_index()
            ctxr.to_csv(os.path.join(details_dir, 'realized_combined_context.csv'), index=False)

            print("\nTop 15 combined contexts by realized loss_amount:")
            print(ctxr.sort_values('loss_amount', ascending=False).head(15).to_string(index=False))
            print("\nTop 15 combined contexts by realized gain_amount:")
            print(ctxr.sort_values('gain_amount', ascending=False).head(15).to_string(index=False))
        else:
            print("\nNo realized PnL pairs computed (no trades or missing columns)")
    except Exception as e:
        print(f"\nRealized PnL attribution failed: {e}")

    print(f"\nSaved deep loss CSVs to {details_dir}")


if __name__ == '__main__':
    main()
