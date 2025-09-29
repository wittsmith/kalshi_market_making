#!/usr/bin/env python3
"""
Parameter tuner (multi‑market) with Bayesian sampler.

Goals:
- Broadened search space: momentum, spreads, risk/time policy, volatility, tick rounding,
  fill-model, and dynamic arrival mapping — patched directly into YAML.
- Support scalar objective (current default) or multi‑objective Pareto optimization to
  simultaneously minimize mean quote distance and maximize average capture.

Scalar objective (lower is better):
    J = p90_qdist + 1.5*mean_qdist − 2.0*avg_capture + 0.1*clamp_ratio [+ penalty]

Multi‑objective (Pareto):
    minimize: mean_qdist [+ small penalties]
    maximize: avg_capture

Usage examples:
  python scripts/tune_qdist.py \
    --data data/raw/kalshi_trades_real.parquet \
    --trials 30 --k-markets 12 --min-trades 200 \
    --band-lower 0.45 --band-upper 0.55 \
    --exclude-prefix kxhigh --seed 42 --sampler bayes --objective scalar

  python scripts/tune_qdist.py \
    --data data/raw/kalshi_trades_real.parquet \
    --trials 40 --k-markets 12 --min-trades 200 \
    --exclude-prefix kxhigh --seed 42 --sampler bayes --objective pareto
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import random
import json

import numpy as np
import pandas as pd
import yaml


def load_markets(data_path: str, min_trades: int, lower: float|None, upper: float|None, exclude_prefix: list[str]|None, k_markets: int, seed: int) -> list[str]:
    df = pd.read_parquet(data_path)
    df['created_time'] = pd.to_datetime(df['created_time'], errors='coerce')
    df = df.dropna(subset=['created_time','ticker','yes_price','no_price'])
    if exclude_prefix:
        tl = df['ticker'].astype(str).str.lower()
        mask = pd.Series(False, index=df.index)
        for pref in exclude_prefix:
            p = str(pref).lower()
            mask = mask | tl.str.startswith(p)
        df = df[~mask].copy()
    # Liquidity
    g = df.groupby('ticker').agg(total_trades=('yes_price','count'))
    g = g[g['total_trades'] >= min_trades]
    df = df[df['ticker'].isin(g.index)].copy()
    if lower is not None and upper is not None:
        df['yes_prob'] = df['yes_price']/100.0
        df['_in_band'] = (df['yes_prob'] >= lower) & (df['yes_prob'] <= upper)
        band = df.groupby('ticker')['_in_band'].mean().rename('inband_frac')
        g = g.join(band, how='left').fillna(0.0)
        # Rank by in-band then trades
        g = g.sort_values(['inband_frac','total_trades'], ascending=[False, False])
    else:
        g = g.sort_values('total_trades', ascending=False)
    rng = random.Random(seed)
    # Take top pool then sample
    pool = g.index.tolist()[:max(k_markets*4, k_markets)]
    if len(pool) <= k_markets:
        return pool
    return rng.sample(pool, k_markets)


def sample_params(rng: random.Random) -> dict:
    """Sample a broad param dict within sane ranges (random fallback)."""
    # Momentum
    mom_calc = rng.choice(['ticks', 'percent'])
    momentum = {
        'enabled': True,
        'calc': mom_calc,
        'lookback_window': rng.randint(2, 5),
        'activation_abs': rng.uniform(0.25, 1.0),
        'additive_factor': rng.uniform(0.003, 0.012),
        'directional_factor': rng.uniform(0.003, 0.012),
        'center_shift_kappa': rng.uniform(0.003, 0.012),
        'suppress_opposite': rng.choice([True, False]),
        'suppress_threshold': rng.uniform(0.6, 1.5),
        'multiplier_factor': rng.uniform(0.5, 2.5),
        'min_multiplier': 1.0,
        'max_multiplier': rng.uniform(1.5, 3.0),
    }

    # Arrival inverse mapping
    arrival = {
        'base_rate': rng.uniform(120, 190),
        'decay_rate': rng.uniform(0.05, 0.2),
        'dynamic': {
            'enabled': True,
            'mode': 'inverse',
            'scale_k': rng.uniform(0.3, 1.5),
            'A_min': rng.uniform(40, 100),
            'A_max': rng.uniform(120, 220),
            'window': rng.choice(['1min','2min','3min','4min','5min']),
            'smoothing': rng.uniform(0.75, 0.95),
        }
    }

    # Spread clamps
    spreads = {
        'min_spread': rng.uniform(0.0005, 0.005),
        'max_spread': rng.uniform(0.3, 0.8),
        'min_ticks_from_mid': rng.randint(0, 2),
    }

    # Risk management and core risk aversion
    risk = {
        'risk_aversion': rng.uniform(0.05, 0.2),
        'risk_management': {
            'enable_center_clamp': rng.choice([True, False]),
            'max_center_offset_ticks': rng.randint(1, 3),
            'inventory_skew_factor': rng.uniform(0.3, 0.8),
            'adverse_selection_threshold': rng.uniform(0.01, 0.03),
        }
    }

    # Time policies
    time_policy = {
        'exit_start_hours': rng.uniform(4.0, 12.0),
        'exit_pull': rng.uniform(0.4, 0.9),
        'exit_push': rng.uniform(0.3, 0.8),
        'suppress_opposite_side': rng.choice([True, False]),
        'suppress_threshold': rng.uniform(0.7, 1.0),
        'flat_spread': {
            'start_hours': rng.uniform(4.0, 12.0),
            'max_multiplier': rng.uniform(1.1, 2.0),
        }
    }

    # Volatility and enhancement
    volatility = {
        'ewma_alpha': rng.uniform(0.02, 0.1),
        'lookback_window': rng.randint(30, 80),
        'core_mode': rng.choice(['widen', 'tighten']),
    }
    vol_enh = {
        'enabled': rng.choice([True, False]),
        'mode': rng.choice(['widen', 'tighten']),
        'volatility_multiplier': rng.uniform(0.1, 0.3),
        'max_volatility_contribution': rng.uniform(0.02, 0.08),
    }

    # Tick rounding and price band (optionally tune band width slightly)
    tick_rounding = {'mode': rng.choice(['outside', 'nearest'])}
    price_band = {
        'lower': rng.uniform(0.44, 0.47),
        'upper': rng.uniform(0.53, 0.56),
        'gate_on': rng.choice(['mid', 'reservation'])
    }

    # Fill model flags (affect fill realism)
    fill_model = {
        'use_no_prints': rng.choice([True, False]),
        'strict_cross': rng.choice([True, False]),
        'min_cross_ticks': rng.randint(0, 2),
        'base_order_size': rng.randint(1, 10),
        'per_trade_cap': rng.randint(1, 10),
    }

    return {
        'momentum': momentum,
        'arrival': arrival,
        'spreads': spreads,
        'risk': risk,
        'time_policy': time_policy,
        'volatility': volatility,
        'volatility_enhancement': vol_enh,
        'tick_rounding': tick_rounding,
        'price_band': price_band,
        'fill_model': fill_model,
    }


def suggest_params_optuna(trial) -> dict:
    """Suggest parameters from Optuna trial; expanded search space."""
    # Momentum
    momentum = {
        'enabled': trial.suggest_categorical('m_enabled', [True, False]),
        'calc': trial.suggest_categorical('m_calc', ['ticks', 'percent']),
        'lookback_window': trial.suggest_int('m_lookback_window', 2, 5),
        'activation_abs': trial.suggest_float('m_activation_abs', 0.25, 1.0),
        'additive_factor': trial.suggest_float('m_additive_factor', 0.003, 0.012),
        'directional_factor': trial.suggest_float('m_directional_factor', 0.003, 0.012),
        'center_shift_kappa': trial.suggest_float('m_center_shift_kappa', 0.003, 0.012),
        'suppress_opposite': trial.suggest_categorical('m_suppress_opposite', [True, False]),
        'suppress_threshold': trial.suggest_float('m_suppress_threshold', 0.6, 1.5),
        'multiplier_factor': trial.suggest_float('m_multiplier_factor', 0.5, 2.5),
        'min_multiplier': 1.0,
        'max_multiplier': trial.suggest_float('m_max_multiplier', 1.5, 3.0),
    }

    # Arrival (including dynamic inverse mapping)
    arrival = {
        'base_rate': trial.suggest_float('a_base_rate', 120, 190),
        'decay_rate': trial.suggest_float('a_decay_rate', 0.05, 0.2),
        'dynamic': {
            'enabled': trial.suggest_categorical('a_dyn_enabled', [True, False]),
            'mode': 'inverse',
            'scale_k': trial.suggest_float('a_scale_k', 0.3, 1.5),
            'A_min': trial.suggest_float('a_A_min', 40, 100),
            'A_max': trial.suggest_float('a_A_max', 120, 220),
            'window': trial.suggest_categorical('a_window', ['1min','2min','3min','4min','5min']),
            'smoothing': trial.suggest_float('a_smoothing', 0.75, 0.95),
        }
    }

    # Spreads
    spreads = {
        'min_spread': trial.suggest_float('s_min_spread', 0.0005, 0.005),
        'max_spread': trial.suggest_float('s_max_spread', 0.3, 0.8),
        'min_ticks_from_mid': trial.suggest_int('s_min_ticks_from_mid', 0, 2),
    }

    # Risk and risk management
    risk = {
        'risk_aversion': trial.suggest_float('r_risk_aversion', 0.05, 0.2),
        'risk_management': {
            'enable_center_clamp': trial.suggest_categorical('r_center_clamp', [True, False]),
            'max_center_offset_ticks': trial.suggest_int('r_max_center_offset_ticks', 1, 3),
            'inventory_skew_factor': trial.suggest_float('r_inventory_skew_factor', 0.3, 0.8),
            'adverse_selection_threshold': trial.suggest_float('r_adverse_threshold', 0.01, 0.03),
        }
    }

    # Time policy
    time_policy = {
        'exit_start_hours': trial.suggest_float('t_exit_start_hours', 4.0, 12.0),
        'exit_pull': trial.suggest_float('t_exit_pull', 0.4, 0.9),
        'exit_push': trial.suggest_float('t_exit_push', 0.3, 0.8),
        'suppress_opposite_side': trial.suggest_categorical('t_suppress_opposite_side', [True, False]),
        'suppress_threshold': trial.suggest_float('t_suppress_threshold', 0.7, 1.0),
        'flat_spread': {
            'start_hours': trial.suggest_float('t_flat_start_hours', 4.0, 12.0),
            'max_multiplier': trial.suggest_float('t_flat_max_multiplier', 1.1, 2.0),
        }
    }

    # Volatility and enhancement
    volatility = {
        'ewma_alpha': trial.suggest_float('v_ewma_alpha', 0.02, 0.1),
        'lookback_window': trial.suggest_int('v_lookback_window', 30, 80),
        'core_mode': trial.suggest_categorical('v_core_mode', ['widen', 'tighten']),
    }
    vol_enh = {
        'enabled': trial.suggest_categorical('ve_enabled', [True, False]),
        'mode': trial.suggest_categorical('ve_mode', ['widen', 'tighten']),
        'volatility_multiplier': trial.suggest_float('ve_mult', 0.1, 0.3),
        'max_volatility_contribution': trial.suggest_float('ve_cap', 0.02, 0.08),
    }

    # Tick rounding, price band, and fill model
    tick_rounding = {'mode': trial.suggest_categorical('tr_mode', ['outside', 'nearest'])}
    price_band = {
        'lower': trial.suggest_float('pb_lower', 0.44, 0.47),
        'upper': trial.suggest_float('pb_upper', 0.53, 0.56),
        'gate_on': trial.suggest_categorical('pb_gate_on', ['mid', 'reservation'])
    }
    fill_model = {
        'use_no_prints': trial.suggest_categorical('fm_use_no_prints', [True, False]),
        'strict_cross': trial.suggest_categorical('fm_strict_cross', [True, False]),
        'min_cross_ticks': trial.suggest_int('fm_min_cross_ticks', 0, 2),
        'base_order_size': trial.suggest_int('fm_base_order_size', 1, 10),
        'per_trade_cap': trial.suggest_int('fm_per_trade_cap', 1, 10),
    }

    return {
        'momentum': momentum,
        'arrival': arrival,
        'spreads': spreads,
        'risk': risk,
        'time_policy': time_policy,
        'volatility': volatility,
        'volatility_enhancement': vol_enh,
        'tick_rounding': tick_rounding,
        'price_band': price_band,
        'fill_model': fill_model,
    }


def patch_config(base_cfg: dict, params: dict) -> dict:
    """Patch a copy of base_cfg with nested params into expected YAML structure."""
    cfg = yaml.safe_load(yaml.safe_dump(base_cfg))  # deep copy
    mm = cfg.setdefault('market_making', {})

    # Momentum
    if 'momentum' in params:
        mom = mm.setdefault('momentum', {})
        for k, v in params['momentum'].items():
            mom[k] = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v

    # Arrival and dynamic mapping
    if 'arrival' in params:
        ar = mm.setdefault('arrival_rate', {})
        if 'base_rate' in params['arrival']:
            ar['base_rate'] = float(params['arrival']['base_rate'])
        if 'decay_rate' in params['arrival']:
            ar['decay_rate'] = float(params['arrival']['decay_rate'])
        if 'dynamic' in params['arrival']:
            dyn = ar.setdefault('dynamic', {})
            for k, v in params['arrival']['dynamic'].items():
                dyn[k] = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v

    # Spread clamps
    if 'spreads' in params:
        for k in ['min_spread', 'max_spread', 'min_ticks_from_mid']:
            if k in params['spreads']:
                mm[k] = float(params['spreads'][k]) if k != 'min_ticks_from_mid' else int(params['spreads'][k])

    # Risk aversion and risk management
    if 'risk' in params:
        if 'risk_aversion' in params['risk']:
            mm['risk_aversion'] = float(params['risk']['risk_aversion'])
        if 'risk_management' in params['risk']:
            rm = mm.setdefault('risk_management', {})
            for k, v in params['risk']['risk_management'].items():
                rm[k] = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v

    # Time policy
    if 'time_policy' in params:
        tp = mm.setdefault('time_policy', {})
        for k, v in params['time_policy'].items():
            if k == 'flat_spread' and isinstance(v, dict):
                fs = tp.setdefault('flat_spread', {})
                for fk, fv in v.items():
                    fs[fk] = float(fv) if isinstance(fv, (int, float)) and not isinstance(fv, bool) else fv
            else:
                tp[k] = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v

    # Volatility core and enhancement
    if 'volatility' in params:
        vol = mm.setdefault('volatility', {})
        for k, v in params['volatility'].items():
            vol[k] = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v
    if 'volatility_enhancement' in params:
        ve = mm.setdefault('volatility_enhancement', {})
        for k, v in params['volatility_enhancement'].items():
            ve[k] = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v

    # Tick rounding
    if 'tick_rounding' in params:
        tr = mm.setdefault('tick_rounding', {})
        for k, v in params['tick_rounding'].items():
            tr[k] = v

    # Price band gate
    if 'price_band' in params:
        pb = mm.setdefault('price_band', {})
        for k, v in params['price_band'].items():
            pb[k] = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v

    # Fill model toggles
    if 'fill_model' in params:
        fm = mm.setdefault('fill_model', {})
        for k, v in params['fill_model'].items():
            if k in ('min_cross_ticks', 'base_order_size', 'per_trade_cap'):
                try:
                    fm[k] = int(v)
                except Exception:
                    fm[k] = v
            else:
                fm[k] = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v

    return cfg


def run_one_market(ticker: str, details_dir: Path) -> dict:
    """Run CLI one-market for ticker, return metrics from quotes/trades."""
    details_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, 'cli.py', 'one-market', '--ticker', ticker, '--details', '--details-dir', str(details_dir)]
    _ = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    # Read outputs
    quotes_fp = details_dir / 'quotes.csv'
    trades_fp = details_dir / 'trades.csv'
    if not quotes_fp.exists() or not trades_fp.exists():
        return {}
    q = pd.read_csv(quotes_fp)
    t = pd.read_csv(trades_fp)
    # Metrics
    out = {}
    # Return raw vectors so we can aggregate across markets
    if 'quote_distance' in t.columns and len(t):
        qd = t['quote_distance'].astype(float).dropna()
        if len(qd):
            out['qdist_values'] = qd.values.tolist()
    if 'spread_capture' in t.columns and len(t):
        cap = t['spread_capture'].astype(float).dropna()
        if len(cap):
            out['capture_values'] = cap.values.tolist()
    if 'diag_max_spread_applied' in q.columns and len(q):
        clamp = q['diag_max_spread_applied'].astype(bool)
        out['clamp_count'] = int(clamp.sum())
        out['quotes_count'] = int(len(clamp))
    out['fills'] = int(len(t))
    return out


def objective(agg: list[dict]) -> tuple[float, dict]:
    """Compute scalar objective J across all markets (aggregates over fills/quotes)."""
    agg = [a for a in agg if a]
    if not agg:
        return (float('inf'), {})
    # Aggregate vectors
    all_qd = []
    all_cap = []
    clamp_count = 0
    quotes_count = 0
    fills = 0
    for a in agg:
        fills += int(a.get('fills', 0))
        if 'qdist_values' in a:
            all_qd.extend(a['qdist_values'])
        if 'capture_values' in a:
            all_cap.extend(a['capture_values'])
        clamp_count += int(a.get('clamp_count', 0) or 0)
        quotes_count += int(a.get('quotes_count', 0) or 0)
    if not all_qd:
        return (float('inf'), {})
    qd_arr = np.array(all_qd, dtype=float)
    mean_qdist = float(np.nanmean(qd_arr))
    p90_qdist = float(np.nanpercentile(qd_arr, 90))
    avg_capture = float(np.nanmean(np.array(all_cap, dtype=float))) if all_cap else 0.0
    clamp_ratio = (clamp_count/quotes_count) if quotes_count > 0 else 0.0
    # Objective across all markets
    J = p90_qdist + 1.5*mean_qdist - 2.0*avg_capture + 0.1*clamp_ratio
    if fills < 300:
        J += 1.0
    return J, {
        'fills': int(fills),
        'mean_qdist': mean_qdist,
        'p90_qdist': p90_qdist,
        'avg_capture': avg_capture,
        'clamp_ratio': float(clamp_ratio)
    }


def objective_components(agg: list[dict]) -> tuple[dict, dict]:
    """Return raw objective components and a copy for logging.

    Returns:
        comps: dict with mean_qdist, p90_qdist, avg_capture, clamp_ratio, fills
        summary: same as comps (for uniformity with scalar path)
    """
    agg = [a for a in agg if a]
    all_qd, all_cap = [], []
    clamp_count = quotes_count = fills = 0
    for a in agg:
        fills += int(a.get('fills', 0))
        if 'qdist_values' in a:
            all_qd.extend(a['qdist_values'])
        if 'capture_values' in a:
            all_cap.extend(a['capture_values'])
        clamp_count += int(a.get('clamp_count', 0) or 0)
        quotes_count += int(a.get('quotes_count', 0) or 0)
    if not all_qd:
        return ({'mean_qdist': float('inf'), 'p90_qdist': float('inf'), 'avg_capture': 0.0, 'clamp_ratio': 1.0, 'fills': 0}, {})
    qd_arr = np.array(all_qd, dtype=float)
    comps = {
        'fills': int(fills),
        'mean_qdist': float(np.nanmean(qd_arr)),
        'p90_qdist': float(np.nanpercentile(qd_arr, 90)),
        'avg_capture': float(np.nanmean(np.array(all_cap, dtype=float))) if all_cap else 0.0,
        'clamp_ratio': (clamp_count/quotes_count) if quotes_count > 0 else 0.0,
    }
    return comps, dict(comps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/raw/kalshi_trades_real.parquet')
    ap.add_argument('--trials', type=int, default=10)
    ap.add_argument('--k-markets', type=int, default=10)
    ap.add_argument('--min-trades', type=int, default=200)
    ap.add_argument('--band-lower', type=float, default=0.45)
    ap.add_argument('--band-upper', type=float, default=0.55)
    ap.add_argument('--exclude-prefix', action='append', default=[])
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--details-root', default='tune_runs')
    ap.add_argument('--sampler', choices=['bayes','random'], default='bayes', help='Optimization strategy')
    ap.add_argument('--objective', choices=['scalar','pareto'], default='scalar', help='Scalar J or Pareto (min mean_qdist, max avg_capture)')
    args = ap.parse_args()

    rng = random.Random(args.seed)

    # Load base config
    cfg_path = Path('config/improved_model_config.yaml')
    base_cfg = yaml.safe_load(cfg_path.read_text())
    backup_path = cfg_path.with_suffix('.yaml.bak')
    shutil.copy2(cfg_path, backup_path)

    try:
        tickers = load_markets(args.data, args.min_trades, args.band_lower, args.band_upper, args.exclude_prefix, args.k_markets, args.seed)
        if not tickers:
            print('No candidate tickers found for tuning.')
            return 1
        print(f"Sampling {len(tickers)} tickers: {', '.join(tickers[:10])}{' ...' if len(tickers)>10 else ''}")

        best = {'J': float('inf'), 'params': None, 'summary': None}
        details_root = Path(args.details_root)
        details_root.mkdir(exist_ok=True, parents=True)

        if args.sampler == 'bayes':
            try:
                import optuna
            except Exception as e:
                print(f"Optuna not available ({e}); falling back to random search.")
                args.sampler = 'random'

        if args.sampler == 'bayes':
            import optuna  # type: ignore

            if args.objective == 'pareto':
                def optuna_objective(trial):
                    params = suggest_params_optuna(trial)
                    trial_cfg = patch_config(base_cfg, params)
                    cfg_path.write_text(yaml.safe_dump(trial_cfg, sort_keys=False))
                    trial_id = f"trial_{trial.number:03d}"
                    trial_dir = details_root / trial_id
                    trial_dir.mkdir(parents=True, exist_ok=True)
                    metrics = []
                    for tkr in tickers:
                        mdir = trial_dir / tkr
                        out = run_one_market(tkr, mdir)
                        if out:
                            metrics.append(out)
                    comps, summary = objective_components(metrics)
                    # Penalize mean_qdist a bit for clamps + insufficient fills
                    mean_q = comps['mean_qdist']
                    if comps['fills'] < 300:
                        mean_q += 0.5
                    mean_q += 0.05 * comps['clamp_ratio']
                    trial.set_user_attr('summary', summary)
                    trial.set_user_attr('params_nested', params)
                    print(f"Trial {trial.number:03d}: objs=(mean_qdist={mean_q:.4f}, avg_capture={comps['avg_capture']:.4f}) comps={summary}")
                    return mean_q, comps['avg_capture']

                study = optuna.create_study(directions=['minimize', 'maximize'])
                study.optimize(optuna_objective, n_trials=args.trials)

                # Save Pareto set configs and a compact summary
                pareto_dir = details_root / 'pareto'
                pareto_dir.mkdir(parents=True, exist_ok=True)
                rows = []
                for tr in study.best_trials:
                    params = tr.user_attrs.get('params_nested', {})
                    trial_cfg = patch_config(base_cfg, params)
                    yaml_path = pareto_dir / f'trial_{tr.number:03d}_config.yaml'
                    yaml_path.write_text(yaml.safe_dump(trial_cfg, sort_keys=False))
                    summ = tr.user_attrs.get('summary', {})
                    rows.append({
                        'trial': tr.number,
                        'mean_qdist': summ.get('mean_qdist', None),
                        'avg_capture': summ.get('avg_capture', None),
                        'p90_qdist': summ.get('p90_qdist', None),
                        'clamp_ratio': summ.get('clamp_ratio', None),
                        'fills': summ.get('fills', None),
                        'config_yaml': str(yaml_path),
                    })
                pd.DataFrame(rows).sort_values(['mean_qdist','avg_capture'], ascending=[True, False]).to_csv(pareto_dir / 'pareto_summary.csv', index=False)
                print(f"\nSaved Pareto front ({len(rows)} configs) to {pareto_dir}")
                print("Tip: inspect pareto_summary.csv and pick a tradeoff, or scalarize ex-post.")

                # Do not auto-overwrite main config in Pareto mode
                return 0

            # Scalar objective (minimize J)
            def optuna_objective(trial):
                params = suggest_params_optuna(trial)
                trial_cfg = patch_config(base_cfg, params)
                cfg_path.write_text(yaml.safe_dump(trial_cfg, sort_keys=False))
                trial_id = f"trial_{trial.number:03d}"
                trial_dir = details_root / trial_id
                trial_dir.mkdir(parents=True, exist_ok=True)
                metrics = []
                for tkr in tickers:
                    mdir = trial_dir / tkr
                    out = run_one_market(tkr, mdir)
                    if out:
                        metrics.append(out)
                J, summary = objective(metrics)
                trial.set_user_attr('summary', summary)
                trial.set_user_attr('params_nested', params)
                nonlocal best
                if J < best['J']:
                    best = {'J': J, 'params': params, 'summary': summary}
                    (details_root / 'best_config.yaml').write_text(yaml.safe_dump(trial_cfg, sort_keys=False))
                    (details_root / 'best_params.json').write_text(json.dumps(params, indent=2))
                print(f"Trial {trial.number:03d}: J={J:.4f} summary={summary}")
                return J

            study = optuna.create_study(direction='minimize')
            study.optimize(optuna_objective, n_trials=args.trials)

            print("\nBest result (Optuna, scalar):")
            print(f"J={best['J']:.4f}  summary={best['summary']}")
            if (details_root / 'best_config.yaml').exists():
                shutil.copy2(details_root / 'best_config.yaml', cfg_path)
                print(f"Updated {cfg_path} with best_config.yaml. Backup at {backup_path}.")
            else:
                shutil.copy2(backup_path, cfg_path)
                print("Restored original config (no best_config saved).")
        else:
            for trial in range(1, args.trials+1):
                params = sample_params(rng)
                trial_cfg = patch_config(base_cfg, params)
                cfg_path.write_text(yaml.safe_dump(trial_cfg, sort_keys=False))
                trial_dir = details_root / f'trial_{trial:03d}'
                trial_dir.mkdir(parents=True, exist_ok=True)
                metrics = []
                for tkr in tickers:
                    mdir = trial_dir / tkr
                    out = run_one_market(tkr, mdir)
                    if out:
                        metrics.append(out)
                J, summary = objective(metrics)
                print(f"Trial {trial:03d}: J={J:.4f}  summary={summary}")
                if J < best['J']:
                    best = {'J': J, 'params': params, 'summary': summary}
                    (details_root / 'best_config.yaml').write_text(yaml.safe_dump(trial_cfg, sort_keys=False))
                    (details_root / 'best_params.json').write_text(json.dumps(params, indent=2))

            print("\nBest result (random):")
            print(f"J={best['J']:.4f}  summary={best['summary']}")
            if (details_root / 'best_config.yaml').exists():
                shutil.copy2(details_root / 'best_config.yaml', cfg_path)
                print(f"Updated {cfg_path} with best_config.yaml. Backup at {backup_path}.")
            else:
                shutil.copy2(backup_path, cfg_path)
                print("Restored original config (no best_config saved).")
        return 0
    finally:
        # Keep backup; do not delete
        pass


if __name__ == '__main__':
    sys.exit(main())
