#!/usr/bin/env python3
"""
Temporal Backtest - Market Make Across All Markets (band-aware)

Simulates a centralized market maker with shared capital across all tickers,
processing trade prints in timestamp order and quoting per-ticker via
ImprovedMarketMaker. Quotes are only active when the configured price band gate
permits (config/improved_model_config.yaml -> market_making.price_band).

Outputs summary metrics and optional CSVs.
"""

from __future__ import annotations

import os
import sys
from collections import defaultdict, deque
from dataclasses import dataclass
from time import perf_counter
from pathlib import Path
import yaml
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from mm.improved_quote import ImprovedMarketMaker
import math


@dataclass
class EngineConfig:
    initial_capital: float = 1000.0
    per_market_limit: int = 100
    transaction_cost: float = 0.0001  # additional fee factor
    tick_size: float = 0.01
    base_order_size: int = 5          # desired base order size per fill
    per_trade_cap: int = 5            # hard cap per individual fill
    risk_off_offset: float = 0.005    # 0.5¢ offset for risk-off quotes when off-band
    use_band_gate: bool = True        # defer to ImprovedMarketMaker config
    enable_profiling: bool = False    # collect timing stats
    fee_rate: float = 0.007           # trading fee rate in formula: fee = ceil(rate*n*p*(1-p)*100)/100
    # Fill modeling controls (from YAML market_making.fill_model)
    use_no_prints: bool = False       # incorporate NO prints with mapping + heuristic
    strict_cross: bool = False        # require strict crosses (no equality) for fills
    min_cross_ticks: int = 1          # min tick change in NO to infer aggressor
    # Config path for ImprovedMarketMaker
    config_path: str = 'config/improved_model_config.yaml'


class AllMarketsBacktestEngine:
    def __init__(self, cfg: Optional[EngineConfig] = None):
        self.cfg = cfg or EngineConfig()
        self.cash = self.cfg.initial_capital
        self.inventory: Dict[str, int] = defaultdict(int)
        self.mm: Dict[str, ImprovedMarketMaker] = {}
        self.price_hist: Dict[str, deque] = defaultdict(lambda: deque(maxlen=3))
        self.trade_history: List[dict] = []
        self.quote_history: List[dict] = []
        self.performance_history: List[dict] = []
        self.cutoff_hours: float = 6.0
        self.liquidation_spread: float = 0.02
        self._ticker_cutoffs: Dict[str, pd.Timestamp] = {}
        self._liquidated_once: Dict[str, bool] = defaultdict(bool)
        # Profiling
        self._timers: Dict[str, float] = defaultdict(float)
        self._counts: Dict[str, int] = defaultdict(int)
        # Arrival rate dynamics: per-ticker event timestamps within window
        self._arrival_hist: Dict[str, deque] = defaultdict(deque)
        # NO tape last price per ticker for direction inference
        self._last_no_price: Dict[str, float] = {}
        # Load fill-model flags from YAML if present
        try:
            # Load fill-model sizing and toggles from the same YAML used by makers
            cfg_path = Path(self.cfg.config_path)
            with open(cfg_path, 'r') as f:
                y = yaml.safe_load(f) or {}
            fm = (y.get('market_making') or {}).get('fill_model') or {}
            self.cfg.use_no_prints = bool(fm.get('use_no_prints', self.cfg.use_no_prints))
            self.cfg.strict_cross = bool(fm.get('strict_cross', self.cfg.strict_cross))
            self.cfg.min_cross_ticks = int(fm.get('min_cross_ticks', self.cfg.min_cross_ticks))
            # New: per-trade cap and base order size from YAML if provided
            if 'per_trade_cap' in fm:
                self.cfg.per_trade_cap = int(fm['per_trade_cap'])
            if 'base_order_size' in fm:
                self.cfg.base_order_size = int(fm['base_order_size'])
        except Exception:
            pass

    def maker(self, ticker: str) -> ImprovedMarketMaker:
        if ticker not in self.mm:
            self.mm[ticker] = ImprovedMarketMaker(config_path=self.cfg.config_path)
        return self.mm[ticker]

    def update_mid(self, ticker: str, yes_price_prob: float) -> float:
        q = self.price_hist[ticker]
        q.append(yes_price_prob)
        return float(np.mean(q)) if len(q) > 0 else yes_price_prob

    def can_trade_size(self, ticker: str, side: str, desired: int, price: float) -> int:
        # Respect per-market position limit
        inv = self.inventory[ticker]
        limit = self.cfg.per_market_limit
        if side == 'buy':
            # Do not exceed +limit
            max_add = limit - inv
        else:  # sell
            # Do not exceed -limit
            max_add = inv + limit  # how much we can decrease and remain >= -limit
        max_add = max(0, max_add)

        # Simple capital check
        if side == 'buy':
            max_by_cash = int(self.cash // max(price, 1e-6))
            return int(max(0, min(desired, self.cfg.per_trade_cap, max_add, max_by_cash)))
        else:
            return int(max(0, min(desired, self.cfg.per_trade_cap, max_add)))

    def process_fill(self, ticker: str, ts, side: str, size: int, price: float, quote_distance: float, actual_price: float, mid_at_fill: float, source: str = "tape"):
        if size <= 0:
            return
        if side == 'buy':
            self.cash -= size * price
            self.inventory[ticker] += size
        else:
            self.cash += size * price
            self.inventory[ticker] -= size
        # Transaction cost
        # Fee: ceil to nearest cent of fee_rate * size * p * (1 - p)
        fee_base = self.cfg.fee_rate * size * price * (1 - price)
        fee = math.ceil(max(0.0, fee_base) * 100.0) / 100.0
        self.cash -= fee

        maker = self.maker(ticker)
        maker.update_state(side, size, price)

        # Spread capture relative to mid at time of fill
        spread_capture = (price - mid_at_fill) if side == 'sell' else (mid_at_fill - price)
        edge_value = spread_capture * size

        self.trade_history.append({
            'timestamp': ts,
            'ticker': ticker,
            'side': side,
            'size': size,
            'price': price,
            'quote_distance': quote_distance,
            'actual_price': actual_price,
            'mid_at_fill': mid_at_fill,
            'spread_capture': spread_capture,
            'edge_value': edge_value,
            'notional': size * price,
            'fee': fee,
            'source': source,
            'inventory': self.inventory[ticker],
            'cash': self.cash,
        })

    def run(self, data: pd.DataFrame) -> dict:
        # Sort by time
        data = data.sort_values('created_time').reset_index(drop=True)
        run_start = perf_counter() if self.cfg.enable_profiling else None

        # Precompute per-ticker cutoff times (approx: 6h before last trade timestamp)
        last_ts = data.groupby('ticker')['created_time'].max()
        self._ticker_cutoffs = (last_ts - pd.Timedelta(hours=self.cutoff_hours)).to_dict()

        for idx, row in data.iterrows():
            ticker = row['ticker']
            ts = row['created_time']
            yes_p = row['yes_price'] / 100.0
            no_p = row['no_price'] / 100.0
            side = row.get('taker_side', 'yes')
            size_print = int(row.get('count', 1))

            # Compute PRE-TRADE market mid (no lookahead): use last trade (more responsive)
            t0 = perf_counter() if self.cfg.enable_profiling else None
            hist_prices = self.price_hist[ticker]
            if len(hist_prices) > 0:
                # Use last observed yes price (pre-trade) instead of smoothing
                market_mid = float(hist_prices[-1])
            else:
                market_mid = yes_p  # fallback on first observation
            if self.cfg.enable_profiling:
                self._timers['update_mid'] += perf_counter() - t0
                self._counts['iterations'] += 1

            # Update per-ticker volatility estimate from recent (pre-trade) price history
            hist = self.price_hist[ticker]
            if len(hist) > 1:
                ret = np.diff(np.log(list(hist)))
                if len(ret) > 0:
                    maker = self.maker(ticker)
                    t0 = perf_counter() if self.cfg.enable_profiling else None
                    maker.update_volatility(pd.Series(ret))
                    if self.cfg.enable_profiling:
                        self._timers['vol_update'] += perf_counter() - t0

            maker = self.maker(ticker)

            # Enforce cutoff: if at or after cutoff, liquidate once and do not trade further on this ticker
            cutoff_ts = self._ticker_cutoffs.get(ticker, None)
            if cutoff_ts is not None and ts >= cutoff_ts:
                if not self._liquidated_once[ticker] and self.inventory[ticker] != 0:
                    inv = self.inventory[ticker]
                    # Simulate liquidation cost around mid
                    if inv > 0:
                        # Sell at bid (mid - spread/2)
                        px = market_mid - self.liquidation_spread/2
                        t0 = perf_counter() if self.cfg.enable_profiling else None
                        self.process_fill(ticker, ts, 'sell', abs(inv), px, abs(px - market_mid), market_mid, market_mid, source='liquidation')
                        if self.cfg.enable_profiling:
                            self._timers['cutoff_liquidation'] += perf_counter() - t0
                    else:
                        # Buy back short at ask (mid + spread/2)
                        px = market_mid + self.liquidation_spread/2
                        t0 = perf_counter() if self.cfg.enable_profiling else None
                        self.process_fill(ticker, ts, 'buy', abs(inv), px, abs(px - market_mid), market_mid, market_mid, source='liquidation')
                        if self.cfg.enable_profiling:
                            self._timers['cutoff_liquidation'] += perf_counter() - t0
                    self._liquidated_once[ticker] = True

                # Skip quoting/trading after cutoff
                # Still record portfolio value
                total_inv_value = sum(self.inventory[t] * (self.price_hist[t][-1] if len(self.price_hist[t]) else 0.5) for t in self.inventory)
                port_val = self.cash + total_inv_value
                self.performance_history.append({
                    'timestamp': ts,
                    'cash': self.cash,
                    'portfolio_value': port_val,
                    'inventory_abs_sum': sum(abs(v) for v in self.inventory.values()),
                })
                continue

            # Band gating (optional): decide whether to quote at this step
            should_quote = True
            if self.cfg.use_band_gate and maker.band_enabled:
                # Optionally gate on reservation (compute provisional reservation price)
                provisional_reservation = None
                if maker.band_gate_on == 'reservation':
                    t0 = perf_counter() if self.cfg.enable_profiling else None
                    provisional_reservation = maker.compute_reservation_price(
                        market_mid, maker.current_volatility, 24.0, self.inventory[ticker]
                    )
                    if self.cfg.enable_profiling:
                        self._timers['compute_reservation'] += perf_counter() - t0
                t0 = perf_counter() if self.cfg.enable_profiling else None
                should_quote = maker.in_active_band(market_mid, provisional_reservation)
                if self.cfg.enable_profiling:
                    self._timers['band_gate'] += perf_counter() - t0

            # Dynamic arrival-rate update (per ticker) based on recent trade intensity
            try:
                arr_cfg = getattr(maker, 'arrival_config', {})
                dyn = arr_cfg.get('dynamic', {}) if isinstance(arr_cfg, dict) else {}
                if dyn.get('enabled', False):
                    # Window seconds
                    win_str = dyn.get('window', '5min')
                    try:
                        win_sec = int(pd.Timedelta(win_str).total_seconds())
                    except Exception:
                        win_sec = 300
                    if win_sec <= 0:
                        win_sec = 300
                    # Update deque with current timestamp
                    dq = self._arrival_hist[ticker]
                    dq.append(ts)
                    # Prune
                    cutoff_window = ts - pd.Timedelta(seconds=win_sec)
                    while dq and dq[0] < cutoff_window:
                        dq.popleft()
                    # Compute rate per minute
                    minutes = win_sec / 60.0
                    trades_per_min = (len(dq) / minutes) if minutes > 0 else 0.0
                    # Map to arrival rate A depending on mode
                    mode = str(dyn.get('mode', 'direct')).lower()  # 'direct' or 'inverse'
                    k = float(dyn.get('scale_k', 5.0))
                    A_min = float(dyn.get('A_min', 5.0))
                    A_max = float(dyn.get('A_max', 200.0))
                    base_rate = float(arr_cfg.get('base_rate', 30.0))

                    if mode == 'inverse':
                        # Inverse mapping: higher trade intensity -> LOWER A (so 1/A increases -> wider spreads)
                        # Use a smooth hyperbolic form around a base; clamp to [A_min, A_max]
                        # A_new ≈ base_rate / (1 + k * trades_per_min)
                        denom = 1.0 + max(0.0, k) * max(0.0, trades_per_min)
                        A_new = base_rate / denom if denom > 0 else base_rate
                    else:
                        # Direct mapping (legacy): higher trade intensity -> HIGHER A (so 1/A decreases -> tighter spreads)
                        A_new = k * max(0.0, trades_per_min)

                    # Clamp into configured bounds
                    A_new = max(A_min, min(A_max, A_new))

                    # Exponential smoothing toward new A
                    s = float(dyn.get('smoothing', 0.7))
                    prev = float(getattr(maker, 'current_arrival_rate', base_rate))
                    maker.current_arrival_rate = s * prev + (1.0 - s) * A_new
                    if self.cfg.enable_profiling:
                        self._timers['arrival_update'] += (0.0)  # negligible, placeholder for consistency
            except Exception:
                pass

            # Generate quote or record inactive band, with risk-off flattening when off-band
            risk_off = False
            if should_quote:
                t0 = perf_counter() if self.cfg.enable_profiling else None
                # Compute time_to_cutoff in hours for policies
                if cutoff_ts is not None:
                    ttc_hours = max(0.0, (cutoff_ts - ts).total_seconds() / 3600.0)
                else:
                    ttc_hours = 24.0
                quotes = maker.generate_quotes(
                    mid_price=market_mid,
                    volatility=maker.current_volatility,
                    time_to_cutoff=ttc_hours,
                    inventory=self.inventory[ticker],
                    venue='kalshi',
                )
                quotes['_band_active'] = True
                if self.cfg.enable_profiling:
                    self._timers['generate_quotes'] += perf_counter() - t0
                    self._counts['quotes_generated'] += 1
            else:
                # Off-band: post one-sided risk-off quote to reduce inventory
                inv = self.inventory[ticker]
                if inv > 0:
                    # Long: offer to sell slightly above mid
                    bid = np.nan
                    ask = max(market_mid + self.cfg.risk_off_offset, market_mid + self.cfg.tick_size)
                elif inv < 0:
                    # Short: bid to buy slightly below mid
                    ask = np.nan
                    bid = min(market_mid - self.cfg.risk_off_offset, market_mid - self.cfg.tick_size)
                else:
                    bid = np.nan
                    ask = np.nan
                quotes = {
                    'bid': bid,
                    'ask': ask,
                    'reservation_price': np.nan,
                    'half_spread': np.nan,
                    'spread': (ask - bid) if (np.isfinite(ask) and np.isfinite(bid)) else np.nan,
                    'mid': market_mid,
                    '_band_active': False,
                    '_risk_off': inv != 0,
                }
                risk_off = inv != 0
                if self.cfg.enable_profiling and risk_off:
                    self._counts['risk_off_quotes'] += 1

            # Record quote
            self.quote_history.append({
                'timestamp': ts,
                'ticker': ticker,
                'market_mid': market_mid,
                **quotes,
            })

            # If quote inactive, skip matching
            if not quotes.get('_band_active', True) and not risk_off:
                continue

            # Check fills based on the trade print
            if side == 'yes':
                sell_cross = yes_p > quotes['ask'] if self.cfg.strict_cross else yes_p >= quotes['ask']
                if np.isfinite(quotes['ask']) and sell_cross:
                    # YES traded at/above our ask -> we sell
                    desired = size_print  # use tape size as desired size
                    t0 = perf_counter() if self.cfg.enable_profiling else None
                    max_size = self.can_trade_size(ticker, 'sell', desired, quotes['ask'])
                    if self.cfg.enable_profiling:
                        self._timers['fill_check'] += perf_counter() - t0
                    t0 = perf_counter() if self.cfg.enable_profiling else None
                    self.process_fill(ticker, ts, 'sell', max_size, quotes['ask'], abs(quotes['ask'] - yes_p), yes_p, market_mid)
                    if self.cfg.enable_profiling:
                        self._timers['process_fill'] += perf_counter() - t0
                        self._counts['fills'] += 1
                buy_cross = yes_p < quotes['bid'] if self.cfg.strict_cross else yes_p <= quotes['bid']
                if np.isfinite(quotes['bid']) and buy_cross:
                    # YES traded at/below our bid -> we buy
                    desired = size_print
                    t0 = perf_counter() if self.cfg.enable_profiling else None
                    max_size = self.can_trade_size(ticker, 'buy', desired, quotes['bid'])
                    if self.cfg.enable_profiling:
                        self._timers['fill_check'] += perf_counter() - t0
                    t0 = perf_counter() if self.cfg.enable_profiling else None
                    self.process_fill(ticker, ts, 'buy', max_size, quotes['bid'], abs(quotes['bid'] - yes_p), yes_p, market_mid)
                    if self.cfg.enable_profiling:
                        self._timers['process_fill'] += perf_counter() - t0
                        self._counts['fills'] += 1
            else:
                # Optional NO prints with mapping and simple price-change heuristic
                if self.cfg.use_no_prints:
                    last_no = self._last_no_price.get(ticker)
                    self._last_no_price[ticker] = no_p
                    if last_no is not None:
                        delta = no_p - last_no
                        tick = self.cfg.tick_size * max(1, int(self.cfg.min_cross_ticks))
                        if delta > tick:
                            # buyer-aggressed NO -> mapped YES ask lifted at y
                            y = 1.0 - no_p
                            sell_cross_no = y > quotes['ask'] if self.cfg.strict_cross else y >= quotes['ask']
                            if np.isfinite(quotes['ask']) and sell_cross_no:
                                desired = size_print
                                t0 = perf_counter() if self.cfg.enable_profiling else None
                                max_size = self.can_trade_size(ticker, 'sell', desired, quotes['ask'])
                                if self.cfg.enable_profiling:
                                    self._timers['fill_check'] += perf_counter() - t0
                                t0 = perf_counter() if self.cfg.enable_profiling else None
                                self.process_fill(
                                    ticker, ts, 'sell', max_size, quotes['ask'], abs(quotes['ask'] - y), y, market_mid,
                                    source='tape_no')
                                if self.cfg.enable_profiling:
                                    self._timers['process_fill'] += perf_counter() - t0
                                    self._counts['fills'] += 1
                        elif delta < -tick:
                            # seller-aggressed NO -> mapped YES bid hit at y
                            y = 1.0 - no_p
                            buy_cross_no = y < quotes['bid'] if self.cfg.strict_cross else y <= quotes['bid']
                            if np.isfinite(quotes['bid']) and buy_cross_no:
                                desired = size_print
                                t0 = perf_counter() if self.cfg.enable_profiling else None
                                max_size = self.can_trade_size(ticker, 'buy', desired, quotes['bid'])
                                if self.cfg.enable_profiling:
                                    self._timers['fill_check'] += perf_counter() - t0
                                t0 = perf_counter() if self.cfg.enable_profiling else None
                                self.process_fill(
                                    ticker, ts, 'buy', max_size, quotes['bid'], abs(quotes['bid'] - y), y, market_mid,
                                    source='tape_no')
                                if self.cfg.enable_profiling:
                                    self._timers['process_fill'] += perf_counter() - t0
                                    self._counts['fills'] += 1

            # Portfolio value snapshot (mark-to-market by current yes price)
            total_inv_value = 0.0
            # Approximate using this ticker's current price for its inventory value
            t0 = perf_counter() if self.cfg.enable_profiling else None
            total_inv_value = sum(self.inventory[t] * (self.price_hist[t][-1] if len(self.price_hist[t]) else 0.5) for t in self.inventory)
            port_val = self.cash + total_inv_value
            self.performance_history.append({
                'timestamp': ts,
                'cash': self.cash,
                'portfolio_value': port_val,
                'inventory_value': total_inv_value,
                'inventory_abs_sum': sum(abs(v) for v in self.inventory.values()),
            })
            if self.cfg.enable_profiling:
                self._timers['perf_record'] += perf_counter() - t0

            # Append current trade price to history AFTER processing (no lookahead for quoting)
            self.price_hist[ticker].append(yes_p)

        # Final metrics
        if self.performance_history:
            final_value = self.performance_history[-1]['portfolio_value']
            total_return = (final_value - self.cfg.initial_capital) / self.cfg.initial_capital
            # Sharpe on pnl diffs (simple proxy)
            pnl_series = pd.Series([p['portfolio_value'] for p in self.performance_history]).diff().dropna()
            sharpe = (pnl_series.mean() / pnl_series.std() * np.sqrt(252)) if (len(pnl_series) > 1 and pnl_series.std() > 0) else 0.0
        else:
            final_value = self.cfg.initial_capital
            total_return = 0.0
            sharpe = 0.0

        quotes_df = pd.DataFrame(self.quote_history) if self.quote_history else pd.DataFrame()
        band_active_ratio = quotes_df['_band_active'].mean() if ('_band_active' in quotes_df.columns and len(quotes_df) > 0) else None

        # Profiling output
        profile = None
        if self.cfg.enable_profiling:
            total_time = perf_counter() - run_start if run_start is not None else None
            # Percentages relative to total_time
            prof_rows = []
            for k, v in sorted(self._timers.items(), key=lambda kv: kv[1], reverse=True):
                pct = (v / total_time * 100.0) if (total_time and total_time > 0) else None
                prof_rows.append({'section': k, 'seconds': v, 'percent': pct, 'count': self._counts.get(k, 0)})
            profile = {
                'total_time': total_time,
                'timers': prof_rows,
                'counts': dict(self._counts),
            }

        return {
            'total_return': total_return,
            'sharpe_ratio': sharpe,
            'final_value': final_value,
            'final_cash': self.cash,
            'final_inventory_abs': int(sum(abs(v) for v in self.inventory.values())),
            'final_inventory_net': int(sum(self.inventory.values())),
            'total_trades': len(self.trade_history),
            'trade_history': pd.DataFrame(self.trade_history) if self.trade_history else pd.DataFrame(),
            'quote_history': quotes_df,
            'performance_history': pd.DataFrame(self.performance_history) if self.performance_history else pd.DataFrame(),
            'band_active_ratio': band_active_ratio,
            'markets_traded': len([t for t in self.inventory if self.inventory[t] != 0]),
            'profile': profile,
        }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/raw/kalshi_trades_real.parquet')
    ap.add_argument('--output', default='centralized_all_markets_results.csv')
    ap.add_argument('--min-trades', type=int, default=50, help='Skip markets with fewer trades')
    ap.add_argument('--band-only', action='store_true', help='Honor price band gating (default on via config)')
    args = ap.parse_args()

    df = pd.read_parquet(args.data)
    df['created_time'] = pd.to_datetime(df['created_time'], errors='coerce')
    # Basic cleaning
    df = df.dropna(subset=['created_time', 'ticker', 'yes_price', 'no_price'])

    # Optionally filter out markets with very few prints
    counts = df.groupby('ticker').size()
    valid = counts[counts >= args.min_trades].index
    df = df[df['ticker'].isin(valid)].copy()

    engine = AllMarketsBacktestEngine()
    results = engine.run(df)

    # Save headline results
    pd.DataFrame([results]).to_csv(args.output, index=False)
    print(f"✅ Saved results to {args.output}")
    print(f"Return: {results['total_return']:.2%}, Sharpe: {results['sharpe_ratio']:.2f}, Trades: {results['total_trades']}")
    if results.get('band_active_ratio') is not None:
        print(f"Band Active Ratio: {results['band_active_ratio']:.2%}")

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
