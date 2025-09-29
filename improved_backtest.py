#!/usr/bin/env python3
"""
Improved Backtest - Mathematical Enhancements

This script runs a backtest using the improved market making algorithm with:
1. Wider spreads with volatility enhancement
2. Faster market mid calculation (3-trade average)
3. Momentum-based spread adjustment
4. Enhanced adverse selection protection
"""

import sys
import os
import math
import pandas as pd
import numpy as np
from datetime import datetime
import logging
from collections import deque

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from mm.improved_quote import ImprovedMarketMaker

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ImprovedBacktestEngine:
    """Enhanced backtest engine with mathematical improvements."""
    
    def __init__(self, initial_capital: float = 1000.0, transaction_cost: float = 0.0001,
                 use_no_prints: bool = False, strict_cross: bool = False, equal_touch_prob: float = 0.5):
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.market_maker = ImprovedMarketMaker()
        self.use_no_prints = use_no_prints
        self.strict_cross = strict_cross
        # try to load equal_touch_prob from YAML via market_maker
        try:
            fm = (self.market_maker.config.get('market_making') or {}).get('fill_model') or {}
            self.equal_touch_prob = float(fm.get('equal_touch_prob', equal_touch_prob))
        except Exception:
            self.equal_touch_prob = equal_touch_prob
        
        # IMPROVED: Faster market state tracking
        self.current_market_mid = None
        self.price_history = deque(maxlen=3)  # IMPROVED: 3-trade average instead of 10
        self.last_no_price = None
        
    def update_market_mid(self, trade_data: pd.Series):
        """Update market mid using faster 3-trade average."""
        # Convert trade prices to probability space
        yes_price = trade_data['yes_price'] / 100.0
        no_price = trade_data['no_price'] / 100.0
        
        # Use YES price as our market mid
        trade_mid = yes_price
        
        # Add to price history (automatically maintains maxlen=3)
        self.price_history.append(trade_mid)
        
        # IMPROVED: Use 3-trade average for faster response
        if len(self.price_history) > 0:
            self.current_market_mid = np.mean(list(self.price_history))
        else:
            self.current_market_mid = trade_mid
    
    def run_backtest(self, data: pd.DataFrame) -> dict:
        """
        Run improved backtest with mathematical enhancements.
        
        Args:
            data: Historical market data with actual trades
            
        Returns:
            Backtest results
        """
        logger.info("Starting improved backtest simulation...")
        
        # Sort by timestamp
        data = data.sort_values('ts').reset_index(drop=True)
        
        # Initialize state
        self.market_maker.reset_state()
        self.performance_history = []
        self.trade_history = []
        self.quote_history = []
        
        # Track performance metrics
        cash = self.initial_capital
        inventory = 0
        total_pnl = 0
        total_fees = 0
        
        # Fee rate for fills
        try:
            # Try to read a fee rate from the quoter config if provided
            fee_rate = float(self.market_maker.fees.get('kalshi', {}).get('trade_fee_rate', 0.007))
        except Exception:
            fee_rate = 0.007

        # Process each trade
        cutoff_hours = 6.0
        liquidated = False
        for idx, row in data.iterrows():
            if idx % 1000 == 0:
                logger.info(f"Processing step {idx}/{len(data)}")
            
            # Skip rows with NaN values
            if pd.isna(row['mid']) or pd.isna(row.get('time_to_cutoff', 24.0)):
                continue
            
            # Update volatility estimate using recent price history (pre-trade mid history)
            if len(self.price_history) > 1:
                returns = np.diff(np.log(list(self.price_history)))
                if len(returns) > 0:
                    # Convert to pandas Series for the update_volatility method
                    returns_series = pd.Series(returns)
                    self.market_maker.update_volatility(returns_series)
            
            # Generate quotes based on IMPROVED market information
            time_to_cutoff = row.get('time_to_cutoff', 24.0)
            if pd.isna(time_to_cutoff):
                time_to_cutoff = 24.0

            # Use the improved market mid from previous trades
            market_mid_for_quotes = self.current_market_mid
            
            # Guard: if market_mid_for_quotes is None (very first step), use row mid
            if market_mid_for_quotes is None or pd.isna(market_mid_for_quotes):
                market_mid_for_quotes = row['mid']

            # Enforce 6-hour cutoff: liquidate once when entering <=6h window; no more trading after
            if time_to_cutoff <= cutoff_hours:
                if not liquidated and inventory != 0:
                    liquidation_spread = 0.02
                    if inventory > 0:
                        px = market_mid_for_quotes - liquidation_spread/2
                        cash += inventory * px
                    else:
                        px = market_mid_for_quotes + liquidation_spread/2
                        cash -= abs(inventory) * px
                    # Apply new fee schedule on liquidation trades
                    fee_base = fee_rate * abs(inventory) * px * (1 - px)
                    total_fees += math.ceil(max(0.0, fee_base) * 100.0) / 100.0
                    inventory = 0
                    liquidated = True

                # Record performance and skip trading in cutoff window
                portfolio_value = cash + inventory * (row['yes_price'] / 100.0)
                total_pnl = portfolio_value - self.initial_capital
                performance_record = {
                    'timestamp': row['ts'],
                    'cash': cash,
                    'inventory': inventory,
                    'portfolio_value': portfolio_value,
                    'total_pnl': total_pnl,
                    'total_fees': total_fees
                }
                self.performance_history.append(performance_record)
                continue

            # Price band gating: only quote when mid (or reservation) is in [lower, upper]
            # Evaluate reservation price lazily only if needed for gating-on-reservation.
            should_quote = True
            if self.market_maker.band_enabled:
                # If gating on reservation, compute a temporary reservation price to check
                provisional_reservation = None
                if self.market_maker.band_gate_on == 'reservation':
                    provisional_reservation = self.market_maker.compute_reservation_price(
                        market_mid_for_quotes,
                        self.market_maker.current_volatility,
                        time_to_cutoff,
                        inventory,
                    )
                should_quote = self.market_maker.in_active_band(
                    market_mid_for_quotes, reservation_price=provisional_reservation
                )

            if should_quote:
                # IMPROVED: Generate quotes with mathematical enhancements
                quotes = self.market_maker.generate_quotes(
                    mid_price=market_mid_for_quotes,
                    volatility=self.market_maker.current_volatility,
                    time_to_cutoff=time_to_cutoff,
                    inventory=inventory,
                    venue='kalshi'
                )
                quotes['_band_active'] = True
            else:
                # No quoting outside of band; record a placeholder quote state for transparency
                quotes = {
                    'bid': np.nan,
                    'ask': np.nan,
                    'reservation_price': np.nan,
                    'half_spread': np.nan,
                    'spread': np.nan,
                    'mid': market_mid_for_quotes,
                    'inventory': inventory,
                    'volatility': self.market_maker.current_volatility,
                    'time_to_cutoff': time_to_cutoff,
                    'at_position_limit': False,
                    'limit_type': None,
                    '_band_active': False,
                }
            
            # Store quote history with enhanced information
            quote_record = quotes.copy()
            quote_record['timestamp'] = row['ts']
            quote_record['market_mid'] = market_mid_for_quotes
            quote_record['actual_trade_price'] = row['yes_price'] / 100.0
            quote_record['inventory'] = inventory
            
            # Log position limit warnings
            if quotes.get('at_position_limit', False):
                logger.warning(f"Position limit reached: {quotes.get('limit_type', 'unknown')} at inventory {inventory}")
            
            self.quote_history.append(quote_record)
            
            # Check if we get filled on this actual trade
            fills = self.check_actual_fills(quotes, row, inventory) if quotes.get('_band_active', True) else []
            
            # Process fills
            for fill in fills:
                # Update state
                self.market_maker.update_state(fill['side'], fill['size'], fill['price'])
                
                # Calculate P&L
                if fill['side'] == 'buy':
                    # We bought at our bid
                    cash -= fill['size'] * fill['price']
                    inventory += fill['size']
                else:
                    # We sold at our ask
                    cash += fill['size'] * fill['price']
                    inventory -= fill['size']
                
                # Calculate fees
                # Fee: ceil to nearest cent of fee_rate * size * p * (1 - p)
                px = fill['price']
                fee_base = fee_rate * fill['size'] * px * (1 - px)
                total_fees += math.ceil(max(0.0, fee_base) * 100.0) / 100.0
                
                # Record trade
                trade_record = {
                    'timestamp': fill['timestamp'],
                    'side': fill['side'],
                    'size': fill['size'],
                    'price': fill['price'],
                    'quote_distance': fill['quote_distance'],
                    'actual_price': fill['actual_price'],
                    'inventory': inventory,
                    'cash': cash
                }
                self.trade_history.append(trade_record)
            
            # Record performance
            portfolio_value = cash + inventory * (row['yes_price'] / 100.0)
            total_pnl = portfolio_value - self.initial_capital
            
            performance_record = {
                'timestamp': row['ts'],
                'cash': cash,
                'inventory': inventory,
                'portfolio_value': portfolio_value,
                'total_pnl': total_pnl,
                'total_fees': total_fees
            }
            self.performance_history.append(performance_record)
            
            # Update market mid AFTER processing this trade (no lookahead for quoting)
            self.update_market_mid(row)
        
        # Calculate final metrics
        if len(self.performance_history) > 0:
            final_value = self.performance_history[-1]['portfolio_value']
            total_return = (final_value - self.initial_capital) / self.initial_capital
            
            # Calculate Sharpe ratio
            if len(self.performance_history) > 1:
                returns = [p['total_pnl'] for p in self.performance_history]
                daily_returns = np.diff(returns)
                if len(daily_returns) > 0 and np.std(daily_returns) > 0:
                    sharpe_ratio = np.mean(daily_returns) / np.std(daily_returns) * np.sqrt(252)
                else:
                    sharpe_ratio = 0
            else:
                sharpe_ratio = 0
            
            # Calculate max drawdown
            peak = self.initial_capital
            max_drawdown = 0
            for p in self.performance_history:
                if p['portfolio_value'] > peak:
                    peak = p['portfolio_value']
                drawdown = (peak - p['portfolio_value']) / peak
                if drawdown > max_drawdown:
                    max_drawdown = drawdown
            
            # Calculate inventory statistics
            inventories = [p['inventory'] for p in self.performance_history]
            inventory_volatility = np.std(inventories) if len(inventories) > 1 else 0
            max_inventory = max(inventories) if inventories else 0
            min_inventory = min(inventories) if inventories else 0
        else:
            final_value = self.initial_capital
            total_return = 0
            sharpe_ratio = 0
            max_drawdown = 0
            inventory_volatility = 0
            max_inventory = 0
            min_inventory = 0
        
        # Calculate position limit statistics
        position_limit_hits = 0
        trade_size_limits = 0
        band_active_ratio = None
        if self.quote_history:
            quotes_df = pd.DataFrame(self.quote_history)
            position_limit_hits = quotes_df['at_position_limit'].sum() if 'at_position_limit' in quotes_df.columns else 0
            if '_band_active' in quotes_df.columns:
                band_active_ratio = quotes_df['_band_active'].mean()
        
        if self.trade_history:
            trades_df = pd.DataFrame(self.trade_history)
            trade_size_limits = trades_df['size_limited'].sum() if 'size_limited' in trades_df.columns else 0
        
        return {
            'total_return': total_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'total_trades': len(self.trade_history),
            'total_fees': total_fees,
            'final_value': final_value,
            'final_cash': cash,
            'final_inventory': inventory,
            'inventory_volatility': inventory_volatility,
            'max_inventory': max_inventory,
            'min_inventory': min_inventory,
            'position_limit_hits': position_limit_hits,
            'trade_size_limits': trade_size_limits,
            'band_active_ratio': band_active_ratio,
            'trade_history': pd.DataFrame(self.trade_history) if self.trade_history else pd.DataFrame(),
            'quote_history': pd.DataFrame(self.quote_history) if self.quote_history else pd.DataFrame(),
            'performance_history': pd.DataFrame(self.performance_history) if self.performance_history else pd.DataFrame()
        }
    
    def check_actual_fills(self, quotes: dict, trade_row: pd.Series, current_inventory: int = 0) -> list:
        """
        Check if we get filled on this actual historical trade.
        
        Args:
            quotes: Our quoted prices (in probability space 0-1)
            trade_row: The actual historical trade
            current_inventory: Current inventory position
            
        Returns:
            List of fills (empty if no fill)
        """
        fills = []
        
        # Get the actual trade details
        actual_yes_price = trade_row['yes_price'] / 100.0  # Convert to 0-1
        actual_no_price = trade_row['no_price'] / 100.0    # Convert to 0-1
        actual_size = trade_row.get('size', 1)
        actual_side = trade_row.get('side', 'yes')  # 'yes' or 'no'
        
        # ENHANCED: Calculate maximum trade size based on position limits and per-trade cap
        max_inventory = 100  # From config
        per_trade_cap = 5
        max_trade_size = min(actual_size, per_trade_cap, max_inventory)  # Don't exceed single trade limit
        
        # Check if we get filled
        if actual_side == 'yes':
            # YES traded at/above our ask -> we sell
            sell_cross = actual_yes_price > quotes['ask'] if self.strict_cross else (
                (actual_yes_price > quotes['ask']) or (abs(actual_yes_price - quotes['ask']) < 1e-12 and np.random.random() < self.equal_touch_prob)
            )
            if sell_cross:
                # ENHANCED: Calculate position-aware trade size
                # If we sell, we reduce inventory (good if we're long)
                if current_inventory > 0:
                    # We're long, selling is good - can sell up to current inventory
                    max_sell_size = min(max_trade_size, current_inventory)
                else:
                    # We're short or flat, selling makes us more short - limit by position
                    max_sell_size = min(max_trade_size, max_inventory + current_inventory)
                
                if max_sell_size > 0:
                    # Log if trade size was limited
                    if max_sell_size < actual_size:
                        logger.warning(f"Trade size limited: {actual_size} -> {max_sell_size} (sell, inventory={current_inventory})")
                    
                    fills.append({
                        'side': 'sell',
                        'size': max_sell_size,
                        'price': quotes['ask'],  # We sell at our ask
                        'timestamp': trade_row['ts'],
                        'quote_distance': abs(quotes['ask'] - actual_yes_price),
                        'actual_price': actual_yes_price,
                        'original_size': actual_size,
                        'size_limited': max_sell_size < actual_size
                    })
            # YES traded at/below our bid -> we buy
            buy_cross = actual_yes_price < quotes['bid'] if self.strict_cross else (
                (actual_yes_price < quotes['bid']) or (abs(actual_yes_price - quotes['bid']) < 1e-12 and np.random.random() < self.equal_touch_prob)
            )
            if buy_cross:
                if current_inventory < 0:
                    max_buy_size = min(max_trade_size, abs(current_inventory))
                else:
                    max_buy_size = min(max_trade_size, max_inventory - current_inventory)
                if max_buy_size > 0:
                    if max_buy_size < actual_size:
                        logger.warning(f"Trade size limited: {actual_size} -> {max_buy_size} (buy, inventory={current_inventory})")
                    fills.append({
                        'side': 'buy',
                        'size': max_buy_size,
                        'price': quotes['bid'],
                        'timestamp': trade_row['ts'],
                        'quote_distance': abs(quotes['bid'] - actual_yes_price),
                        'actual_price': actual_yes_price,
                        'original_size': actual_size,
                        'size_limited': max_buy_size < actual_size
                    })
        else:  # actual_side == 'no'
            if not self.use_no_prints:
                return fills
            # price-change heuristic on NO to infer aggressor
            if self.last_no_price is None:
                self.last_no_price = actual_no_price
                return fills
            delta = actual_no_price - self.last_no_price
            self.last_no_price = actual_no_price
            tick = 0.01
            y = 1.0 - actual_no_price
            # buyer-aggressed NO -> mapped YES ask lifted at y
            if delta > tick:
                sell_cross_no = y > quotes['ask'] if self.strict_cross else (
                    (y > quotes['ask']) or (abs(y - quotes['ask']) < 1e-12 and np.random.random() < self.equal_touch_prob)
                )
                if sell_cross_no:
                    if current_inventory > 0:
                        max_sell_size = min(max_trade_size, current_inventory)
                    else:
                        max_sell_size = min(max_trade_size, max_inventory + current_inventory)
                    if max_sell_size > 0:
                        fills.append({
                            'side': 'sell',
                            'size': max_sell_size,
                            'price': quotes['ask'],
                            'timestamp': trade_row['ts'],
                            'quote_distance': abs(quotes['ask'] - y),
                            'actual_price': y,
                            'original_size': actual_size,
                            'size_limited': max_sell_size < actual_size
                        })
            # seller-aggressed NO -> mapped YES bid hit at y
            elif delta < -tick:
                buy_cross_no = y < quotes['bid'] if self.strict_cross else (
                    (y < quotes['bid']) or (abs(y - quotes['bid']) < 1e-12 and np.random.random() < self.equal_touch_prob)
                )
                if buy_cross_no:
                    if current_inventory < 0:
                        max_buy_size = min(max_trade_size, abs(current_inventory))
                    else:
                        max_buy_size = min(max_trade_size, max_inventory - current_inventory)
                    if max_buy_size > 0:
                        fills.append({
                            'side': 'buy',
                            'size': max_buy_size,
                            'price': quotes['bid'],
                            'timestamp': trade_row['ts'],
                            'quote_distance': abs(quotes['bid'] - y),
                            'actual_price': y,
                            'original_size': actual_size,
                            'size_limited': max_buy_size < actual_size
                        })
        
        return fills


def improved_backtest(ticker: str):
    """Run improved backtest with mathematical enhancements."""
    print(f'🚀 IMPROVED BACKTEST - MATHEMATICAL ENHANCEMENTS: {ticker}')
    print('='*70)
    
    # Load and process data
    df = pd.read_parquet('data/raw/kalshi_trades_real.parquet')
    df['created_time'] = pd.to_datetime(df['created_time'], format='ISO8601')
    
    # Filter for the specific ticker
    market_data = df[df['ticker'] == ticker].copy()
    
    if len(market_data) == 0:
        print(f"❌ No data found for ticker: {ticker}")
        return None
    
    # Check if this is a Sep 5-6, 2025 game
    if not ('25SEP05' in ticker or '25SEP06' in ticker):
        print(f"❌ Market {ticker} is not from Sep 5-6, 2025 weekend")
        return None
    
    # Filter to pre-game data
    cutoff_time = market_data['created_time'].max() - pd.Timedelta(hours=1)
    pre_game_data = market_data[market_data['created_time'] < cutoff_time].copy()
    
    # Check if average price is in our trading range (0.3 to 0.7)
    avg_price = pre_game_data['yes_price'].mean() / 100.0
    if avg_price < 0.3 or avg_price > 0.7:
        print(f"❌ Market price {avg_price:.3f} outside trading range (0.3-0.7)")
        return None
    
    if len(pre_game_data) < 100:
        print(f"❌ Insufficient pre-game data: {len(pre_game_data)} trades")
        return None
    
    print(f'\\n📊 DATA PREPARATION:')
    print(f'Total trades: {len(market_data):,}')
    print(f'Pre-game trades: {len(pre_game_data):,}')
    print(f'Pre-game percentage: {len(pre_game_data)/len(market_data)*100:.1f}%')
    
    # Process the data for backtesting
    pre_game_data['mid'] = pre_game_data['yes_price'] / 100.0
    pre_game_data['time_to_cutoff'] = (cutoff_time - pre_game_data['created_time']).dt.total_seconds() / 3600
    
    # Select columns needed for backtesting
    backtest_cols = ['created_time', 'mid', 'time_to_cutoff', 'ticker', 'count', 'taker_side', 'yes_price', 'no_price']
    processed_data = pre_game_data[backtest_cols].copy()
    processed_data.columns = ['ts', 'mid', 'time_to_cutoff', 'ticker', 'size', 'side', 'yes_price', 'no_price']
    processed_data = processed_data.sort_values('ts').reset_index(drop=True)
    
    print(f'\\n📈 PROCESSED DATA:')
    print(f'Valid Trades: {len(processed_data):,}')
    print(f'Price Range: {processed_data["mid"].min():.3f} - {processed_data["mid"].max():.3f}')
    print(f'Average Price: {processed_data["mid"].mean():.3f}')
    print(f'Time to Game: {processed_data["time_to_cutoff"].min():.1f} - {processed_data["time_to_cutoff"].max():.1f} hours')
    
    # Initialize improved backtest engine
    engine = ImprovedBacktestEngine()
    
    print(f'\\n🚀 RUNNING IMPROVED BACKTEST...')
    results = engine.run_backtest(processed_data)
    
    # Add inventory liquidation at game time
    print(f'\\n🔄 LIQUIDATING INVENTORY AT GAME TIME...')
    final_inventory = results['final_inventory']
    if abs(final_inventory) > 0:
        # Calculate liquidation fee using new schedule
        liquidation_price = processed_data['mid'].iloc[-1]
        liquidation_spread = 0.02  # 2% spread for liquidation
        fee_base = 0.07 * abs(final_inventory) * liquidation_price * (1 - liquidation_price)
        liquidation_fee = math.ceil(max(0.0, fee_base) * 100.0) / 100.0
        
        if final_inventory > 0:
            liquidation_value = final_inventory * liquidation_price
            results['final_cash'] += liquidation_value
            results['total_fees'] += liquidation_fee
            print(f'Liquidated {final_inventory:.0f} long contracts at {liquidation_price:.3f}')
        else:
            liquidation_value = abs(final_inventory) * liquidation_price
            results['final_cash'] -= liquidation_value
            results['total_fees'] += liquidation_fee
            print(f'Liquidated {abs(final_inventory):.0f} short contracts at {liquidation_price:.3f}')
        
        results['final_inventory'] = 0
        results['final_value'] = results['final_cash']
        results['total_return'] = (results['final_value'] - 1000) / 1000
        
        print(f'Liquidation fee: ${liquidation_fee:.2f}')
        print(f'Final inventory: {results["final_inventory"]:.0f} contracts')
        print(f'Final value after liquidation: ${results["final_value"]:.2f}')
    else:
        print(f'No inventory to liquidate (final inventory: {final_inventory:.0f})')
    
    print(f'\\n🎯 IMPROVED BACKTEST RESULTS FOR {ticker}:')
    print('='*50)
    print(f'Total Return: {results["total_return"]:.2%}')
    print(f'Sharpe Ratio: {results["sharpe_ratio"]:.2f}')
    print(f'Max Drawdown: {results["max_drawdown"]:.2%}')
    print(f'Total Trades: {results["total_trades"]:,}')
    print(f'Total Fees: ${results["total_fees"]:.2f}')
    print(f'Final Value: ${results["final_value"]:.2f}')
    print(f'Final Cash: ${results["final_cash"]:.2f}')
    print(f'Final Inventory: {results["final_inventory"]:.0f}')
    print(f'Inventory Volatility: {results["inventory_volatility"]:.2f}')
    print(f'Max Inventory: {results["max_inventory"]:.0f}')
    print(f'Min Inventory: {results["min_inventory"]:.0f}')
    
    # Enhanced quote analysis
    if 'quote_history' in results and len(results['quote_history']) > 0:
        quotes_df = results['quote_history']
        print(f'\\n📊 ENHANCED QUOTE ANALYSIS:')
        print(f'Average Spread: {quotes_df["spread"].mean():.4f}')
        print(f'Average Momentum: {quotes_df["momentum"].mean():.4f}')
        print(f'Average Momentum Multiplier: {quotes_df["momentum_multiplier"].mean():.2f}')
        print(f'Volatility Enhancement: {quotes_df["volatility_enhancement"].iloc[0]}')
        print(f'Momentum Enabled: {quotes_df["momentum_enabled"].iloc[0]}')
    
    print(f'\\n✅ MATHEMATICAL IMPROVEMENTS APPLIED:')
    print(f'• Risk aversion increased: 0.001 → 0.01 (10x higher)')
    print(f'• Arrival rate decreased: 50.0 → 10.0 (5x lower for wider spreads)')
    print(f'• Market mid calculation: 10-trade → 3-trade average (faster response)')
    print(f'• Volatility enhancement: Added α * σ term to spreads')
    print(f'• Momentum adjustment: Added β * |momentum| multiplier')
    print(f'• Enhanced inventory skewing: 0.5 → 0.8 factor')
    print(f'• More sensitive adverse selection detection')
    
    return results


def main():
    """Main function."""
    # Test with our best performing markets
    test_markets = [
        'KXNCAAFGAME-25SEP06USFFLA-FLA',  # Top performer
        'KXNCAAFGAME-25SEP06WVUOHIO-WVU',  # Second best
        'KXF1RACE-ITAGP25-VER'  # F1 market
    ]
    
    for ticker in test_markets:
        results = improved_backtest(ticker)
        if results:
            print(f'\\n🎉 SUCCESS! Improved backtest completed for {ticker}')
        else:
            print(f'\\n❌ Improved backtest failed for {ticker}')
        print('\\n' + '='*70 + '\\n')
    
    return 0


if __name__ == "__main__":
    exit(main())
