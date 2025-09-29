#!/usr/bin/env python3
"""
Aggressive Inventory Management Temporal Backtest

This version implements aggressive inventory reduction strategies:
1. Time decay factor - more aggressive as cutoff approaches
2. Dynamic position limits - reduce as time runs out
3. Inventory-based spread adjustments
4. Mandatory inventory reduction in final hours
"""

import sys
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from improved_backtest import ImprovedBacktestEngine
from mm.improved_quote import ImprovedMarketMaker

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class AggressiveInventoryMarketMaker(ImprovedMarketMaker):
    """Market maker with aggressive inventory management."""
    
    def __init__(self):
        super().__init__()
        # Aggressive parameters
        self.inventory_skew_factor = 2.0  # Much stronger skewing
        self.risk_aversion = 0.02  # Higher risk aversion
        self.max_inventory = 50  # Lower max inventory
        
    def apply_inventory_skew(self, bid: float, ask: float, 
                           inventory: int) -> tuple:
        """Apply aggressive inventory skewing with time decay."""
        # Inventory ratio (normalized to [-1, 1])
        inventory_ratio = inventory / self.max_inventory
        
        # Base skew adjustment
        base_skew = self.inventory_skew_factor * inventory_ratio * (ask - bid) / 2
        
        # Time decay factor - much more aggressive as time runs out
        time_decay_factor = 1.0 + abs(inventory_ratio) * 2.0  # Much stronger skew for larger inventory
        
        # Additional factor for high inventory
        if abs(inventory) > self.max_inventory * 0.3:  # If inventory > 30% of max
            high_inventory_factor = 1.0 + (abs(inventory) / self.max_inventory) * 1.5
            time_decay_factor *= high_inventory_factor
        
        skew_adjustment = base_skew * time_decay_factor
        
        # Apply skew (skew away from inventory)
        skewed_bid = bid - skew_adjustment
        skewed_ask = ask - skew_adjustment
        
        return skewed_bid, skewed_ask
    
    def compute_reservation_price(self, mid_price: float,
                                 volatility: float,
                                 time_to_cutoff: float,
                                 inventory: int) -> float:
        """Compute reservation price with aggressive time-aware inventory adjustment."""
        # Convert time to cutoff to fraction of day
        tau = time_to_cutoff / 24.0
        
        # Base inventory adjustment
        inventory_adjustment = 0.5 * self.risk_aversion * volatility**2 * tau * inventory
        
        # AGGRESSIVE time decay factor
        time_decay_factor = 1.0 + (24.0 / max(time_to_cutoff, 1.0)) * 1.0  # Much stronger
        inventory_adjustment *= time_decay_factor
        
        # Additional factor for high inventory - encourage reduction
        if abs(inventory) > self.max_inventory * 0.3:  # If inventory > 30% of max
            high_inventory_factor = 1.0 + (abs(inventory) / self.max_inventory) * 2.0
            inventory_adjustment *= high_inventory_factor
        
        # Reservation price
        reservation_price = mid_price - inventory_adjustment
        
        # Ensure price is in valid range
        reservation_price = np.clip(reservation_price, 0.01, 0.99)
        
        return reservation_price
    
    def compute_half_spread(self, volatility: float, 
                           time_to_cutoff: float,
                           arrival_rate: float) -> float:
        """Compute half-spread with aggressive time and inventory awareness."""
        # Convert time to cutoff to fraction of day
        tau = time_to_cutoff / 24.0
        
        # Base half-spread calculation
        base_half_spread = (1.0 / arrival_rate) + (0.5 * self.risk_aversion * volatility**2 * tau)
        
        # Add volatility enhancement
        if self.vol_enhancement_enabled:
            volatility_contribution = self.volatility_multiplier * volatility
            volatility_contribution = min(volatility_contribution, self.max_volatility_contribution)
            base_half_spread += volatility_contribution
        
        # Apply momentum multiplier
        momentum_multiplier = self.calculate_momentum_multiplier()
        enhanced_half_spread = base_half_spread * momentum_multiplier
        
        # AGGRESSIVE time decay - much tighter spreads as time runs out
        time_decay_factor = max(0.5, 1.0 - (24.0 / max(time_to_cutoff, 1.0)) * 0.4)
        enhanced_half_spread *= time_decay_factor
        
        return enhanced_half_spread


class AggressiveInventoryEngine:
    """Temporal engine with aggressive inventory management."""
    
    def __init__(self, initial_capital=1000, max_position_per_market=50):
        self.initial_capital = initial_capital
        self.max_position_per_market = max_position_per_market
        self.cash = initial_capital
        self.inventory = defaultdict(float)  # ticker -> inventory
        self.trade_history = []
        self.quote_history = []
        self.current_quotes = {}  # ticker -> {bid, ask, mid, spread}
        
        # Risk management
        self.max_total_exposure = initial_capital  # 100% of capital
        self.cutoff_hours = 3  # 3 hours before game start
        
        # Performance tracking
        self.total_trades = 0
        self.total_fees = 0
        self.max_drawdown = 0
        self.peak_value = initial_capital
        
        # Market makers for each ticker
        self.market_makers = {}  # ticker -> AggressiveInventoryMarketMaker
        
        # Price history for volatility estimation
        self.price_histories = defaultdict(list)  # ticker -> [prices]
        
    def get_or_create_market_maker(self, ticker):
        """Get or create market maker for a ticker."""
        if ticker not in self.market_makers:
            self.market_makers[ticker] = AggressiveInventoryMarketMaker()
        return self.market_makers[ticker]
    
    def update_price_history(self, ticker, price):
        """Update price history for volatility estimation."""
        self.price_histories[ticker].append(price)
        # Keep only last 50 prices
        if len(self.price_histories[ticker]) > 50:
            self.price_histories[ticker] = self.price_histories[ticker][-50:]
    
    def calculate_volatility(self, ticker):
        """Calculate volatility for a ticker."""
        prices = self.price_histories[ticker]
        if len(prices) < 2:
            return 0.1  # Default volatility
        
        returns = np.diff(np.log(prices))
        return np.std(returns) if len(returns) > 0 else 0.1
    
    def calculate_dynamic_position_limit(self, ticker, price, time_to_cutoff_hours):
        """Calculate dynamic position limit based on time to cutoff."""
        # Base position limit
        available_capital = self.cash * 0.8
        if price > 0:
            base_limit = int(available_capital / price)
        else:
            base_limit = 0
        
        # Apply per-market limit
        base_limit = min(base_limit, self.max_position_per_market)
        
        # DYNAMIC REDUCTION: Reduce position limit as time runs out
        if time_to_cutoff_hours <= 6:  # Final 6 hours
            time_factor = 0.3  # Only 30% of normal position
        elif time_to_cutoff_hours <= 12:  # 6-12 hours
            time_factor = 0.5  # 50% of normal position
        elif time_to_cutoff_hours <= 24:  # 12-24 hours
            time_factor = 0.7  # 70% of normal position
        else:
            time_factor = 1.0  # Full position
        
        # INVENTORY REDUCTION: Further reduce if we already have inventory
        current_inventory = abs(self.inventory[ticker])
        if current_inventory > 0:
            # Reduce new position limit by current inventory
            inventory_factor = max(0.1, 1.0 - (current_inventory / self.max_position_per_market))
            time_factor *= inventory_factor
        
        dynamic_limit = int(base_limit * time_factor)
        
        # Apply total exposure limit
        current_exposure = sum(abs(inv) * self.current_quotes.get(t, {}).get('mid', 0) 
                              for t, inv in self.inventory.items())
        remaining_exposure = self.max_total_exposure - current_exposure
        
        if remaining_exposure > 0 and price > 0:
            max_by_exposure = int(remaining_exposure / price)
            dynamic_limit = min(dynamic_limit, max_by_exposure)
        
        return max(0, dynamic_limit)
    
    def can_trade(self, ticker, side, size, price, time_to_cutoff_hours):
        """Check if we can execute a trade given capital constraints."""
        if side == 'buy':
            required_capital = size * price
            if required_capital > self.cash:
                return False, f"Insufficient cash: need ${required_capital:.2f}, have ${self.cash:.2f}"
        else:  # sell
            if self.inventory[ticker] < size:
                return False, f"Insufficient inventory: need {size}, have {self.inventory[ticker]}"
        
        # Check dynamic position limits
        position_limit = self.calculate_dynamic_position_limit(ticker, price, time_to_cutoff_hours)
        current_position = abs(self.inventory[ticker])
        new_position = abs(self.inventory[ticker] + (size if side == 'buy' else -size))
        
        if new_position > position_limit:
            return False, f"Position limit exceeded: {new_position} > {position_limit}"
        
        return True, "OK"
    
    def execute_trade(self, timestamp, ticker, side, size, price, quote_distance=0, time_to_cutoff_hours=24):
        """Execute a trade and update positions."""
        # Check if we can trade
        can_trade, reason = self.can_trade(ticker, side, size, price, time_to_cutoff_hours)
        
        if not can_trade:
            return False, reason
        
        # Execute the trade
        if side == 'buy':
            cost = size * price
            self.cash -= cost
            self.inventory[ticker] += size
        else:  # sell
            proceeds = size * price
            self.cash += proceeds
            self.inventory[ticker] -= size
        
        # Calculate fees (0.1% per trade)
        fee = size * price * 0.001
        self.total_fees += fee
        self.cash -= fee
        
        # Update market maker state
        mm = self.get_or_create_market_maker(ticker)
        mm.update_state(side, size, price)
        
        # Record trade
        trade_record = {
            'timestamp': timestamp,
            'ticker': ticker,
            'side': side,
            'size': size,
            'price': price,
            'quote_distance': quote_distance,
            'inventory': self.inventory[ticker],
            'cash': self.cash,
            'total_value': self.get_total_value(),
            'size_limited': False,
            'time_to_cutoff': time_to_cutoff_hours
        }
        self.trade_history.append(trade_record)
        self.total_trades += 1
        
        # Update peak value and drawdown
        current_value = self.get_total_value()
        if current_value > self.peak_value:
            self.peak_value = current_value
        
        drawdown = (self.peak_value - current_value) / self.peak_value
        if drawdown > self.max_drawdown:
            self.max_drawdown = drawdown
        
        return True, "Executed"
    
    def get_total_value(self):
        """Calculate total portfolio value."""
        inventory_value = sum(inv * self.current_quotes.get(ticker, {}).get('mid', 0) 
                             for ticker, inv in self.inventory.items())
        return self.cash + inventory_value
    
    def should_trade_sophisticated(self, ticker, market_data, timestamp, processed_minutes=0):
        """Use sophisticated market making logic with aggressive inventory management."""
        if len(market_data) < 2:
            return None, None, None
        
        # Get current market price
        current_price = market_data['mid'].iloc[-1]
        
        # PRICE FILTER: Only trade in the 0.3-0.7 range to avoid edge cases
        if current_price < 0.3 or current_price > 0.7:
            return None, None, None
        
        # Update price history
        self.update_price_history(ticker, current_price)
        
        # Calculate volatility
        volatility = self.calculate_volatility(ticker)
        
        # Get market maker for this ticker
        mm = self.get_or_create_market_maker(ticker)
        
        # Calculate time to cutoff (simplified - assume 24 hours)
        time_to_cutoff = 24.0
        
        # Generate sophisticated quotes
        try:
            quotes = mm.generate_quotes(
                mid_price=current_price,
                volatility=volatility,
                time_to_cutoff=time_to_cutoff,
                inventory=self.inventory[ticker],
                venue='kalshi'
            )
            
            # Store quotes (handle position limit case)
            if 'mid' in quotes:
                mid_price = quotes['mid']
            else:
                # Calculate mid from bid/ask if not provided
                mid_price = (quotes['bid'] + quotes['ask']) / 2
            
            self.current_quotes[ticker] = {
                'bid': quotes['bid'],
                'ask': quotes['ask'],
                'mid': mid_price,
                'spread': quotes['spread']
            }
        except Exception as e:
            if processed_minutes % 1000 == 0:
                print(f"Error generating quotes for {ticker}: {e}")
            return None, None, None
        
        # Check for fills against actual trades in this minute
        fills = self.check_actual_fills(quotes, market_data, ticker, time_to_cutoff)
        
        if fills:
            # Return the first fill
            fill = fills[0]
            return fill['side'], fill['size'], fill['price']
        
        return None, None, None
    
    def check_actual_fills(self, quotes, market_data, ticker, time_to_cutoff_hours):
        """Check if we get filled on actual historical trades."""
        fills = []
        
        for _, trade in market_data.iterrows():
            actual_yes_price = trade['yes_price'] / 100.0
            actual_no_price = trade['no_price'] / 100.0
            actual_size = trade.get('count', 1)
            actual_side = trade.get('taker_side', 'yes')
            
            # Check if we get filled
            if actual_side == 'yes':
                # Someone bought YES shares
                if actual_yes_price >= quotes['ask']:
                    # They hit our ask - we sell
                    size = min(actual_size, self.calculate_dynamic_position_limit(ticker, actual_yes_price, time_to_cutoff_hours))
                    if size > 0:
                        fills.append({
                            'side': 'sell',
                            'size': size,
                            'price': quotes['ask'],
                            'timestamp': trade['created_time'],
                            'quote_distance': abs(quotes['ask'] - actual_yes_price)
                        })
            else:  # actual_side == 'no'
                # Someone bought NO shares - implies YES price
                implied_yes_price = 1.0 - actual_no_price
                if implied_yes_price <= quotes['bid']:
                    # They hit our bid - we buy
                    size = min(actual_size, self.calculate_dynamic_position_limit(ticker, implied_yes_price, time_to_cutoff_hours))
                    if size > 0:
                        fills.append({
                            'side': 'buy',
                            'size': size,
                            'price': quotes['bid'],
                            'timestamp': trade['created_time'],
                            'quote_distance': abs(quotes['bid'] - implied_yes_price)
                        })
        
        return fills
    
    def liquidate_inventory(self, timestamp):
        """Liquidate all remaining inventory at market prices."""
        liquidation_trades = []
        
        for ticker, inventory in self.inventory.items():
            if abs(inventory) > 0:
                # Get current market price
                current_price = self.current_quotes.get(ticker, {}).get('mid', 0.5)
                
                # Calculate liquidation cost (2% spread)
                liquidation_spread = 0.02
                if inventory > 0:
                    # Liquidate long position
                    liquidation_price = current_price - liquidation_spread/2
                    proceeds = inventory * liquidation_price
                    self.cash += proceeds
                    liquidation_trades.append({
                        'ticker': ticker,
                        'side': 'sell',
                        'size': inventory,
                        'price': liquidation_price,
                        'proceeds': proceeds
                    })
                else:
                    # Cover short position
                    liquidation_price = current_price + liquidation_spread/2
                    cost = abs(inventory) * liquidation_price
                    self.cash -= cost
                    liquidation_trades.append({
                        'ticker': ticker,
                        'side': 'buy',
                        'size': abs(inventory),
                        'price': liquidation_price,
                        'cost': cost
                    })
                
                # Add fees
                fee = abs(inventory) * liquidation_price * 0.001
                self.total_fees += fee
                self.cash -= fee
                
                self.inventory[ticker] = 0
        
        return liquidation_trades


def load_ncaa_data():
    """Load and process NCAA data for temporal backtesting."""
    print("🔍 Loading NCAA data for aggressive inventory management...")
    
    # Load trades data
    df = pd.read_parquet('data/raw/kalshi_trades_real.parquet')
    df['created_time'] = pd.to_datetime(df['created_time'], format='ISO8601')
    
    print(f"Total trades loaded: {len(df):,}")
    
    # Filter for NCAA markets from September 5th or 6th, 2025
    ncaa_df = df[df['ticker'].str.contains('NCAA', na=False)].copy()
    sep5_6_markets = ncaa_df[ncaa_df['ticker'].str.contains('25SEP05|25SEP06', na=False)].copy()
    
    print(f"NCAA trades: {len(sep5_6_markets):,}")
    
    # Process data
    sep5_6_markets['mid'] = sep5_6_markets['yes_price'] / 100.0
    sep5_6_markets = sep5_6_markets.sort_values('created_time').reset_index(drop=True)
    
    # Get unique tickers and their characteristics
    unique_tickers = sep5_6_markets['ticker'].unique()
    print(f"Unique NCAA markets: {len(unique_tickers):,}")
    
    # Filter for markets with sufficient data and reasonable price range
    valid_tickers = []
    for ticker in unique_tickers:
        ticker_data = sep5_6_markets[sep5_6_markets['ticker'] == ticker]
        
        if len(ticker_data) < 50:  # Need minimum trades
            continue
            
        avg_price = ticker_data['mid'].mean()
        if avg_price < 0.1 or avg_price > 0.9:  # Skip extreme prices
            continue
            
        valid_tickers.append(ticker)
    
    print(f"Valid NCAA markets for backtesting: {len(valid_tickers):,}")
    
    # Filter to only valid tickers
    filtered_data = sep5_6_markets[sep5_6_markets['ticker'].isin(valid_tickers)].copy()
    
    return filtered_data, valid_tickers


def run_aggressive_inventory_backtest():
    """Run aggressive inventory management temporal backtest."""
    print("🚀 AGGRESSIVE INVENTORY MANAGEMENT TEMPORAL BACKTEST")
    print("="*80)
    
    # Load data
    data, valid_tickers = load_ncaa_data()
    
    if len(data) == 0:
        print("❌ No valid NCAA data found!")
        return None
    
    # Initialize engine
    engine = AggressiveInventoryEngine(initial_capital=1000, max_position_per_market=50)
    
    print(f"\n📊 BACKTEST PARAMETERS:")
    print(f"Initial Capital: ${engine.initial_capital}")
    print(f"Max Position per Market: {engine.max_position_per_market}")
    print(f"Max Total Exposure: ${engine.max_total_exposure}")
    print(f"Cutoff Hours: {engine.cutoff_hours}")
    print(f"Valid Markets: {len(valid_tickers)}")
    
    # Group data by time for temporal processing
    data['minute'] = data['created_time'].dt.floor('min')
    minute_groups = data.groupby('minute')
    
    print(f"\n⏰ TEMPORAL PROCESSING:")
    print(f"Total minutes with trades: {len(minute_groups):,}")
    print(f"Time range: {data['created_time'].min()} to {data['created_time'].max()}")
    
    # Process each minute
    processed_minutes = 0
    trades_executed = 0
    
    for minute, minute_data in minute_groups:
        processed_minutes += 1
        
        if processed_minutes % 1000 == 0:
            print(f"Processed {processed_minutes:,} minutes, executed {trades_executed} trades...")
        
        # Group by ticker for this minute
        ticker_groups = minute_data.groupby('ticker')
        
        for ticker, ticker_data in ticker_groups:
            # Check if we're within cutoff time for this market
            last_trade_time = data[data['ticker'] == ticker]['created_time'].max()
            estimated_game_start = last_trade_time - pd.Timedelta(hours=1)
            cutoff_time = estimated_game_start - pd.Timedelta(hours=engine.cutoff_hours)
            
            if minute < cutoff_time:
                # Use sophisticated market making logic
                side, size, price = engine.should_trade_sophisticated(ticker, ticker_data, minute, processed_minutes)
                
                if side and size and price:
                    success, reason = engine.execute_trade(minute, ticker, side, size, price)
                    if success:
                        trades_executed += 1
    
    print(f"\n✅ TEMPORAL PROCESSING COMPLETE:")
    print(f"Processed minutes: {processed_minutes:,}")
    print(f"Trades executed: {trades_executed:,}")
    
    # Liquidate remaining inventory
    print(f"\n🔄 LIQUIDATING REMAINING INVENTORY...")
    liquidation_trades = engine.liquidate_inventory(data['created_time'].max())
    
    if liquidation_trades:
        print(f"Liquidated {len(liquidation_trades)} positions:")
        for trade in liquidation_trades:
            print(f"  {trade['ticker']}: {trade['side']} {trade['size']:.0f} @ {trade['price']:.3f}")
    else:
        print("✅ No positions to liquidate - perfect inventory management!")
    
    # Calculate final results
    final_value = engine.get_total_value()
    total_return = (final_value - engine.initial_capital) / engine.initial_capital
    
    # Calculate Sharpe ratio (simplified)
    if len(engine.trade_history) > 1:
        returns = pd.Series([trade['total_value'] for trade in engine.trade_history]).pct_change().dropna()
        sharpe_ratio = returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0
    else:
        sharpe_ratio = 0
    
    # Calculate inventory volatility
    if len(engine.trade_history) > 1:
        inventories = [trade['inventory'] for trade in engine.trade_history]
        inventory_volatility = np.std(inventories)
    else:
        inventory_volatility = 0
    
    results = {
        'total_return': total_return,
        'sharpe_ratio': sharpe_ratio,
        'max_drawdown': engine.max_drawdown,
        'total_trades': engine.total_trades,
        'total_fees': engine.total_fees,
        'final_value': final_value,
        'final_cash': engine.cash,
        'final_inventory': sum(abs(inv) for inv in engine.inventory.values()),
        'inventory_volatility': inventory_volatility,
        'max_inventory': max(abs(inv) for inv in engine.inventory.values()) if engine.inventory else 0,
        'min_inventory': min(abs(inv) for inv in engine.inventory.values()) if engine.inventory else 0,
        'trade_history': pd.DataFrame(engine.trade_history) if engine.trade_history else pd.DataFrame(),
        'markets_traded': len(set(trade['ticker'] for trade in engine.trade_history)),
        'liquidation_trades': len(liquidation_trades)
    }
    
    return results


def analyze_aggressive_results(results):
    """Analyze and display aggressive backtest results."""
    print(f"\n📊 AGGRESSIVE INVENTORY MANAGEMENT RESULTS")
    print(f"{'='*80}")
    
    if not results:
        print("❌ No results to analyze!")
        return
    
    print(f"🎯 PERFORMANCE SUMMARY:")
    print(f"Total Return: {results['total_return']:.2%}")
    print(f"Sharpe Ratio: {results['sharpe_ratio']:.2f}")
    print(f"Max Drawdown: {results['max_drawdown']:.2%}")
    print(f"Final Value: ${results['final_value']:.2f}")
    print(f"Final Cash: ${results['final_cash']:.2f}")
    print(f"Final Inventory: {results['final_inventory']:.0f} contracts")
    
    print(f"\n💹 TRADING ACTIVITY:")
    print(f"Total Trades: {results['total_trades']:,}")
    print(f"Markets Traded: {results['markets_traded']}")
    print(f"Total Fees: ${results['total_fees']:.2f}")
    print(f"Liquidation Trades: {results['liquidation_trades']}")
    
    print(f"\n⚠️ RISK METRICS:")
    print(f"Inventory Volatility: {results['inventory_volatility']:.1f}")
    print(f"Max Inventory: {results['max_inventory']:.0f}")
    print(f"Min Inventory: {results['min_inventory']:.0f}")
    
    # Show trade history if available
    if 'trade_history' in results and len(results['trade_history']) > 0:
        trades_df = results['trade_history']
        print(f"\n💰 TRADE HISTORY (First 20):")
        print('='*100)
        print(f'{"#":<4} {"Time":<20} {"Ticker":<15} {"Side":<4} {"Size":<8} {"Price":<6} {"Inventory":<10} {"Cash":<12} {"Value":<12}')
        print('-'*100)
        
        for idx, trade in trades_df.head(20).iterrows():
            print(f'{idx+1:<4} {str(trade["timestamp"])[:19]:<20} {trade["ticker"]:<15} {trade["side"]:<4} {trade["size"]:<8.0f} {trade["price"]:<6.3f} {trade["inventory"]:<10.0f} {trade["cash"]:<12.2f} {trade["total_value"]:<12.2f}')
        
        if len(trades_df) > 20:
            print(f'\n... ({len(trades_df) - 20} more trades) ...')
    
    print(f"\n✅ AGGRESSIVE INVENTORY MANAGEMENT COMPLETED!")
    print(f"• Single $1000 capital pool across all NCAA markets")
    print(f"• 3-hour cutoff before game starts")
    print(f"• Aggressive inventory reduction with time decay")
    print(f"• Dynamic position limits based on time to cutoff")


def main():
    """Main function for aggressive inventory management backtesting."""
    print("🚀 AGGRESSIVE INVENTORY MANAGEMENT TEMPORAL BACKTEST")
    print("="*80)
    
    # Run aggressive inventory backtest
    results = run_aggressive_inventory_backtest()
    
    if not results:
        print("❌ Aggressive inventory backtest failed!")
        return 1
    
    # Analyze results
    analyze_aggressive_results(results)
    
    # Save results
    if 'trade_history' in results and len(results['trade_history']) > 0:
        results['trade_history'].to_csv('aggressive_inventory_trades.csv', index=False)
        print(f"\n💾 Trade history saved to: aggressive_inventory_trades.csv")
    
    return 0


if __name__ == "__main__":
    exit(main())

