#!/usr/bin/env python3
"""
NCAA Temporal Backtest - Single Capital Pool

This script tests the improved market making algorithm across all NCAA markets
from September 5-6, 2025 with a single $1000 capital pool, trading temporally
across all markets simultaneously with a 3-hour cutoff before game starts.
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
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class TemporalNCAAEngine:
    """Temporal NCAA backtest engine with single capital pool."""
    
    def __init__(self, initial_capital=1000, max_position_per_market=100):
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
        
    def calculate_position_limit(self, ticker, price):
        """Calculate position limit based on available capital."""
        # Calculate how much capital we can allocate to this market
        # Reserve some capital for other markets
        available_capital = self.cash * 0.8  # Use 80% of available cash
        
        # Position limit based on price and available capital
        if price > 0:
            max_contracts = int(available_capital / price)
        else:
            max_contracts = 0
            
        # Apply per-market limit
        max_contracts = min(max_contracts, self.max_position_per_market)
        
        # Apply total exposure limit
        current_exposure = sum(abs(inv) * self.current_quotes.get(ticker, {}).get('mid', 0) 
                              for ticker, inv in self.inventory.items())
        remaining_exposure = self.max_total_exposure - current_exposure
        
        if remaining_exposure > 0 and price > 0:
            max_by_exposure = int(remaining_exposure / price)
            max_contracts = min(max_contracts, max_by_exposure)
        
        return max(0, max_contracts)
    
    def can_trade(self, ticker, side, size, price):
        """Check if we can execute a trade given capital constraints."""
        if side == 'buy':
            required_capital = size * price
            if required_capital > self.cash:
                return False, f"Insufficient cash: need ${required_capital:.2f}, have ${self.cash:.2f}"
        else:  # sell
            if self.inventory[ticker] < size:
                return False, f"Insufficient inventory: need {size}, have {self.inventory[ticker]}"
        
        # Check position limits
        position_limit = self.calculate_position_limit(ticker, price)
        current_position = abs(self.inventory[ticker])
        new_position = abs(self.inventory[ticker] + (size if side == 'buy' else -size))
        
        if new_position > position_limit:
            return False, f"Position limit exceeded: {new_position} > {position_limit}"
        
        return True, "OK"
    
    def execute_trade(self, timestamp, ticker, side, size, price, quote_distance=0):
        """Execute a trade and update positions."""
        # Check if we can trade
        can_trade, reason = self.can_trade(ticker, side, size, price)
        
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
            'size_limited': False  # Could add logic to detect if size was limited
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
    
    def update_quotes(self, timestamp, ticker, market_data):
        """Update quotes for a market based on current market data."""
        if len(market_data) == 0:
            return
        
        # Use the most recent price as mid
        mid = market_data['mid'].iloc[-1]
        
        # Calculate spread (use 2% as default)
        spread = 0.02
        bid = mid - spread/2
        ask = mid + spread/2
        
        # Ensure bid/ask are within [0,1]
        bid = max(0, min(1, bid))
        ask = max(0, min(1, ask))
        
        self.current_quotes[ticker] = {
            'bid': bid,
            'ask': ask,
            'mid': mid,
            'spread': ask - bid
        }
    
    def should_trade(self, ticker, market_data, timestamp):
        """Determine if we should place a trade based on market making logic."""
        if len(market_data) < 2:
            return None, None, None
        
        # Get current market price
        current_price = market_data['mid'].iloc[-1]
        
        # Calculate reservation price (simplified - could be enhanced)
        inventory = self.inventory[ticker]
        risk_aversion = 0.1
        reservation_price = current_price - risk_aversion * inventory
        
        # Calculate bid/ask based on reservation price
        spread = 0.02  # 2% spread
        bid = reservation_price - spread/2
        ask = reservation_price + spread/2
        
        # Ensure bid/ask are within [0,1]
        bid = max(0, min(1, bid))
        ask = max(0, min(1, ask))
        
        # Determine if we should trade
        if current_price <= bid:
            # Market price is at or below our bid - we should buy
            size = min(10, self.calculate_position_limit(ticker, current_price))
            if size > 0:
                return 'buy', size, current_price
        elif current_price >= ask:
            # Market price is at or above our ask - we should sell
            size = min(10, abs(self.inventory[ticker]))
            if size > 0:
                return 'sell', size, current_price
        
        return None, None, None
    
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
    print("🔍 Loading NCAA data for temporal backtesting...")
    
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


def run_temporal_ncaa_backtest():
    """Run temporal NCAA backtest with single capital pool."""
    print("🚀 TEMPORAL NCAA BACKTEST - SINGLE $1000 CAPITAL POOL")
    print("="*80)
    
    # Load data
    data, valid_tickers = load_ncaa_data()
    
    if len(data) == 0:
        print("❌ No valid NCAA data found!")
        return None
    
    # Initialize engine
    engine = TemporalNCAAEngine(initial_capital=1000, max_position_per_market=100)
    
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
            # Estimate game start as 8 PM ET = 1 AM UTC next day
            last_trade_time = data[data['ticker'] == ticker]['created_time'].max()
            estimated_game_start = last_trade_time - pd.Timedelta(hours=1)
            cutoff_time = estimated_game_start - pd.Timedelta(hours=engine.cutoff_hours)
            
            if minute < cutoff_time:
                # Update quotes for this market
                engine.update_quotes(minute, ticker, ticker_data)
                
                # Check if we should trade
                side, size, price = engine.should_trade(ticker, ticker_data, minute)
                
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


def analyze_temporal_results(results):
    """Analyze and display temporal backtest results."""
    print(f"\n📊 TEMPORAL NCAA BACKTEST RESULTS")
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
        
        # Market breakdown
        market_trades = trades_df.groupby('ticker').agg({
            'size': 'count',
            'price': 'mean',
            'inventory': 'last'
        }).round(3)
        market_trades.columns = ['Trades', 'Avg_Price', 'Final_Inventory']
        market_trades = market_trades.sort_values('Trades', ascending=False)
        
        print(f"\n📈 MARKET BREAKDOWN:")
        print('='*60)
        print(f'{"Ticker":<15} {"Trades":<8} {"Avg_Price":<10} {"Final_Inv":<12}')
        print('-'*60)
        for ticker, row in market_trades.head(10).iterrows():
            print(f'{ticker:<15} {row["Trades"]:<8} {row["Avg_Price"]:<10.3f} {row["Final_Inventory"]:<12.0f}')
    
    print(f"\n✅ TEMPORAL BACKTEST COMPLETED!")
    print(f"• Single $1000 capital pool across all NCAA markets")
    print(f"• 3-hour cutoff before game starts")
    print(f"• Temporal trading across all markets simultaneously")
    print(f"• Position limits based on available capital")


def main():
    """Main function for temporal NCAA backtesting."""
    print("🚀 TEMPORAL NCAA BACKTEST - SINGLE CAPITAL POOL")
    print("="*80)
    
    # Run temporal backtest
    results = run_temporal_ncaa_backtest()
    
    if not results:
        print("❌ Temporal backtest failed!")
        return 1
    
    # Analyze results
    analyze_temporal_results(results)
    
    # Save results
    if 'trade_history' in results and len(results['trade_history']) > 0:
        results['trade_history'].to_csv('ncaa_temporal_backtest_trades.csv', index=False)
        print(f"\n💾 Trade history saved to: ncaa_temporal_backtest_trades.csv")
    
    return 0


if __name__ == "__main__":
    exit(main())

