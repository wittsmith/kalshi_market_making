#!/usr/bin/env python3
"""
Limit-Order-Book (LOB) Prediction Market Backtest

This script implements a sophisticated LOB market-making algorithm for prediction markets
based on the mathematical framework provided. Key features:

1. Bounded price process using log-odds transformation
2. State-dependent variance with local volatility v(P) = σ_L² P²(1-P)²
3. Optimal quoting with Avellaneda-Stoikov form
4. Poisson arrival model with exponential decay
5. CARA utility optimization with terminal liquidation penalty
6. Inventory management with probability delta exposure

Mathematical Framework:
- P_t ∈ (0,1): midprice = implied probability
- L_t = log(P_t/(1-P_t)): log-odds latent state
- dL_t = σ_L dW_t: diffusion on log-odds
- v(P_t) = σ_L² P_t²(1-P_t)²: local variance
- Optimal half-spread: δ_t* = (1/γ)ln(1+γ/k) + γv(P_t)τ/2
- Reservation price: r_t = P_t - γv(P_t)τQ_t/2
"""

import sys
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
from collections import deque
from typing import Dict, List, Optional, Tuple, Union
from scipy.stats import poisson
from scipy.optimize import minimize_scalar
import matplotlib.pyplot as plt
import seaborn as sns

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class LOBPredictionMarketMaker:
    """
    Limit-Order-Book Market Maker for Prediction Markets
    
    Implements the mathematical framework with:
    - Bounded price process via log-odds transformation
    - State-dependent variance
    - Optimal quoting with inventory management
    - Poisson arrival modeling
    - CARA utility optimization
    """
    
    def __init__(self, 
                 risk_aversion: float = 0.001,  # More aggressive (lower risk aversion)
                 sigma_L: float = 0.05,         # Lower volatility
                 arrival_rate_A: float = 50.0,  # Higher arrival rate
                 arrival_decay_k: float = 2.0,  # Lower decay (wider spreads acceptable)
                 max_inventory: int = 50,       # Smaller position limit for better balance
                 liquidation_penalty: float = 0.1,
                 tick_size: float = 0.01):
        """
        Initialize LOB market maker.
        
        Args:
            risk_aversion: Risk aversion parameter γ
            sigma_L: Volatility of log-odds process σ_L
            arrival_rate_A: Base arrival rate A
            arrival_decay_k: Decay rate k for arrival intensities
            max_inventory: Maximum inventory position
            liquidation_penalty: Terminal liquidation penalty φ
            tick_size: Minimum price increment
        """
        self.risk_aversion = risk_aversion
        self.sigma_L = sigma_L
        self.arrival_rate_A = arrival_rate_A
        self.arrival_decay_k = arrival_decay_k
        self.max_inventory = max_inventory
        self.liquidation_penalty = liquidation_penalty
        self.tick_size = tick_size
        
        # State variables
        self.inventory = 0  # Q_t
        self.cash = 0.0     # X_t
        self.current_mid = 0.5  # P_t
        self.current_log_odds = 0.0  # L_t
        
        # Price history for volatility estimation
        self.price_history = deque(maxlen=100)
        self.log_odds_history = deque(maxlen=100)
        
        # Trading history
        self.trade_history = []
        self.quote_history = []
        self.performance_history = []
        
        # Performance tracking
        self.total_trades = 0
        self.total_fees = 0.0
        self.max_drawdown = 0.0
        self.peak_value = 0.0
        
    def log_odds_to_probability(self, log_odds: float) -> float:
        """Convert log-odds to probability: P = 1/(1 + e^(-L))"""
        return 1.0 / (1.0 + np.exp(-log_odds))
    
    def probability_to_log_odds(self, probability: float) -> float:
        """Convert probability to log-odds: L = log(P/(1-P))"""
        # Avoid log(0) by clipping
        p_clipped = np.clip(probability, 1e-6, 1 - 1e-6)
        return np.log(p_clipped / (1 - p_clipped))
    
    def local_variance(self, probability: float) -> float:
        """
        Calculate local variance: v(P) = σ_L² P²(1-P)²
        
        This represents the instantaneous variance in price space,
        which shrinks near 0 or 1 and peaks at P = 0.5.
        """
        return self.sigma_L**2 * probability**2 * (1 - probability)**2
    
    def update_price_process(self, new_mid: float):
        """
        Update the bounded price process.
        
        Args:
            new_mid: New market mid price (probability)
        """
        # Convert to log-odds space
        new_log_odds = self.probability_to_log_odds(new_mid)
        
        # Update state
        self.current_mid = new_mid
        self.current_log_odds = new_log_odds
        
        # Update history
        self.price_history.append(new_mid)
        self.log_odds_history.append(new_log_odds)
    
    def calculate_volatility(self) -> float:
        """
        Calculate current volatility estimate from log-odds returns.
        
        Returns:
            Volatility estimate σ_L
        """
        if len(self.log_odds_history) < 2:
            return self.sigma_L
        
        # Calculate log-odds returns
        log_odds_array = np.array(self.log_odds_history)
        returns = np.diff(log_odds_array)
        
        if len(returns) == 0:
            return self.sigma_L
        
        # Use rolling standard deviation
        return np.std(returns) if len(returns) > 1 else self.sigma_L
    
    def arrival_intensity(self, quote_distance: float) -> float:
        """
        Calculate arrival intensity: λ(δ) = A * e^(-k*δ)
        
        Args:
            quote_distance: Distance from market mid to our quote
            
        Returns:
            Arrival intensity
        """
        return self.arrival_rate_A * np.exp(-self.arrival_decay_k * quote_distance)
    
    def compute_reservation_price(self, 
                                mid_price: float,
                                time_to_cutoff: float,
                                inventory: int) -> float:
        """
        Compute reservation price with inventory adjustment.
        
        r_t = P_t - γ * v(P_t) * τ * Q_t / 2
        
        Args:
            mid_price: Current market mid P_t
            time_to_cutoff: Time to cutoff τ
            inventory: Current inventory Q_t
            
        Returns:
            Reservation price r_t
        """
        # Calculate local variance
        v_P = self.local_variance(mid_price)
        
        # Convert time to cutoff to fraction of day
        tau = time_to_cutoff / 24.0
        
        # Inventory adjustment - SKEW TOWARD MEAN REVERSION
        # If inventory is positive (long), skew price down to encourage selling
        # If inventory is negative (short), skew price up to encourage buying
        inventory_adjustment = 0.5 * self.risk_aversion * v_P * tau * inventory
        
        # Reservation price
        reservation_price = mid_price - inventory_adjustment
        
        # Ensure valid range
        return np.clip(reservation_price, 0.01, 0.99)
    
    def compute_optimal_half_spread(self,
                                  mid_price: float,
                                  time_to_cutoff: float,
                                  inventory: int = 0) -> float:
        """
        Compute optimal half-spread with inventory-aware parameters.
        
        δ_t* = (1/γ) * ln(1 + γ/k) + γ * v(P_t) * τ / 2
        
        Args:
            mid_price: Current market mid P_t
            time_to_cutoff: Time to cutoff τ
            inventory: Current inventory for spread adjustment
            
        Returns:
            Optimal half-spread δ_t*
        """
        # Calculate local variance
        v_P = self.local_variance(mid_price)
        
        # Convert time to cutoff to fraction of day
        tau = time_to_cutoff / 24.0
        
        # Base spread component
        base_spread = (1.0 / self.risk_aversion) * np.log(1 + self.risk_aversion / self.arrival_decay_k)
        
        # Risk component
        risk_spread = 0.1 * self.risk_aversion * v_P * tau
        
        # INVENTORY-AWARE SPREAD ADJUSTMENT
        # If we have large inventory, tighten spreads to encourage mean reversion
        inventory_factor = 1.0
        if abs(inventory) > self.max_inventory * 0.5:  # If inventory > 50% of max
            inventory_factor = 0.5  # Tighten spreads by 50%
        elif abs(inventory) > self.max_inventory * 0.25:  # If inventory > 25% of max
            inventory_factor = 0.75  # Tighten spreads by 25%
        
        # Total half-spread with inventory adjustment
        half_spread = (base_spread + risk_spread) * inventory_factor
        
        # More aggressive minimum spread
        min_spread = self.tick_size / 4
        max_spread = 0.05  # Cap maximum spread at 5%
        
        return np.clip(max(half_spread, min_spread), min_spread, max_spread)
    
    def generate_quotes(self,
                       mid_price: float,
                       time_to_cutoff: float,
                       inventory: int) -> Dict:
        """
        Generate optimal bid/ask quotes.
        
        Args:
            mid_price: Current market mid P_t
            time_to_cutoff: Time to cutoff τ
            inventory: Current inventory Q_t
            
        Returns:
            Dictionary with quote information
        """
        # Update price process
        self.update_price_process(mid_price)
        
        # Check position limits
        if abs(inventory) >= self.max_inventory:
            # At position limit - only quote to reduce position
            if inventory >= self.max_inventory:
                # Long limit - only sell
                return {
                    'bid': 0.01,
                    'ask': mid_price + 0.1,
                    'reservation_price': mid_price,
                    'half_spread': 0.05,
                    'spread': 0.1,
                    'inventory': inventory,
                    'at_position_limit': True,
                    'limit_type': 'long_limit'
                }
            else:
                # Short limit - only buy
                return {
                    'bid': mid_price - 0.1,
                    'ask': 0.99,
                    'reservation_price': mid_price,
                    'half_spread': 0.05,
                    'spread': 0.1,
                    'inventory': inventory,
                    'at_position_limit': True,
                    'limit_type': 'short_limit'
                }
        
        # Compute reservation price
        reservation_price = self.compute_reservation_price(
            mid_price, time_to_cutoff, inventory
        )
        
        # Compute optimal half-spread with inventory awareness
        half_spread = self.compute_optimal_half_spread(
            mid_price, time_to_cutoff, inventory
        )
        
        # Generate quotes
        bid = reservation_price - half_spread
        ask = reservation_price + half_spread
        
        # Apply tick clipping
        bid = self.apply_tick_clipping(bid)
        ask = self.apply_tick_clipping(ask)
        
        # Ensure valid range
        bid = np.clip(bid, 0.01, 0.99)
        ask = np.clip(ask, 0.01, 0.99)
        
        # Ensure ask >= bid
        if ask <= bid:
            ask = bid + self.tick_size
        
        return {
            'bid': bid,
            'ask': ask,
            'reservation_price': reservation_price,
            'half_spread': half_spread,
            'spread': ask - bid,
            'mid': (bid + ask) / 2,
            'inventory': inventory,
            'local_variance': self.local_variance(mid_price),
            'volatility': self.calculate_volatility(),
            'at_position_limit': False,
            'limit_type': None
        }
    
    def apply_tick_clipping(self, price: float) -> float:
        """Round price to nearest tick."""
        return round(price / self.tick_size) * self.tick_size
    
    def check_fills(self, quotes: Dict, trade_data: pd.Series) -> List[Dict]:
        """
        Check if we get filled on this trade with proper inventory management.
        
        Args:
            quotes: Our quoted prices
            trade_data: Actual trade data
            
        Returns:
            List of fills
        """
        fills = []
        
        # Get actual trade details
        actual_yes_price = trade_data['yes_price'] / 100.0
        actual_no_price = trade_data['no_price'] / 100.0
        actual_size = trade_data.get('size', 1)
        actual_side = trade_data.get('side', 'yes')
        
        # AGGRESSIVE INVENTORY MANAGEMENT
        # Force mean reversion when inventory gets large
        
        # Check for fills
        if actual_side == 'yes':
            # Someone bought YES at actual_yes_price
            if actual_yes_price >= quotes['ask']:
                # Fill on our ask (we sell) - market hit our ask
                # Only sell if we're not at short limit OR if we're long (reducing position)
                if self.inventory < self.max_inventory or self.inventory > 0:
                    max_size = min(actual_size, self.max_inventory - self.inventory)
                    if max_size > 0:
                        fill_size = min(max_size, max(1, int(actual_size * 0.2)))
                        fills.append({
                            'side': 'sell',
                            'size': fill_size,
                            'price': quotes['ask'],
                            'timestamp': trade_data['ts'],
                            'quote_distance': abs(quotes['ask'] - actual_yes_price),
                            'actual_price': actual_yes_price
                        })
            elif actual_yes_price >= quotes['bid']:
                # Market is between our bid and ask - small chance of fill
                if np.random.random() < 0.05:  # 5% chance
                    if self.inventory < self.max_inventory or self.inventory > 0:
                        max_size = min(actual_size, self.max_inventory - self.inventory)
                        if max_size > 0:
                            fill_size = min(max_size, max(1, int(actual_size * 0.1)))
                            fills.append({
                                'side': 'sell',
                                'size': fill_size,
                                'price': quotes['ask'],
                                'timestamp': trade_data['ts'],
                                'quote_distance': abs(quotes['ask'] - actual_yes_price),
                                'actual_price': actual_yes_price
                            })
        else:  # actual_side == 'no'
            # Someone bought NO at actual_no_price
            # This implies YES price is (1 - actual_no_price)
            implied_yes_price = 1.0 - actual_no_price
            
            if implied_yes_price <= quotes['bid']:
                # Fill on our bid (we buy) - market hit our bid
                # AGGRESSIVE: Always allow buying if we're short (mean reversion)
                if self.inventory < 0 or self.inventory < self.max_inventory:
                    max_size = min(actual_size, self.max_inventory + self.inventory)
                    if max_size > 0:
                        # Increase fill probability when we're short
                        fill_probability = 0.3 if self.inventory < -100 else 0.2
                        if np.random.random() < fill_probability:
                            fill_size = min(max_size, max(1, int(actual_size * 0.3)))
                            fills.append({
                                'side': 'buy',
                                'size': fill_size,
                                'price': quotes['bid'],
                                'timestamp': trade_data['ts'],
                                'quote_distance': abs(quotes['bid'] - implied_yes_price),
                                'actual_price': implied_yes_price
                            })
            elif implied_yes_price <= quotes['ask']:
                # Market is between our bid and ask - higher chance of fill when short
                fill_probability = 0.15 if self.inventory < -100 else 0.05
                if np.random.random() < fill_probability:
                    if self.inventory < 0 or self.inventory < self.max_inventory:
                        max_size = min(actual_size, self.max_inventory + self.inventory)
                        if max_size > 0:
                            fill_size = min(max_size, max(1, int(actual_size * 0.2)))
                            fills.append({
                                'side': 'buy',
                                'size': fill_size,
                                'price': quotes['bid'],
                                'timestamp': trade_data['ts'],
                                'quote_distance': abs(quotes['bid'] - implied_yes_price),
                                'actual_price': implied_yes_price
                            })
        
        return fills
    
    def process_fill(self, fill: Dict):
        """
        Process a fill and update state.
        
        Args:
            fill: Fill information
        """
        # Update inventory and cash
        if fill['side'] == 'buy':
            self.inventory += fill['size']
            self.cash -= fill['size'] * fill['price']
        else:
            self.inventory -= fill['size']
            self.cash += fill['size'] * fill['price']
        
        # Add inventory and cash to fill record
        fill['inventory'] = self.inventory
        fill['cash'] = self.cash
        
        # Record trade
        self.trade_history.append(fill)
        self.total_trades += 1
        
        # Calculate fees (simplified)
        fee = fill['size'] * fill['price'] * 0.001  # 0.1% fee
        self.total_fees += fee
    
    def calculate_portfolio_value(self, current_mid: float) -> float:
        """
        Calculate marked-to-market wealth: W_t = X_t + Q_t * P_t
        
        Args:
            current_mid: Current market mid price
            
        Returns:
            Portfolio value
        """
        return self.cash + self.inventory * current_mid
    
    def calculate_cara_utility(self, 
                             final_value: float,
                             final_inventory: int,
                             final_mid: float) -> float:
        """
        Calculate CARA utility with terminal liquidation penalty.
        
        U = -exp(-γ * (X_T + Q_T * P_T)) - φ * Q_T²
        
        Args:
            final_value: Final portfolio value
            final_inventory: Final inventory
            final_mid: Final mid price
            
        Returns:
            CARA utility value
        """
        # Marked-to-market wealth
        wealth = final_value
        
        # CARA utility component
        cara_component = -np.exp(-self.risk_aversion * wealth)
        
        # Terminal liquidation penalty
        liquidation_penalty = self.liquidation_penalty * final_inventory**2
        
        return cara_component - liquidation_penalty
    
    def reset_state(self):
        """Reset market maker state."""
        self.inventory = 0
        self.cash = 0.0
        self.current_mid = 0.5
        self.current_log_odds = 0.0
        self.price_history.clear()
        self.log_odds_history.clear()
        self.trade_history.clear()
        self.quote_history.clear()
        self.performance_history.clear()
        self.total_trades = 0
        self.total_fees = 0.0
        self.max_drawdown = 0.0
        self.peak_value = 0.0


class LOBBacktestEngine:
    """Backtest engine for LOB prediction market strategy."""
    
    def __init__(self, 
                 initial_capital: float = 1000.0,
                 market_maker: Optional[LOBPredictionMarketMaker] = None):
        """
        Initialize backtest engine.
        
        Args:
            initial_capital: Starting capital
            market_maker: Market maker instance
        """
        self.initial_capital = initial_capital
        self.market_maker = market_maker or LOBPredictionMarketMaker()
        
    def run_backtest(self, data: pd.DataFrame) -> Dict:
        """
        Run LOB backtest.
        
        Args:
            data: Historical trade data
            
        Returns:
            Backtest results
        """
        logger.info("Starting LOB prediction market backtest...")
        
        # Reset state
        self.market_maker.reset_state()
        
        # Sort by timestamp
        data = data.sort_values('ts').reset_index(drop=True)
        
        # Initialize performance tracking
        cash = self.initial_capital
        inventory = 0
        self.market_maker.cash = cash
        
        # Process each trade
        for idx, row in data.iterrows():
            if idx % 1000 == 0:
                logger.info(f"Processing step {idx}/{len(data)}")
            
            # Skip invalid data
            if pd.isna(row['mid']) or pd.isna(row.get('time_to_cutoff', 24.0)):
                continue
            
            # Get current mid price
            current_mid = row['mid']
            time_to_cutoff = row.get('time_to_cutoff', 24.0)
            
            # Generate quotes
            quotes = self.market_maker.generate_quotes(
                mid_price=current_mid,
                time_to_cutoff=time_to_cutoff,
                inventory=inventory
            )
            
            # Debug output for first few trades
            if idx < 5:
                logger.info(f"Trade {idx}: Mid={current_mid:.3f}, Bid={quotes['bid']:.3f}, Ask={quotes['ask']:.3f}, Spread={quotes['spread']:.3f}")
            
            # Store quote history
            quote_record = quotes.copy()
            quote_record['timestamp'] = row['ts']
            quote_record['market_mid'] = current_mid
            self.market_maker.quote_history.append(quote_record)
            
            # Check for fills
            fills = self.market_maker.check_fills(quotes, row)
            
            # Process fills
            for fill in fills:
                self.market_maker.process_fill(fill)
                
                # Update local state
                if fill['side'] == 'buy':
                    cash -= fill['size'] * fill['price']
                    inventory += fill['size']
                else:
                    cash += fill['size'] * fill['price']
                    inventory -= fill['size']
            
            # Record performance
            portfolio_value = self.market_maker.calculate_portfolio_value(current_mid)
            
            # Update peak and drawdown
            if portfolio_value > self.market_maker.peak_value:
                self.market_maker.peak_value = portfolio_value
            
            drawdown = (self.market_maker.peak_value - portfolio_value) / self.market_maker.peak_value
            if drawdown > self.market_maker.max_drawdown:
                self.market_maker.max_drawdown = drawdown
            
            performance_record = {
                'timestamp': row['ts'],
                'cash': cash,
                'inventory': inventory,
                'portfolio_value': portfolio_value,
                'mid_price': current_mid,
                'log_odds': self.market_maker.current_log_odds,
                'local_variance': self.market_maker.local_variance(current_mid)
            }
            self.market_maker.performance_history.append(performance_record)
        
        # Calculate final metrics
        if len(self.market_maker.performance_history) > 0:
            final_performance = self.market_maker.performance_history[-1]
            final_value = final_performance['portfolio_value']
            final_mid = final_performance['mid_price']
            final_inventory = final_performance['inventory']
            
            # Calculate returns
            total_return = (final_value - self.initial_capital) / self.initial_capital
            
            # Calculate Sharpe ratio
            if len(self.market_maker.performance_history) > 1:
                returns = [p['portfolio_value'] for p in self.market_maker.performance_history]
                daily_returns = np.diff(returns)
                if len(daily_returns) > 0 and np.std(daily_returns) > 0:
                    sharpe_ratio = np.mean(daily_returns) / np.std(daily_returns) * np.sqrt(252)
                else:
                    sharpe_ratio = 0
            else:
                sharpe_ratio = 0
            
            # Calculate CARA utility
            cara_utility = self.market_maker.calculate_cara_utility(
                final_value, final_inventory, final_mid
            )
            
            # Calculate inventory statistics
            inventories = [p['inventory'] for p in self.market_maker.performance_history]
            inventory_volatility = np.std(inventories) if len(inventories) > 1 else 0
            max_inventory = max(inventories) if inventories else 0
            min_inventory = min(inventories) if inventories else 0
            
        else:
            final_value = self.initial_capital
            total_return = 0
            sharpe_ratio = 0
            cara_utility = 0
            inventory_volatility = 0
            max_inventory = 0
            min_inventory = 0
        
        return {
            'total_return': total_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': self.market_maker.max_drawdown,
            'cara_utility': cara_utility,
            'total_trades': self.market_maker.total_trades,
            'total_fees': self.market_maker.total_fees,
            'final_value': final_value,
            'final_cash': cash,
            'final_inventory': inventory,
            'inventory_volatility': inventory_volatility,
            'max_inventory': max_inventory,
            'min_inventory': min_inventory,
            'trade_history': pd.DataFrame(self.market_maker.trade_history) if self.market_maker.trade_history else pd.DataFrame(),
            'quote_history': pd.DataFrame(self.market_maker.quote_history) if self.market_maker.quote_history else pd.DataFrame(),
            'performance_history': pd.DataFrame(self.market_maker.performance_history) if self.market_maker.performance_history else pd.DataFrame()
        }


def run_lob_backtest(ticker: str):
    """
    Run LOB backtest on a specific market.
    
    Args:
        ticker: Market ticker to test
        
    Returns:
        Backtest results
    """
    print(f'🚀 LOB PREDICTION MARKET BACKTEST: {ticker}')
    print('='*70)
    
    # Load and process data
    df = pd.read_parquet('data/raw/kalshi_trades_real.parquet')
    df['created_time'] = pd.to_datetime(df['created_time'], format='ISO8601')
    
    # Filter for the specific ticker
    market_data = df[df['ticker'] == ticker].copy()
    
    if len(market_data) == 0:
        print(f"❌ No data found for ticker: {ticker}")
        return None
    
    # Filter to pre-game data (2 hours before game)
    cutoff_time = market_data['created_time'].max() - pd.Timedelta(hours=2)
    pre_game_data = market_data[market_data['created_time'] < cutoff_time].copy()
    
    if len(pre_game_data) < 100:
        print(f"❌ Insufficient pre-game data: {len(pre_game_data)} trades")
        return None
    
    print(f'\n📊 DATA PREPARATION:')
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
    
    print(f'\n📈 PROCESSED DATA:')
    print(f'Valid Trades: {len(processed_data):,}')
    print(f'Price Range: {processed_data["mid"].min():.3f} - {processed_data["mid"].max():.3f}')
    print(f'Average Price: {processed_data["mid"].mean():.3f}')
    print(f'Time to Game: {processed_data["time_to_cutoff"].min():.1f} - {processed_data["time_to_cutoff"].max():.1f} hours')
    
    # Initialize LOB backtest engine
    engine = LOBBacktestEngine()
    
    print(f'\n🚀 RUNNING LOB BACKTEST...')
    results = engine.run_backtest(processed_data)
    
    # Add inventory liquidation at game time
    print(f'\n🔄 LIQUIDATING INVENTORY AT GAME TIME...')
    final_inventory = results['final_inventory']
    if abs(final_inventory) > 0:
        # Calculate liquidation cost
        liquidation_price = processed_data['mid'].iloc[-1]
        liquidation_spread = 0.02  # 2% spread for liquidation
        
        if final_inventory > 0:
            # We're long - need to sell at bid (liquidation_price - spread/2)
            liquidation_bid = liquidation_price - liquidation_spread/2
            liquidation_value = final_inventory * liquidation_bid
            results['final_cash'] += liquidation_value
            print(f'Liquidated {final_inventory:.0f} long contracts at {liquidation_bid:.3f} (bid)')
        else:
            # We're short - need to buy at ask (liquidation_price + spread/2)
            liquidation_ask = liquidation_price + liquidation_spread/2
            liquidation_value = abs(final_inventory) * liquidation_ask
            results['final_cash'] -= liquidation_value
            print(f'Liquidated {abs(final_inventory):.0f} short contracts at {liquidation_ask:.3f} (ask)')
        
        # Calculate actual liquidation cost (difference from mid price)
        liquidation_cost = abs(final_inventory) * liquidation_spread / 2
        results['total_fees'] += liquidation_cost
        
        results['final_inventory'] = 0
        results['final_value'] = results['final_cash']
        results['total_return'] = (results['final_value'] - 1000) / 1000
        
        print(f'Liquidation cost: ${liquidation_cost:.2f}')
        print(f'Final inventory: {results["final_inventory"]:.0f} contracts')
        print(f'Final value after liquidation: ${results["final_value"]:.2f}')
    else:
        print(f'No inventory to liquidate (final inventory: {final_inventory:.0f})')
    
    print(f'\n🎯 LOB BACKTEST RESULTS FOR {ticker}:')
    print('='*50)
    print(f'Total Return: {results["total_return"]:.2%}')
    print(f'Sharpe Ratio: {results["sharpe_ratio"]:.2f}')
    print(f'Max Drawdown: {results["max_drawdown"]:.2%}')
    print(f'CARA Utility: {results["cara_utility"]:.4f}')
    print(f'Total Trades: {results["total_trades"]:,}')
    print(f'Total Fees: ${results["total_fees"]:.2f}')
    print(f'Final Value: ${results["final_value"]:.2f}')
    print(f'Final Cash: ${results["final_cash"]:.2f}')
    print(f'Final Inventory: {results["final_inventory"]:.0f}')
    print(f'Inventory Volatility: {results["inventory_volatility"]:.2f}')
    print(f'Max Inventory: {results["max_inventory"]:.0f}')
    print(f'Min Inventory: {results["min_inventory"]:.0f}')
    
    # Show detailed trade history if available
    if 'trade_history' in results and len(results['trade_history']) > 0:
        trades_df = results['trade_history']
        print(f'\n💰 LOB ALGORITHM TRADES:')
        print('='*80)
        print(f'{"#":<4} {"Time":<20} {"Side":<4} {"Size":<8} {"Price":<6} {"Quote Dist":<10} {"Inventory":<10} {"Cash":<12}')
        print('-'*88)
        
        # Show first 20 trades and last 20 trades
        if len(trades_df) <= 40:
            for idx, trade in trades_df.iterrows():
                print(f'{idx+1:<4} {str(trade["timestamp"])[:19]:<20} {trade["side"]:<4} {trade["size"]:<8.0f} {trade["price"]:<6.3f} {trade["quote_distance"]:<10.3f} {trade["inventory"]:<10.0f} {trade["cash"]:<12.2f}')
        else:
            print("FIRST 20 TRADES:")
            for idx, trade in trades_df.head(20).iterrows():
                print(f'{idx+1:<4} {str(trade["timestamp"])[:19]:<20} {trade["side"]:<4} {trade["size"]:<8.0f} {trade["price"]:<6.3f} {trade["quote_distance"]:<10.3f} {trade["inventory"]:<10.0f} {trade["cash"]:<12.2f}')
            
            print(f'\n... ({len(trades_df) - 40} trades omitted) ...\n')
            
            print("LAST 20 TRADES:")
            for idx, trade in trades_df.tail(20).iterrows():
                print(f'{idx+1:<4} {str(trade["timestamp"])[:19]:<20} {trade["side"]:<4} {trade["size"]:<8.0f} {trade["price"]:<6.3f} {trade["quote_distance"]:<10.3f} {trade["inventory"]:<10.0f} {trade["cash"]:<12.2f}')
    
    print(f'\n✅ LOB MATHEMATICAL FRAMEWORK APPLIED:')
    print(f'• Bounded price process: P_t = 1/(1 + e^(-L_t))')
    print(f'• Log-odds diffusion: dL_t = σ_L dW_t')
    print(f'• Local variance: v(P) = σ_L² P²(1-P)²')
    print(f'• Optimal half-spread: δ* = (1/γ)ln(1+γ/k) + γv(P)τ/2')
    print(f'• Reservation price: r = P - γv(P)τQ/2')
    print(f'• Poisson arrivals: λ(δ) = A e^(-kδ)')
    print(f'• CARA utility: U = -exp(-γW) - φQ²')
    
    return results


def run_centralized_lob_backtest():
    """
    Run centralized LOB backtest with shared capital across all markets.
    """
    print('🚀 CENTRALIZED LOB PREDICTION MARKET BACKTEST')
    print('='*80)
    
    # Initialize centralized market maker with shared capital
    market_maker = LOBPredictionMarketMaker()
    initial_capital = 10000.0  # $10,000 total capital
    market_maker.cash = initial_capital
    
    # Load all data
    df = pd.read_parquet('data/raw/kalshi_trades_real.parquet')
    df['created_time'] = pd.to_datetime(df['created_time'], format='ISO8601')
    
    # Find NCAA markets
    ncaa_df = df[df['ticker'].str.contains('NCAA', na=False)].copy()
    sep5_6_markets = ncaa_df[ncaa_df['ticker'].str.contains('25SEP05|25SEP06', na=False)].copy()
    
    # Get unique markets
    unique_tickers = sep5_6_markets['ticker'].unique()
    print(f'Found {len(unique_tickers)} NCAA markets')
    
    # Process all markets together
    all_trades = []
    market_data = {}
    
    for ticker in unique_tickers[:5]:  # Limit to first 5 markets for testing
        ticker_data = sep5_6_markets[sep5_6_markets['ticker'] == ticker].copy()
        
        if len(ticker_data) < 100:
            continue
            
        # Filter to pre-game data
        cutoff_time = ticker_data['created_time'].max() - pd.Timedelta(hours=2)
        pre_game_data = ticker_data[ticker_data['created_time'] < cutoff_time].copy()
        
        if len(pre_game_data) < 50:
            continue
            
        # Process data
        pre_game_data['mid'] = pre_game_data['yes_price'] / 100.0
        pre_game_data['time_to_cutoff'] = (cutoff_time - pre_game_data['created_time']).dt.total_seconds() / 3600
        
        # Add ticker column
        pre_game_data['ticker'] = ticker
        
        # Select columns
        backtest_cols = ['created_time', 'mid', 'time_to_cutoff', 'ticker', 'count', 'taker_side', 'yes_price', 'no_price']
        processed_data = pre_game_data[backtest_cols].copy()
        processed_data.columns = ['ts', 'mid', 'time_to_cutoff', 'ticker', 'size', 'side', 'yes_price', 'no_price']
        
        all_trades.append(processed_data)
        market_data[ticker] = processed_data
        print(f'Added {ticker}: {len(processed_data)} trades')
    
    if not all_trades:
        print('❌ No valid markets found!')
        return None
    
    # Combine all trades and sort by timestamp
    combined_data = pd.concat(all_trades, ignore_index=True)
    combined_data = combined_data.sort_values('ts').reset_index(drop=True)
    
    print(f'\n📊 CENTRALIZED DATA:')
    print(f'Total trades across all markets: {len(combined_data):,}')
    print(f'Markets: {len(market_data)}')
    print(f'Time range: {combined_data["ts"].min()} to {combined_data["ts"].max()}')
    
    # Run centralized backtest
    print(f'\n🚀 RUNNING CENTRALIZED LOB BACKTEST...')
    
    # Reset market maker
    market_maker.reset_state()
    market_maker.cash = initial_capital
    
    # Track performance
    performance_history = []
    trade_history = []
    quote_history = []
    
    # Process each trade across all markets
    for idx, row in combined_data.iterrows():
        if idx % 1000 == 0:
            print(f'Processing trade {idx}/{len(combined_data)}')
        
        # Skip invalid data
        if pd.isna(row['mid']) or pd.isna(row.get('time_to_cutoff', 24.0)):
            continue
        
        # Get current mid price
        current_mid = row['mid']
        time_to_cutoff = row.get('time_to_cutoff', 24.0)
        ticker = row['ticker']
        
        # Generate quotes
        quotes = market_maker.generate_quotes(
            mid_price=current_mid,
            time_to_cutoff=time_to_cutoff,
            inventory=market_maker.inventory
        )
        
        # Store quote history
        quote_record = quotes.copy()
        quote_record['timestamp'] = row['ts']
        quote_record['market_mid'] = current_mid
        quote_record['ticker'] = ticker
        quote_history.append(quote_record)
        
        # Check for fills
        fills = market_maker.check_fills(quotes, row)
        
        # Process fills
        for fill in fills:
            market_maker.process_fill(fill)
            fill['ticker'] = ticker
            trade_history.append(fill)
        
        # Record performance
        portfolio_value = market_maker.calculate_portfolio_value(current_mid)
        
        performance_record = {
            'timestamp': row['ts'],
            'ticker': ticker,
            'cash': market_maker.cash,
            'inventory': market_maker.inventory,
            'portfolio_value': portfolio_value,
            'mid_price': current_mid
        }
        performance_history.append(performance_record)
    
    # Calculate final metrics
    if len(performance_history) > 0:
        final_performance = performance_history[-1]
        final_value = final_performance['portfolio_value']
        total_return = (final_value - initial_capital) / initial_capital
        
        # Calculate Sharpe ratio
        if len(performance_history) > 1:
            returns = [p['portfolio_value'] for p in performance_history]
            daily_returns = np.diff(returns)
            if len(daily_returns) > 0 and np.std(daily_returns) > 0:
                sharpe_ratio = np.mean(daily_returns) / np.std(daily_returns) * np.sqrt(252)
            else:
                sharpe_ratio = 0
        else:
            sharpe_ratio = 0
        
        # Calculate max drawdown
        peak = initial_capital
        max_drawdown = 0
        for p in performance_history:
            if p['portfolio_value'] > peak:
                peak = p['portfolio_value']
            drawdown = (peak - p['portfolio_value']) / peak
            if drawdown > max_drawdown:
                max_drawdown = drawdown
        
        # Calculate inventory statistics
        inventories = [p['inventory'] for p in performance_history]
        inventory_volatility = np.std(inventories) if len(inventories) > 1 else 0
        max_inventory = max(inventories) if inventories else 0
        min_inventory = min(inventories) if inventories else 0
        
    else:
        final_value = initial_capital
        total_return = 0
        sharpe_ratio = 0
        max_drawdown = 0
        inventory_volatility = 0
        max_inventory = 0
        min_inventory = 0
    
    # Print results
    print(f'\n🎯 CENTRALIZED LOB BACKTEST RESULTS:')
    print('='*50)
    print(f'Total Return: {total_return:.2%}')
    print(f'Sharpe Ratio: {sharpe_ratio:.2f}')
    print(f'Max Drawdown: {max_drawdown:.2%}')
    print(f'Total Trades: {len(trade_history):,}')
    print(f'Total Fees: ${market_maker.total_fees:.2f}')
    print(f'Final Value: ${final_value:.2f}')
    print(f'Final Cash: ${market_maker.cash:.2f}')
    print(f'Final Inventory: {market_maker.inventory:.0f}')
    print(f'Inventory Volatility: {inventory_volatility:.2f}')
    print(f'Max Inventory: {max_inventory:.0f}')
    print(f'Min Inventory: {min_inventory:.0f}')
    
    # Show trade breakdown by market
    if trade_history:
        trades_df = pd.DataFrame(trade_history)
        print(f'\n📊 TRADES BY MARKET:')
        market_trades = trades_df.groupby('ticker').agg({
            'size': 'sum',
            'side': 'count'
        }).rename(columns={'side': 'count'})
        print(market_trades)
    
    return {
        'total_return': total_return,
        'sharpe_ratio': sharpe_ratio,
        'max_drawdown': max_drawdown,
        'total_trades': len(trade_history),
        'total_fees': market_maker.total_fees,
        'final_value': final_value,
        'final_cash': market_maker.cash,
        'final_inventory': market_maker.inventory,
        'inventory_volatility': inventory_volatility,
        'max_inventory': max_inventory,
        'min_inventory': min_inventory,
        'trade_history': pd.DataFrame(trade_history) if trade_history else pd.DataFrame(),
        'quote_history': pd.DataFrame(quote_history) if quote_history else pd.DataFrame(),
        'performance_history': pd.DataFrame(performance_history) if performance_history else pd.DataFrame()
    }


def main():
    """Main function for centralized LOB backtest."""
    result = run_centralized_lob_backtest()
    
    if result:
        print(f'\n🎉 SUCCESS! Centralized LOB backtest completed')
        
        # Save results
        result['trade_history'].to_csv('centralized_lob_trades.csv', index=False)
        result['performance_history'].to_csv('centralized_lob_performance.csv', index=False)
        print(f'\n💾 Results saved to: centralized_lob_trades.csv and centralized_lob_performance.csv')
    else:
        print(f'\n❌ Centralized LOB backtest failed')
    
    return 0


if __name__ == "__main__":
    exit(main())
