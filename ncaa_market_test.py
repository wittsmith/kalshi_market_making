#!/usr/bin/env python3
"""
NCAA Market Test - Improved Algorithm

This script tests the improved market making algorithm specifically on all NCAA markets
to validate performance across college football markets.
"""

import sys
import os
import pandas as pd
import numpy as np
from datetime import datetime
import logging
from collections import defaultdict

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from improved_backtest import improved_backtest
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def find_ncaa_markets():
    """Find all NCAA markets in the dataset."""
    print("🔍 Finding all NCAA markets in dataset...")
    
    # Load trades data
    df = pd.read_parquet('data/raw/kalshi_trades_real.parquet')
    df['created_time'] = pd.to_datetime(df['created_time'], format='ISO8601')
    
    print(f"Total trades loaded: {len(df):,}")
    
    # Filter for NCAA markets from September 5th or 6th, 2025
    ncaa_df = df[df['ticker'].str.contains('NCAA', na=False)].copy()
    
    # Further filter for games on Sep 5th or 6th
    sep5_6_markets = ncaa_df[ncaa_df['ticker'].str.contains('25SEP05|25SEP06', na=False)].copy()
    ncaa_df = sep5_6_markets
    
    print(f"NCAA trades: {len(ncaa_df):,}")
    
    # Get unique NCAA tickers with basic stats
    ncaa_markets = []
    unique_tickers = ncaa_df['ticker'].unique()
    
    print(f"Total unique NCAA markets: {len(unique_tickers):,}")
    
    for ticker in unique_tickers:
        ticker_data = ncaa_df[ncaa_df['ticker'] == ticker].copy()
        
        if len(ticker_data) < 100:  # Skip markets with too few trades
            continue
        
        # Calculate average price first to check if it's in our trading range (focus 45–55¢)
        avg_price = ticker_data['yes_price'].mean() / 100.0
        if avg_price < 0.45 or avg_price > 0.55:  # Skip markets outside focus band
            continue
        
        # Calculate basic characteristics
        stats = {
            'ticker': ticker,
            'total_trades': len(ticker_data),
            'date_range_days': (ticker_data['created_time'].max() - ticker_data['created_time'].min()).days,
            'avg_price': avg_price,  # Use the already calculated avg_price
            'price_std': ticker_data['yes_price'].std() / 100.0,
            'price_range': (ticker_data['yes_price'].max() - ticker_data['yes_price'].min()) / 100.0,
            'avg_trade_size': ticker_data['count'].mean(),
            'total_volume': ticker_data['count'].sum(),
            'first_trade': ticker_data['created_time'].min(),
            'last_trade': ticker_data['created_time'].max()
        }
        
        # Calculate activity metrics
        stats['trades_per_day'] = stats['total_trades'] / max(stats['date_range_days'], 1)
        stats['volume_per_day'] = stats['total_volume'] / max(stats['date_range_days'], 1)
        
        ncaa_markets.append(stats)
    
    ncaa_markets_df = pd.DataFrame(ncaa_markets)
    
    print(f"NCAA markets with sufficient data: {len(ncaa_markets_df)}")
    
    if len(ncaa_markets_df) > 0:
        print(f"NCAA market characteristics:")
        print(f"  Average trades per market: {ncaa_markets_df['total_trades'].mean():.0f}")
        print(f"  Average price volatility: {ncaa_markets_df['price_std'].mean():.3f}")
        print(f"  Average price level: {ncaa_markets_df['avg_price'].mean():.3f}")
        print(f"  Date range: {ncaa_markets_df['first_trade'].min()} to {ncaa_markets_df['last_trade'].max()}")
    
    return ncaa_markets_df


def run_ncaa_backtest_with_cutoff(ticker):
    """Run NCAA backtest with 2-hour cutoff before game."""
    print(f'🎯 NCAA BACKTEST WITH 2-HOUR CUTOFF: {ticker}')
    print('='*70)
    
    # Load and process data
    df = pd.read_parquet('data/raw/kalshi_trades_real.parquet')
    df['created_time'] = pd.to_datetime(df['created_time'], format='ISO8601')
    
    # Filter for the specific ticker
    market_data = df[df['ticker'] == ticker].copy()
    
    if len(market_data) == 0:
        print(f"❌ No data found for ticker: {ticker}")
        return None
    
    # NCAA games typically start around 7-8 PM ET, so set cutoff 2 hours before
    # Assume game starts at 8 PM ET = 1 AM UTC next day
    game_start_time = market_data['created_time'].max() - pd.Timedelta(hours=1)  # 1 hour before last trade
    safe_cutoff_time = game_start_time - pd.Timedelta(hours=2)  # 2 hours before game
    
    # Filter to only pre-cutoff data
    pre_cutoff_data = market_data[market_data['created_time'] < safe_cutoff_time].copy()
    
    print(f'\n📊 DATA FILTERING:')
    print(f'Total trades: {len(market_data):,}')
    print(f'Pre-cutoff trades: {len(pre_cutoff_data):,}')
    print(f'Post-cutoff trades: {len(market_data) - len(pre_cutoff_data):,}')
    print(f'Pre-cutoff percentage: {len(pre_cutoff_data)/len(market_data)*100:.1f}%')
    
    if len(pre_cutoff_data) < 50:
        print(f"❌ Insufficient pre-cutoff data: {len(pre_cutoff_data)} trades")
        return None
    
    print(f'\n⏰ SAFE TRADING TIME RANGE:')
    print(f'From: {pre_cutoff_data["created_time"].min()}')
    print(f'To: {pre_cutoff_data["created_time"].max()}')
    print(f'Duration: {(pre_cutoff_data["created_time"].max() - pre_cutoff_data["created_time"].min()).days} days')
    print(f'Safe cutoff: {safe_cutoff_time}')
    print(f'Game start: {game_start_time}')
    
    # Process the data for backtesting
    pre_cutoff_data['mid'] = pre_cutoff_data['yes_price'] / 100.0
    pre_cutoff_data['time_to_cutoff'] = (safe_cutoff_time - pre_cutoff_data['created_time']).dt.total_seconds() / 3600
    
    # Select columns needed for backtesting
    backtest_cols = ['created_time', 'mid', 'time_to_cutoff', 'ticker', 'count', 'taker_side', 'yes_price', 'no_price']
    processed_data = pre_cutoff_data[backtest_cols].copy()
    processed_data.columns = ['ts', 'mid', 'time_to_cutoff', 'ticker', 'size', 'side', 'yes_price', 'no_price']
    processed_data = processed_data.sort_values('ts').reset_index(drop=True)
    
    print(f'\n📈 PROCESSED SAFE DATA:')
    print(f'Valid Trades: {len(processed_data):,}')
    print(f'Price Range: {processed_data["mid"].min():.3f} - {processed_data["mid"].max():.3f}')
    print(f'Average Price: {processed_data["mid"].mean():.3f}')
    print(f'Time to Cutoff: {processed_data["time_to_cutoff"].min():.1f} - {processed_data["time_to_cutoff"].max():.1f} hours')
    
    # Initialize improved backtest engine
    from improved_backtest import ImprovedBacktestEngine
    engine = ImprovedBacktestEngine()
    
    print(f'\n🚀 RUNNING NCAA BACKTEST WITH 2-HOUR CUTOFF...')
    results = engine.run_backtest(processed_data)
    
    # Add inventory liquidation at safe cutoff time
    print(f'\n🔄 LIQUIDATING INVENTORY AT SAFE CUTOFF TIME...')
    final_inventory = results['final_inventory']
    if abs(final_inventory) > 0:
        # Calculate liquidation cost
        liquidation_price = processed_data['mid'].iloc[-1]
        liquidation_spread = 0.02  # 2% spread for liquidation
        liquidation_cost = abs(final_inventory) * liquidation_spread
        
        if final_inventory > 0:
            liquidation_value = final_inventory * liquidation_price
            results['final_cash'] += liquidation_value
            results['total_fees'] += liquidation_cost
            print(f'Liquidated {final_inventory:.0f} long contracts at {liquidation_price:.3f}')
        else:
            liquidation_value = abs(final_inventory) * liquidation_price
            results['final_cash'] -= liquidation_value
            results['total_fees'] += liquidation_cost
            print(f'Liquidated {abs(final_inventory):.0f} short contracts at {liquidation_price:.3f}')
        
        results['final_inventory'] = 0
        results['final_value'] = results['final_cash']
        results['total_return'] = (results['final_value'] - 1000) / 1000
        
        print(f'Liquidation cost: ${liquidation_cost:.2f}')
        print(f'Final inventory: {results["final_inventory"]:.0f} contracts')
        print(f'Final value after liquidation: ${results["final_value"]:.2f}')
    else:
        print(f'No inventory to liquidate (final inventory: {final_inventory:.0f})')
    
    print(f'\n🎯 NCAA BACKTEST RESULTS FOR {ticker} (2-HOUR CUTOFF):')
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
    print(f'Position Limit Hits: {results.get("position_limit_hits", 0)}')
    print(f'Trade Size Limits: {results.get("trade_size_limits", 0)}')
    if results.get('band_active_ratio') is not None:
        print(f'Band Active Ratio (45–55¢): {results["band_active_ratio"]:.2%}')
    
    # Show detailed trade history if available
    if 'trade_history' in results and len(results['trade_history']) > 0:
        trades_df = results['trade_history']
        print(f'\n💰 YOUR ALGORITHM\'S ACTUAL TRADES:')
        print('='*80)
        print(f'{"#":<4} {"Time":<20} {"Side":<4} {"Size":<8} {"Price":<6} {"Quote Dist":<10} {"Inventory":<10} {"Cash":<12} {"Limited":<8}')
        print('-'*88)
        
        # Show first 20 trades and last 20 trades
        if len(trades_df) <= 40:
            # Show all trades if 40 or fewer
            for idx, trade in trades_df.iterrows():
                limited = "YES" if trade.get("size_limited", False) else "NO"
                print(f'{idx+1:<4} {str(trade["timestamp"])[:19]:<20} {trade["side"]:<4} {trade["size"]:<8.0f} {trade["price"]:<6.3f} {trade["quote_distance"]:<10.3f} {trade["inventory"]:<10.0f} {trade["cash"]:<12.2f} {limited:<8}')
        else:
            # Show first 20 trades
            print("FIRST 20 TRADES:")
            for idx, trade in trades_df.head(20).iterrows():
                limited = "YES" if trade.get("size_limited", False) else "NO"
                print(f'{idx+1:<4} {str(trade["timestamp"])[:19]:<20} {trade["side"]:<4} {trade["size"]:<8.0f} {trade["price"]:<6.3f} {trade["quote_distance"]:<10.3f} {trade["inventory"]:<10.0f} {trade["cash"]:<12.2f} {limited:<8}')
            
            print(f'\n... ({len(trades_df) - 40} trades omitted) ...\n')
            
            # Show last 20 trades
            print("LAST 20 TRADES:")
            for idx, trade in trades_df.tail(20).iterrows():
                limited = "YES" if trade.get("size_limited", False) else "NO"
                print(f'{idx+1:<4} {str(trade["timestamp"])[:19]:<20} {trade["side"]:<4} {trade["size"]:<8.0f} {trade["price"]:<6.3f} {trade["quote_distance"]:<10.3f} {trade["inventory"]:<10.0f} {trade["cash"]:<12.2f} {limited:<8}')
        
        # Trade summary
        print(f'\n📊 TRADE SUMMARY:')
        print('='*50)
        buy_trades = trades_df[trades_df["side"] == "buy"]
        sell_trades = trades_df[trades_df["side"] == "sell"]
        
        print(f'Total Algorithm Trades: {len(trades_df):,}')
        print(f'Buy Trades: {len(buy_trades):,} ({len(buy_trades)/len(trades_df)*100:.1f}%)')
        print(f'Sell Trades: {len(sell_trades):,} ({len(sell_trades)/len(trades_df)*100:.1f}%)')
        print(f'Average Trade Size: {trades_df["size"].mean():.1f} contracts')
        print(f'Average Trade Price: {trades_df["price"].mean():.3f}')
        print(f'Price Range: {trades_df["price"].min():.3f} - {trades_df["price"].max():.3f}')
        print(f'Average Quote Distance: {trades_df["quote_distance"].mean():.3f}')
        print(f'Final Inventory: {trades_df["inventory"].iloc[-1]:.0f} contracts')
        print(f'Final Cash: ${trades_df["cash"].iloc[-1]:.2f}')
        
        # Show quote history if available
        if 'quote_history' in results and len(results['quote_history']) > 0:
            quotes_df = results['quote_history']
            print(f'\n📈 QUOTE HISTORY (First 10):')
            print('='*80)
            print(f'{"#":<4} {"Time":<20} {"Bid":<6} {"Ask":<6} {"Spread":<7} {"Mid":<6} {"Inv":<5} {"Res":<6}')
            print('-'*80)
            
            sample_quotes = quotes_df.head(10)
            for idx, quote in sample_quotes.iterrows():
                print(f'{idx+1:<4} {str(quote["timestamp"])[:19]:<20} {quote["bid"]:<6.3f} {quote["ask"]:<6.3f} {quote["spread"]:<7.3f} {quote["market_mid"]:<6.3f} {quote["inventory"]:<5.0f} {quote["reservation_price"]:<6.3f}')
    else:
        print(f'\n❌ No trade history available for {ticker}')
    
    print(f'\n✅ SAFE TRADING CUTOFF APPLIED:')
    print(f'• No trading within 2 hours of game start')
    print(f'• Avoided high volatility final hours')
    print(f'• Reduced adverse selection risk')
    print(f'• Safe inventory liquidation at cutoff')
    
    return results


def run_ncaa_backtests(ncaa_markets_df):
    """Run backtests on all NCAA markets with 2-hour cutoff."""
    print(f"\n🚀 Running NCAA market backtests with 2-HOUR CUTOFF on {len(ncaa_markets_df)} markets...")
    
    results = []
    failed_markets = []
    
    for i, (idx, market) in enumerate(ncaa_markets_df.iterrows(), 1):
        ticker = market['ticker']
        print(f"\n{'='*80}")
        print(f"Testing {i}/{len(ncaa_markets_df)}: {ticker}")
        print(f"Trades: {market['total_trades']:,}, Volatility: {market['price_std']:.3f}, Price: {market['avg_price']:.3f}")
        print(f"{'='*80}")
        
        try:
            # Run NCAA backtest with 2-hour cutoff
            result = run_ncaa_backtest_with_cutoff(ticker)
            
            if result:
                # Add ticker and market info to result
                result['ticker'] = ticker
                result['market_trades'] = market['total_trades']
                result['market_volatility'] = market['price_std']
                result['market_avg_price'] = market['avg_price']
                result['market_volume'] = market['total_volume']
                results.append(result)
                print(f"✅ SUCCESS: {ticker} - Return: {result['total_return']:.2%}, Trades: {result['total_trades']}")
                
                # Ask if user wants to see detailed trades
                if result['total_trades'] > 0:
                    response = True
                    if response in ['y', 'yes']:
                        print(f"\n💰 DETAILED TRADES FOR {ticker}:")
                        print('='*80)
                        if 'trade_history' in result and len(result['trade_history']) > 0:
                            trades_df = result['trade_history']
                            print(f'{"#":<4} {"Time":<20} {"Side":<4} {"Size":<8} {"Price":<6} {"Quote Dist":<10} {"Inventory":<10} {"Cash":<12} {"Limited":<8}')
                            print('-'*88)
                            
                            # Show all trades if 50 or fewer, otherwise show first 25 and last 25
                            if len(trades_df) <= 50:
                                for idx, trade in trades_df.iterrows():
                                    limited = "YES" if trade.get("size_limited", False) else "NO"
                                    print(f'{idx+1:<4} {str(trade["timestamp"])[:19]:<20} {trade["side"]:<4} {trade["size"]:<8.0f} {trade["price"]:<6.3f} {trade["quote_distance"]:<10.3f} {trade["inventory"]:<10.0f} {trade["cash"]:<12.2f} {limited:<8}')
                            else:
                                print("FIRST 25 TRADES:")
                                for idx, trade in trades_df.head(25).iterrows():
                                    limited = "YES" if trade.get("size_limited", False) else "NO"
                                    print(f'{idx+1:<4} {str(trade["timestamp"])[:19]:<20} {trade["side"]:<4} {trade["size"]:<8.0f} {trade["price"]:<6.3f} {trade["quote_distance"]:<10.3f} {trade["inventory"]:<10.0f} {trade["cash"]:<12.2f} {limited:<8}')
                                
                                print(f'\n... ({len(trades_df) - 50} trades omitted) ...\n')
                                
                                print("LAST 25 TRADES:")
                                for idx, trade in trades_df.tail(25).iterrows():
                                    limited = "YES" if trade.get("size_limited", False) else "NO"
                                    print(f'{idx+1:<4} {str(trade["timestamp"])[:19]:<20} {trade["side"]:<4} {trade["size"]:<8.0f} {trade["price"]:<6.3f} {trade["quote_distance"]:<10.3f} {trade["inventory"]:<10.0f} {trade["cash"]:<12.2f} {limited:<8}')
                        else:
                            print("❌ No trade history available")
                        input(f'\nPress Enter to continue to next market...')
            else:
                print(f"❌ FAILED: {ticker} - No result")
                failed_markets.append(ticker)
                
        except Exception as e:
            print(f"❌ ERROR: {ticker} - {str(e)}")
            logger.error(f"Error testing {ticker}: {str(e)}")
            failed_markets.append(ticker)
    
    print(f"\n📊 NCAA BACKTEST SUMMARY (2-HOUR CUTOFF):")
    print(f"Successful: {len(results)}")
    print(f"Failed: {len(failed_markets)}")
    if failed_markets:
        print(f"Failed markets: {failed_markets}")
    
    return results


def analyze_ncaa_results(results):
    """Analyze and summarize the NCAA backtest results."""
    print(f"\n📊 NCAA MARKET ALGORITHM RESULTS ANALYSIS")
    print(f"{'='*80}")
    
    if not results:
        print("❌ No results to analyze!")
        return
    
    # Convert to DataFrame for analysis
    results_df = pd.DataFrame(results)
    
    print(f"NCAA markets tested: {len(results_df)}")
    print(f"Successful backtests: {len(results_df)}")
    
    # Performance metrics
    print(f"\n📈 PERFORMANCE SUMMARY:")
    print(f"Average Return: {results_df['total_return'].mean():.2%}")
    print(f"Median Return: {results_df['total_return'].median():.2%}")
    print(f"Best Return: {results_df['total_return'].max():.2%}")
    print(f"Worst Return: {results_df['total_return'].min():.2%}")
    print(f"Standard Deviation: {results_df['total_return'].std():.2%}")
    
    # Profitability analysis
    profitable = results_df[results_df['total_return'] > 0]
    break_even = results_df[results_df['total_return'] == 0]
    losing = results_df[results_df['total_return'] < 0]
    
    print(f"\n💰 PROFITABILITY BREAKDOWN:")
    print(f"Profitable markets: {len(profitable)} ({len(profitable)/len(results_df)*100:.1f}%)")
    print(f"Break-even markets: {len(break_even)} ({len(break_even)/len(results_df)*100:.1f}%)")
    print(f"Losing markets: {len(losing)} ({len(losing)/len(results_df)*100:.1f}%)")
    
    # Trading activity analysis
    print(f"\n💹 TRADING ACTIVITY:")
    print(f"Average trades per market: {results_df['total_trades'].mean():.1f}")
    print(f"Median trades per market: {results_df['total_trades'].median():.1f}")
    print(f"Total trades across all NCAA markets: {results_df['total_trades'].sum():,}")
    print(f"Markets with 0 trades: {len(results_df[results_df['total_trades'] == 0])}")
    print(f"Markets with >10 trades: {len(results_df[results_df['total_trades'] > 10])}")
    print(f"Markets with >50 trades: {len(results_df[results_df['total_trades'] > 50])}")
    
    # Risk metrics
    print(f"\n⚠️ RISK METRICS:")
    print(f"Average Sharpe Ratio: {results_df['sharpe_ratio'].mean():.2f}")
    print(f"Average Max Drawdown: {results_df['max_drawdown'].mean():.2%}")
    print(f"Average Inventory Volatility: {results_df['inventory_volatility'].mean():.1f}")
    
    # Top performers
    print(f"\n🏆 TOP 15 NCAA PERFORMERS:")
    top_performers = results_df.nlargest(15, 'total_return')
    for idx, row in top_performers.iterrows():
        print(f"  {row['ticker']}: {row['total_return']:.2%} return, {row['total_trades']} trades, Vol: {row['market_volatility']:.3f}")
    
    # Worst performers
    print(f"\n📉 WORST 10 NCAA PERFORMERS:")
    worst_performers = results_df.nsmallest(10, 'total_return')
    for idx, row in worst_performers.iterrows():
        print(f"  {row['ticker']}: {row['total_return']:.2%} return, {row['total_trades']} trades, Vol: {row['market_volatility']:.3f}")
    
    # Market characteristics analysis
    print(f"\n📊 MARKET CHARACTERISTICS ANALYSIS:")
    
    # By volatility
    low_vol = results_df[results_df['market_volatility'] <= 0.05]
    medium_vol = results_df[(results_df['market_volatility'] > 0.05) & (results_df['market_volatility'] <= 0.15)]
    high_vol = results_df[results_df['market_volatility'] > 0.15]
    
    print(f"Low Volatility (≤5%): {len(low_vol)} markets, {low_vol['total_return'].mean():.2%} avg return")
    print(f"Medium Volatility (5-15%): {len(medium_vol)} markets, {medium_vol['total_return'].mean():.2%} avg return")
    print(f"High Volatility (>15%): {len(high_vol)} markets, {high_vol['total_return'].mean():.2%} avg return")
    
    # By price level
    low_price = results_df[results_df['market_avg_price'] <= 0.3]
    medium_price = results_df[(results_df['market_avg_price'] > 0.3) & (results_df['market_avg_price'] <= 0.7)]
    high_price = results_df[results_df['market_avg_price'] > 0.7]
    
    print(f"Low Price (≤30%): {len(low_price)} markets, {low_price['total_return'].mean():.2%} avg return")
    print(f"Medium Price (30-70%): {len(medium_price)} markets, {medium_price['total_return'].mean():.2%} avg return")
    print(f"High Price (>70%): {len(high_price)} markets, {high_price['total_return'].mean():.2%} avg return")
    
    # By trading activity
    low_activity = results_df[results_df['market_trades'] <= 1000]
    medium_activity = results_df[(results_df['market_trades'] > 1000) & (results_df['market_trades'] <= 5000)]
    high_activity = results_df[results_df['market_trades'] > 5000]
    
    print(f"Low Activity (≤1K trades): {len(low_activity)} markets, {low_activity['total_return'].mean():.2%} avg return")
    print(f"Medium Activity (1K-5K trades): {len(medium_activity)} markets, {medium_activity['total_return'].mean():.2%} avg return")
    print(f"High Activity (>5K trades): {len(high_activity)} markets, {high_activity['total_return'].mean():.2%} avg return")
    
    # Correlation analysis
    print(f"\n📈 CORRELATION ANALYSIS:")
    correlations = results_df[['total_return', 'total_trades', 'market_volatility', 'market_avg_price', 'market_trades']].corr()
    print(f"Return vs Algorithm Trades: {correlations.loc['total_return', 'total_trades']:.3f}")
    print(f"Return vs Market Volatility: {correlations.loc['total_return', 'market_volatility']:.3f}")
    print(f"Return vs Market Price: {correlations.loc['total_return', 'market_avg_price']:.3f}")
    print(f"Return vs Market Activity: {correlations.loc['total_return', 'market_trades']:.3f}")
    
    # Save detailed results
    results_df.to_csv('ncaa_market_test_results_2hour_cutoff.csv', index=False)
    print(f"\n💾 Detailed results saved to: ncaa_market_test_results_2hour_cutoff.csv")
    
    return results_df


def main():
    """Main function for NCAA market testing."""
    print("🚀 NCAA MARKET TEST - IMPROVED ALGORITHM")
    print("="*80)
    
    # Find all NCAA markets
    ncaa_markets_df = find_ncaa_markets()
    
    if len(ncaa_markets_df) == 0:
        print("❌ No NCAA markets found!")
        return 1
    
    # Run backtests on all NCAA markets
    results = run_ncaa_backtests(ncaa_markets_df)
    
    if not results:
        print("❌ No successful NCAA backtests!")
        return 1
    
    # Analyze results
    results_df = analyze_ncaa_results(results)
    
    print(f"\n🎉 NCAA MARKET TEST COMPLETED!")
    print(f"✅ Improved algorithm successfully tested on {len(results)} NCAA markets with 2-HOUR CUTOFF")
    print(f"✅ Results saved to ncaa_market_test_results_2hour_cutoff.csv")
    
    return 0


if __name__ == "__main__":
    exit(main())
