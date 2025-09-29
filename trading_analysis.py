#!/usr/bin/env python3
"""
Trading Analysis Tool

Analyzes the trading timeline to understand:
1. Buy vs Sell patterns
2. Inventory buildup and reduction
3. Liquidation impact
4. Profit/loss by contract type
5. Timeline analysis for inventory management
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

def analyze_trading_timeline(trades_file='fixed_temporal_backtest_trades.csv'):
    """Analyze the trading timeline to understand profit/loss patterns."""
    print("🔍 ANALYZING TRADING TIMELINE")
    print("="*80)
    
    # Load trade data
    try:
        trades_df = pd.read_csv(trades_file)
        print(f"✅ Loaded {len(trades_df)} trades from {trades_file}")
    except FileNotFoundError:
        print(f"❌ Trade file {trades_file} not found!")
        return None
    
    if len(trades_df) == 0:
        print("❌ No trades to analyze!")
        return None
    
    # Convert timestamp
    trades_df['timestamp'] = pd.to_datetime(trades_df['timestamp'])
    trades_df = trades_df.sort_values('timestamp').reset_index(drop=True)
    
    print(f"\n📊 TRADING OVERVIEW:")
    print(f"Time Range: {trades_df['timestamp'].min()} to {trades_df['timestamp'].max()}")
    print(f"Total Trades: {len(trades_df)}")
    print(f"Unique Markets: {trades_df['ticker'].nunique()}")
    print(f"Total Volume: {trades_df['size'].sum():.0f} contracts")
    
    # Analyze by trade type
    print(f"\n💰 TRADE TYPE ANALYSIS:")
    buy_trades = trades_df[trades_df['side'] == 'buy']
    sell_trades = trades_df[trades_df['side'] == 'sell']
    
    print(f"Buy Trades: {len(buy_trades)} ({len(buy_trades)/len(trades_df)*100:.1f}%)")
    print(f"Sell Trades: {len(sell_trades)} ({len(sell_trades)/len(trades_df)*100:.1f}%)")
    print(f"Buy Volume: {buy_trades['size'].sum():.0f} contracts")
    print(f"Sell Volume: {sell_trades['size'].sum():.0f} contracts")
    
    # Analyze inventory patterns
    print(f"\n📈 INVENTORY ANALYSIS:")
    print(f"Max Inventory: {trades_df['inventory'].max():.0f}")
    print(f"Min Inventory: {trades_df['inventory'].min():.0f}")
    print(f"Final Inventory: {trades_df['inventory'].iloc[-1]:.0f}")
    print(f"Inventory Volatility: {trades_df['inventory'].std():.1f}")
    
    # Analyze by market type
    print(f"\n🎯 MARKET TYPE ANALYSIS:")
    market_types = trades_df['ticker'].str.extract(r'(KXNCAA[A-Z]+)')[0].value_counts()
    print("Market Types:")
    for market_type, count in market_types.items():
        print(f"  {market_type}: {count} trades")
    
    # Analyze profit/loss by contract
    print(f"\n💸 PROFIT/LOSS BY CONTRACT:")
    contract_analysis = analyze_contract_pnl(trades_df)
    
    # Analyze timeline patterns
    print(f"\n⏰ TIMELINE ANALYSIS:")
    timeline_analysis = analyze_timeline_patterns(trades_df)
    
    # Analyze inventory reduction opportunities
    print(f"\n🔄 INVENTORY REDUCTION ANALYSIS:")
    reduction_analysis = analyze_inventory_reduction_opportunities(trades_df)
    
    return {
        'trades_df': trades_df,
        'contract_analysis': contract_analysis,
        'timeline_analysis': timeline_analysis,
        'reduction_analysis': reduction_analysis
    }

def analyze_contract_pnl(trades_df):
    """Analyze profit/loss by individual contract."""
    print("="*60)
    
    # Group by ticker and analyze
    contract_stats = []
    
    for ticker in trades_df['ticker'].unique():
        ticker_trades = trades_df[trades_df['ticker'] == ticker].copy()
        
        if len(ticker_trades) == 0:
            continue
        
        # Calculate P&L for this contract
        total_buy_value = 0
        total_sell_value = 0
        total_buy_volume = 0
        total_sell_volume = 0
        
        for _, trade in ticker_trades.iterrows():
            if trade['side'] == 'buy':
                total_buy_value += trade['size'] * trade['price']
                total_buy_volume += trade['size']
            else:  # sell
                total_sell_value += trade['size'] * trade['price']
                total_sell_volume += trade['size']
        
        # Calculate metrics
        net_volume = total_buy_volume - total_sell_volume
        gross_pnl = total_sell_value - total_buy_value
        avg_buy_price = total_buy_value / total_buy_volume if total_buy_volume > 0 else 0
        avg_sell_price = total_sell_value / total_sell_volume if total_sell_volume > 0 else 0
        
        # Final inventory value (if any)
        final_inventory = ticker_trades['inventory'].iloc[-1]
        final_price = ticker_trades['price'].iloc[-1]
        inventory_value = final_inventory * final_price
        
        # Total P&L including inventory
        total_pnl = gross_pnl - inventory_value
        
        contract_stats.append({
            'ticker': ticker,
            'trades': len(ticker_trades),
            'buy_volume': total_buy_volume,
            'sell_volume': total_sell_volume,
            'net_volume': net_volume,
            'final_inventory': final_inventory,
            'avg_buy_price': avg_buy_price,
            'avg_sell_price': avg_sell_price,
            'gross_pnl': gross_pnl,
            'inventory_value': inventory_value,
            'total_pnl': total_pnl,
            'first_trade': ticker_trades['timestamp'].min(),
            'last_trade': ticker_trades['timestamp'].max()
        })
    
    # Convert to DataFrame and sort by total P&L
    contract_df = pd.DataFrame(contract_stats)
    contract_df = contract_df.sort_values('total_pnl')
    
    print(f"{'Ticker':<25} {'Trades':<6} {'Buy Vol':<8} {'Sell Vol':<8} {'Net Vol':<8} {'Final Inv':<9} {'Gross P&L':<10} {'Total P&L':<10}")
    print("-" * 100)
    
    for _, row in contract_df.iterrows():
        print(f"{row['ticker']:<25} {row['trades']:<6} {row['buy_volume']:<8.0f} {row['sell_volume']:<8.0f} {row['net_volume']:<8.0f} {row['final_inventory']:<9.0f} {row['gross_pnl']:<10.2f} {row['total_pnl']:<10.2f}")
    
    # Summary statistics
    print(f"\n📊 CONTRACT P&L SUMMARY:")
    print(f"Profitable Contracts: {len(contract_df[contract_df['total_pnl'] > 0])}")
    print(f"Losing Contracts: {len(contract_df[contract_df['total_pnl'] < 0])}")
    print(f"Total Gross P&L: ${contract_df['gross_pnl'].sum():.2f}")
    print(f"Total Inventory Value: ${contract_df['inventory_value'].sum():.2f}")
    print(f"Total P&L: ${contract_df['total_pnl'].sum():.2f}")
    
    return contract_df

def analyze_timeline_patterns(trades_df):
    """Analyze trading patterns over time."""
    print("="*60)
    
    # Add time-based features
    trades_df['hour'] = trades_df['timestamp'].dt.hour
    trades_df['day'] = trades_df['timestamp'].dt.day
    trades_df['time_since_start'] = (trades_df['timestamp'] - trades_df['timestamp'].min()).dt.total_seconds() / 3600
    
    # Analyze by hour
    hourly_stats = trades_df.groupby('hour').agg({
        'size': ['count', 'sum'],
        'inventory': ['mean', 'std'],
        'total_value': ['mean', 'std']
    }).round(2)
    
    print("HOURLY TRADING PATTERNS:")
    print(f"{'Hour':<4} {'Trades':<6} {'Volume':<8} {'Avg Inv':<8} {'Inv Std':<8} {'Avg Value':<10} {'Value Std':<10}")
    print("-" * 70)
    
    for hour in range(24):
        if hour in hourly_stats.index:
            stats = hourly_stats.loc[hour]
            print(f"{hour:<4} {stats[('size', 'count')]:<6} {stats[('size', 'sum')]:<8.0f} {stats[('inventory', 'mean')]:<8.1f} {stats[('inventory', 'std')]:<8.1f} {stats[('total_value', 'mean')]:<10.2f} {stats[('total_value', 'std')]:<10.2f}")
    
    # Analyze inventory buildup over time
    print(f"\n📈 INVENTORY BUILDUP ANALYSIS:")
    inventory_peaks = []
    current_inventory = 0
    
    for _, trade in trades_df.iterrows():
        if trade['side'] == 'buy':
            current_inventory += trade['size']
        else:
            current_inventory -= trade['size']
        
        inventory_peaks.append({
            'timestamp': trade['timestamp'],
            'inventory': current_inventory,
            'ticker': trade['ticker'],
            'side': trade['side'],
            'size': trade['size']
        })
    
    inventory_df = pd.DataFrame(inventory_peaks)
    max_inventory = inventory_df['inventory'].max()
    max_inventory_time = inventory_df[inventory_df['inventory'] == max_inventory]['timestamp'].iloc[0]
    
    print(f"Peak Inventory: {max_inventory:.0f} contracts at {max_inventory_time}")
    print(f"Inventory at 75% of peak: {max_inventory * 0.75:.0f} contracts")
    print(f"Inventory at 50% of peak: {max_inventory * 0.5:.0f} contracts")
    
    return {
        'hourly_stats': hourly_stats,
        'inventory_df': inventory_df,
        'max_inventory': max_inventory,
        'max_inventory_time': max_inventory_time
    }

def analyze_inventory_reduction_opportunities(trades_df):
    """Analyze opportunities for more aggressive inventory reduction."""
    print("="*60)
    
    # Identify contracts with high final inventory
    final_inventories = trades_df.groupby('ticker')['inventory'].last().sort_values(ascending=False)
    high_inventory_contracts = final_inventories[final_inventories > 0]
    
    print(f"CONTRACTS WITH FINAL INVENTORY:")
    print(f"{'Ticker':<25} {'Final Inventory':<15} {'Total Trades':<12} {'Last Trade Time':<20}")
    print("-" * 80)
    
    for ticker, inventory in high_inventory_contracts.items():
        ticker_trades = trades_df[trades_df['ticker'] == ticker]
        last_trade_time = ticker_trades['timestamp'].max()
        print(f"{ticker:<25} {inventory:<15.0f} {len(ticker_trades):<12} {str(last_trade_time)[:19]}")
    
    # Analyze sell opportunities that were missed
    print(f"\n🔍 MISSED SELL OPPORTUNITIES:")
    missed_sells = []
    
    for ticker in trades_df['ticker'].unique():
        ticker_trades = trades_df[trades_df['ticker'] == ticker].copy()
        
        if len(ticker_trades) < 2:
            continue
        
        # Look for periods where we had inventory but didn't sell
        for i in range(1, len(ticker_trades)):
            prev_trade = ticker_trades.iloc[i-1]
            curr_trade = ticker_trades.iloc[i]
            
            # If we had inventory and price went up, we should have sold
            if (prev_trade['inventory'] > 0 and 
                curr_trade['price'] > prev_trade['price'] and 
                curr_trade['side'] != 'sell'):
                
                missed_sells.append({
                    'ticker': ticker,
                    'timestamp': curr_trade['timestamp'],
                    'inventory': prev_trade['inventory'],
                    'price_change': curr_trade['price'] - prev_trade['price'],
                    'opportunity_value': prev_trade['inventory'] * (curr_trade['price'] - prev_trade['price'])
                })
    
    if missed_sells:
        missed_df = pd.DataFrame(missed_sells)
        print(f"Found {len(missed_df)} missed sell opportunities:")
        print(f"Total missed value: ${missed_df['opportunity_value'].sum():.2f}")
        
        # Show top missed opportunities
        top_missed = missed_df.nlargest(10, 'opportunity_value')
        print(f"\nTop 10 Missed Opportunities:")
        print(f"{'Ticker':<25} {'Time':<20} {'Inventory':<10} {'Price Chg':<10} {'Value':<10}")
        print("-" * 80)
        for _, row in top_missed.iterrows():
            print(f"{row['ticker']:<25} {str(row['timestamp'])[:19]:<20} {row['inventory']:<10.0f} {row['price_change']:<10.3f} {row['opportunity_value']:<10.2f}")
    else:
        print("No obvious missed sell opportunities found.")
    
    # Analyze time-based inventory reduction
    print(f"\n⏰ TIME-BASED INVENTORY REDUCTION ANALYSIS:")
    
    # Group trades by time periods
    trades_df['time_period'] = pd.cut(trades_df['time_since_start'], 
                                    bins=[0, 24, 48, 72, 96, 120, 144], 
                                    labels=['0-24h', '24-48h', '48-72h', '72-96h', '96-120h', '120-144h'])
    
    period_stats = trades_df.groupby('time_period').agg({
        'side': lambda x: (x == 'sell').sum() / len(x) * 100,  # % sell trades
        'inventory': ['mean', 'max'],
        'size': 'sum'
    }).round(2)
    
    print(f"{'Period':<10} {'% Sell Trades':<12} {'Avg Inventory':<15} {'Max Inventory':<15} {'Total Volume':<12}")
    print("-" * 70)
    
    for period in period_stats.index:
        stats = period_stats.loc[period]
        print(f"{period:<10} {stats[('side', '<lambda>')]:<12.1f} {stats[('inventory', 'mean')]:<15.1f} {stats[('inventory', 'max')]:<15.0f} {stats[('size', 'sum')]:<12.0f}")
    
    return {
        'high_inventory_contracts': high_inventory_contracts,
        'missed_sells': missed_df if missed_sells else pd.DataFrame(),
        'period_stats': period_stats
    }

def suggest_inventory_improvements(analysis_results):
    """Suggest improvements for inventory management."""
    print(f"\n💡 INVENTORY MANAGEMENT IMPROVEMENTS:")
    print("="*60)
    
    contract_df = analysis_results['contract_analysis']
    timeline_analysis = analysis_results['timeline_analysis']
    reduction_analysis = analysis_results['reduction_analysis']
    
    # 1. Identify problematic contracts
    losing_contracts = contract_df[contract_df['total_pnl'] < -10]  # Losing more than $10
    high_inventory_contracts = contract_df[contract_df['final_inventory'] > 50]
    
    print(f"1. PROBLEMATIC CONTRACTS:")
    if len(losing_contracts) > 0:
        print(f"   - {len(losing_contracts)} contracts losing >$10 each")
        print(f"   - Total loss: ${losing_contracts['total_pnl'].sum():.2f}")
        print(f"   - Consider: More aggressive inventory reduction for these contracts")
    
    if len(high_inventory_contracts) > 0:
        print(f"   - {len(high_inventory_contracts)} contracts with >50 final inventory")
        print(f"   - Total inventory value: ${high_inventory_contracts['inventory_value'].sum():.2f}")
        print(f"   - Consider: Stricter position limits")
    
    # 2. Time-based improvements
    print(f"\n2. TIME-BASED IMPROVEMENTS:")
    period_stats = reduction_analysis['period_stats']
    
    # Find periods with low sell percentage
    low_sell_periods = period_stats[period_stats[('side', '<lambda>')] < 40]
    if len(low_sell_periods) > 0:
        print(f"   - Periods with <40% sell trades: {list(low_sell_periods.index)}")
        print(f"   - Consider: More aggressive selling in these periods")
    
    # 3. Inventory reduction strategies
    print(f"\n3. INVENTORY REDUCTION STRATEGIES:")
    print(f"   - Implement time decay factor: Increase inventory skew as cutoff approaches")
    print(f"   - Dynamic position limits: Reduce max position as time runs out")
    print(f"   - Price-based triggers: Sell when price moves favorably")
    print(f"   - Volume-based reduction: Sell larger sizes when inventory is high")
    
    # 4. Specific recommendations
    print(f"\n4. SPECIFIC RECOMMENDATIONS:")
    
    # Calculate average time between trades
    trades_df = analysis_results['trades_df']
    time_diffs = trades_df['timestamp'].diff().dt.total_seconds() / 3600
    avg_time_between_trades = time_diffs.mean()
    
    print(f"   - Average time between trades: {avg_time_between_trades:.1f} hours")
    print(f"   - Consider: More frequent quote updates in final 24 hours")
    print(f"   - Consider: Tighter spreads when inventory > 50% of max")
    print(f"   - Consider: Mandatory inventory reduction in final 6 hours")

def main():
    """Main analysis function."""
    print("🚀 TRADING TIMELINE ANALYSIS")
    print("="*80)
    
    # Analyze trading timeline
    analysis_results = analyze_trading_timeline()
    
    if analysis_results is None:
        return 1
    
    # Suggest improvements
    suggest_inventory_improvements(analysis_results)
    
    print(f"\n✅ ANALYSIS COMPLETE!")
    print(f"Use this analysis to improve inventory management strategies.")
    
    return 0

if __name__ == "__main__":
    exit(main())

