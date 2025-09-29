#!/usr/bin/env python3
"""
Performance Analysis and Visualization for Market-Making Algorithm

This script provides comprehensive performance analysis, visualization,
and reporting capabilities for the prediction market market-making system.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Set style for professional plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class PerformanceAnalyzer:
    """Comprehensive performance analysis for market-making algorithm."""
    
    def __init__(self, results_file='ncaa_market_test_results_2hour_cutoff.csv'):
        """Initialize analyzer with results data."""
        self.results_file = results_file
        self.results_df = None
        self.load_results()
    
    def load_results(self):
        """Load backtest results from CSV."""
        try:
            self.results_df = pd.read_csv(self.results_file)
            print(f"✅ Loaded {len(self.results_df)} market results")
        except FileNotFoundError:
            print(f"❌ Results file {self.results_file} not found")
            self.results_df = pd.DataFrame()
    
    def calculate_key_metrics(self):
        """Calculate comprehensive performance metrics."""
        if self.results_df.empty:
            return {}
        
        metrics = {}
        
        # Basic performance metrics
        metrics['total_markets'] = len(self.results_df)
        metrics['profitable_markets'] = len(self.results_df[self.results_df['total_return'] > 0])
        metrics['win_rate'] = metrics['profitable_markets'] / metrics['total_markets']
        
        # Return metrics
        metrics['avg_return'] = self.results_df['total_return'].mean()
        metrics['median_return'] = self.results_df['total_return'].median()
        metrics['best_return'] = self.results_df['total_return'].max()
        metrics['worst_return'] = self.results_df['total_return'].min()
        metrics['return_std'] = self.results_df['total_return'].std()
        
        # Risk metrics
        metrics['avg_sharpe'] = self.results_df['sharpe_ratio'].mean()
        metrics['avg_max_drawdown'] = self.results_df['max_drawdown'].mean()
        metrics['worst_drawdown'] = self.results_df['max_drawdown'].max()
        
        # Trading activity
        metrics['total_trades'] = self.results_df['total_trades'].sum()
        metrics['avg_trades_per_market'] = self.results_df['total_trades'].mean()
        metrics['total_fees'] = self.results_df['total_fees'].sum()
        
        # Risk-adjusted metrics
        if metrics['return_std'] > 0:
            metrics['information_ratio'] = metrics['avg_return'] / metrics['return_std']
        else:
            metrics['information_ratio'] = 0
        
        # Calmar ratio (return / max drawdown)
        if metrics['worst_drawdown'] > 0:
            metrics['calmar_ratio'] = metrics['avg_return'] / metrics['worst_drawdown']
        else:
            metrics['calmar_ratio'] = float('inf')
        
        return metrics
    
    def create_performance_dashboard(self):
        """Create comprehensive performance dashboard."""
        if self.results_df.empty:
            print("❌ No data available for dashboard")
            return
        
        metrics = self.calculate_key_metrics()
        
        # Create figure with subplots
        fig = plt.figure(figsize=(20, 16))
        
        # 1. Performance Summary (Top Left)
        ax1 = plt.subplot(3, 4, 1)
        summary_data = [
            ['Total Markets', f"{metrics['total_markets']}"],
            ['Win Rate', f"{metrics['win_rate']:.1%}"],
            ['Avg Return', f"{metrics['avg_return']:.1%}"],
            ['Avg Sharpe', f"{metrics['avg_sharpe']:.2f}"],
            ['Max Drawdown', f"{metrics['worst_drawdown']:.1%}"],
            ['Total Trades', f"{metrics['total_trades']:,}"]
        ]
        
        ax1.axis('off')
        table = ax1.table(cellText=summary_data, 
                         colLabels=['Metric', 'Value'],
                         cellLoc='center',
                         loc='center',
                         bbox=[0, 0, 1, 1])
        table.auto_set_font_size(False)
        table.set_fontsize(12)
        table.scale(1, 2)
        ax1.set_title('Performance Summary', fontsize=14, fontweight='bold')
        
        # 2. Return Distribution (Top Right)
        ax2 = plt.subplot(3, 4, 2)
        self.results_df['total_return'].hist(bins=20, alpha=0.7, edgecolor='black')
        ax2.axvline(metrics['avg_return'], color='red', linestyle='--', 
                   label=f'Mean: {metrics["avg_return"]:.1%}')
        ax2.axvline(0, color='black', linestyle='-', alpha=0.5, label='Break-even')
        ax2.set_xlabel('Total Return')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Return Distribution')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Sharpe vs Return Scatter (Top Middle)
        ax3 = plt.subplot(3, 4, 3)
        scatter = ax3.scatter(self.results_df['total_return'], 
                             self.results_df['sharpe_ratio'],
                             c=self.results_df['total_trades'],
                             cmap='viridis', alpha=0.7, s=60)
        ax3.set_xlabel('Total Return')
        ax3.set_ylabel('Sharpe Ratio')
        ax3.set_title('Risk vs Return')
        ax3.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax3, label='Trade Count')
        
        # 4. Drawdown Analysis (Top Right)
        ax4 = plt.subplot(3, 4, 4)
        self.results_df['max_drawdown'].hist(bins=15, alpha=0.7, edgecolor='black')
        ax4.axvline(metrics['avg_max_drawdown'], color='red', linestyle='--',
                   label=f'Mean: {metrics["avg_max_drawdown"]:.1%}')
        ax4.set_xlabel('Max Drawdown')
        ax4.set_ylabel('Frequency')
        ax4.set_title('Drawdown Distribution')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # 5. Trading Activity (Middle Left)
        ax5 = plt.subplot(3, 4, 5)
        self.results_df['total_trades'].hist(bins=20, alpha=0.7, edgecolor='black')
        ax5.axvline(metrics['avg_trades_per_market'], color='red', linestyle='--',
                   label=f'Mean: {metrics["avg_trades_per_market"]:.0f}')
        ax5.set_xlabel('Trades per Market')
        ax5.set_ylabel('Frequency')
        ax5.set_title('Trading Activity')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # 6. Return vs Volatility (Middle Middle)
        ax6 = plt.subplot(3, 4, 6)
        if 'market_volatility' in self.results_df.columns:
            scatter = ax6.scatter(self.results_df['market_volatility'], 
                                 self.results_df['total_return'],
                                 c=self.results_df['sharpe_ratio'],
                                 cmap='RdYlGn', alpha=0.7, s=60)
            ax6.set_xlabel('Market Volatility')
            ax6.set_ylabel('Total Return')
            ax6.set_title('Return vs Market Volatility')
            ax6.grid(True, alpha=0.3)
            plt.colorbar(scatter, ax=ax6, label='Sharpe Ratio')
        
        # 7. Cumulative Returns (Middle Right)
        ax7 = plt.subplot(3, 4, 7)
        sorted_returns = np.sort(self.results_df['total_return'])
        cumulative_returns = np.cumsum(sorted_returns)
        ax7.plot(range(len(cumulative_returns)), cumulative_returns, linewidth=2)
        ax7.axhline(0, color='black', linestyle='-', alpha=0.5)
        ax7.set_xlabel('Market Rank')
        ax7.set_ylabel('Cumulative Return')
        ax7.set_title('Cumulative Performance')
        ax7.grid(True, alpha=0.3)
        
        # 8. Top Performers (Bottom Left)
        ax8 = plt.subplot(3, 4, 9)
        top_performers = self.results_df.nlargest(10, 'total_return')
        y_pos = np.arange(len(top_performers))
        bars = ax8.barh(y_pos, top_performers['total_return'], alpha=0.7)
        ax8.set_yticks(y_pos)
        ax8.set_yticklabels([ticker[:15] + '...' if len(ticker) > 15 else ticker 
                            for ticker in top_performers['ticker']], fontsize=8)
        ax8.set_xlabel('Total Return')
        ax8.set_title('Top 10 Performers')
        ax8.grid(True, alpha=0.3)
        
        # 9. Risk-Return Quadrant (Bottom Middle)
        ax9 = plt.subplot(3, 4, 10)
        ax9.scatter(self.results_df['max_drawdown'], self.results_df['total_return'], 
                   alpha=0.7, s=60)
        ax9.axhline(0, color='black', linestyle='-', alpha=0.5)
        ax9.axvline(metrics['avg_max_drawdown'], color='red', linestyle='--', alpha=0.7)
        ax9.set_xlabel('Max Drawdown')
        ax9.set_ylabel('Total Return')
        ax9.set_title('Risk-Return Profile')
        ax9.grid(True, alpha=0.3)
        
        # 10. Performance by Market Characteristics (Bottom Right)
        ax10 = plt.subplot(3, 4, 11)
        if 'market_volatility' in self.results_df.columns:
            # Create volatility bins
            self.results_df['vol_bin'] = pd.cut(self.results_df['market_volatility'], 
                                              bins=3, labels=['Low', 'Medium', 'High'])
            vol_performance = self.results_df.groupby('vol_bin')['total_return'].agg(['mean', 'std', 'count'])
            
            x_pos = np.arange(len(vol_performance))
            bars = ax10.bar(x_pos, vol_performance['mean'], 
                           yerr=vol_performance['std'], 
                           alpha=0.7, capsize=5)
            ax10.set_xticks(x_pos)
            ax10.set_xticklabels(vol_performance.index)
            ax10.set_ylabel('Average Return')
            ax10.set_title('Performance by Volatility')
            ax10.grid(True, alpha=0.3)
        
        # 11. Trading Efficiency (Bottom Far Right)
        ax11 = plt.subplot(3, 4, 12)
        if 'total_fees' in self.results_df.columns:
            # Calculate return per trade
            self.results_df['return_per_trade'] = self.results_df['total_return'] / self.results_df['total_trades'].replace(0, 1)
            self.results_df['return_per_trade'].hist(bins=15, alpha=0.7, edgecolor='black')
            ax11.axvline(self.results_df['return_per_trade'].mean(), color='red', linestyle='--',
                        label=f'Mean: {self.results_df["return_per_trade"].mean():.3f}')
            ax11.set_xlabel('Return per Trade')
            ax11.set_ylabel('Frequency')
            ax11.set_title('Trading Efficiency')
            ax11.legend()
            ax11.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.suptitle('Market-Making Algorithm Performance Dashboard', 
                     fontsize=16, fontweight='bold', y=0.98)
        plt.savefig('performance_dashboard.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return metrics
    
    def generate_resume_summary(self):
        """Generate resume-ready performance summary."""
        metrics = self.calculate_key_metrics()
        
        summary = f"""
QUANTITATIVE TRADING ALGORITHM - PERFORMANCE SUMMARY
====================================================

KEY METRICS:
• Total Markets Traded: {metrics['total_markets']}
• Win Rate: {metrics['win_rate']:.1%}
• Average Return: {metrics['avg_return']:.1%}
• Average Sharpe Ratio: {metrics['avg_sharpe']:.2f}
• Maximum Drawdown: {metrics['worst_drawdown']:.1%}
• Total Trades Executed: {metrics['total_trades']:,}

RISK-ADJUSTED PERFORMANCE:
• Information Ratio: {metrics['information_ratio']:.2f}
• Calmar Ratio: {metrics['calmar_ratio']:.2f}
• Return Volatility: {metrics['return_std']:.1%}

TRADING EFFICIENCY:
• Average Trades per Market: {metrics['avg_trades_per_market']:.1f}
• Total Fees Paid: ${metrics['total_fees']:,.2f}
• Best Single Market Return: {metrics['best_return']:.1%}

ALGORITHM HIGHLIGHTS:
• Implements Avellaneda-Stoikov market-making model
• Dynamic spread calculation with volatility enhancement
• Momentum-based spread adjustment
• Comprehensive risk management (position limits, adverse selection protection)
• 3-hour cutoff before events to avoid high volatility periods

TECHNICAL SKILLS DEMONSTRATED:
• Quantitative Finance: Market-making theory, risk management
• Python: pandas, numpy, scipy for numerical computing
• Data Science: Time series analysis, volatility modeling
• Software Engineering: Object-oriented design, configuration management
• Financial Markets: Prediction markets, binary options, market microstructure
        """
        
        print(summary)
        return summary
    
    def create_risk_analysis(self):
        """Create detailed risk analysis."""
        if self.results_df.empty:
            return
        
        print("\n" + "="*60)
        print("DETAILED RISK ANALYSIS")
        print("="*60)
        
        # Drawdown analysis
        print(f"\nDRAWDOWN ANALYSIS:")
        print(f"• Average Max Drawdown: {self.results_df['max_drawdown'].mean():.2%}")
        print(f"• Worst Single Market Drawdown: {self.results_df['max_drawdown'].max():.2%}")
        print(f"• Markets with >10% Drawdown: {len(self.results_df[self.results_df['max_drawdown'] > 0.10])}")
        print(f"• Markets with >20% Drawdown: {len(self.results_df[self.results_df['max_drawdown'] > 0.20])}")
        
        # Volatility analysis
        if 'market_volatility' in self.results_df.columns:
            print(f"\nVOLATILITY ANALYSIS:")
            print(f"• Average Market Volatility: {self.results_df['market_volatility'].mean():.3f}")
            print(f"• Highest Volatility Market: {self.results_df['market_volatility'].max():.3f}")
            print(f"• Correlation (Return vs Volatility): {self.results_df['total_return'].corr(self.results_df['market_volatility']):.3f}")
        
        # Trading risk
        print(f"\nTRADING RISK:")
        print(f"• Markets with 0 Trades: {len(self.results_df[self.results_df['total_trades'] == 0])}")
        print(f"• Average Trades per Market: {self.results_df['total_trades'].mean():.1f}")
        print(f"• Most Active Market: {self.results_df['total_trades'].max()} trades")
        
        # Performance consistency
        print(f"\nPERFORMANCE CONSISTENCY:")
        print(f"• Standard Deviation of Returns: {self.results_df['total_return'].std():.2%}")
        print(f"• Coefficient of Variation: {self.results_df['total_return'].std() / abs(self.results_df['total_return'].mean()):.2f}")
        
        # Risk-adjusted metrics
        positive_returns = self.results_df[self.results_df['total_return'] > 0]['total_return']
        negative_returns = self.results_df[self.results_df['total_return'] < 0]['total_return']
        
        print(f"\nUPSIDE/DOWNSIDE ANALYSIS:")
        print(f"• Average Positive Return: {positive_returns.mean():.2%}")
        print(f"• Average Negative Return: {negative_returns.mean():.2%}")
        print(f"• Upside/Downside Ratio: {abs(positive_returns.mean() / negative_returns.mean()):.2f}")


def main():
    """Main function to run performance analysis."""
    print("🚀 MARKET-MAKING ALGORITHM PERFORMANCE ANALYSIS")
    print("="*60)
    
    # Initialize analyzer
    analyzer = PerformanceAnalyzer()
    
    if analyzer.results_df.empty:
        print("❌ No results data available. Please run backtest first.")
        return
    
    # Generate comprehensive analysis
    print("\n📊 GENERATING PERFORMANCE DASHBOARD...")
    metrics = analyzer.create_performance_dashboard()
    
    print("\n📈 GENERATING RESUME SUMMARY...")
    analyzer.generate_resume_summary()
    
    print("\n⚠️ GENERATING RISK ANALYSIS...")
    analyzer.create_risk_analysis()
    
    print(f"\n✅ Analysis complete! Dashboard saved as 'performance_dashboard.png'")
    print(f"📁 Results file: {analyzer.results_file}")


if __name__ == "__main__":
    main()

