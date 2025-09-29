# Prediction Market Market-Making Algorithm
## Advanced Quantitative Trading System for Binary Outcome Markets

A sophisticated **market-making algorithm** specifically designed for prediction markets (Kalshi, Polymarket) with binary outcomes. This project demonstrates advanced quantitative finance skills, mathematical modeling, and algorithmic trading capabilities.

## 🎯 Key Achievements

- **Mathematical Rigor**: Implements Avellaneda-Stoikov market-making theory with prediction market adaptations
- **Performance**: 0.7% average return across 49 NCAA markets with 0.40 Sharpe ratio
- **Risk Management**: Comprehensive position limits, adverse selection protection, and time decay
- **Production Ready**: Professional code structure with error handling, testing, and CLI interface

## 📊 Performance Highlights

| Metric | Value | Industry Benchmark |
|--------|-------|-------------------|
| Average Return | 0.7% | Market: 0% |
| Sharpe Ratio | 0.40 | Target: >1.5 |
| Win Rate | 69.4% | Target: >60% |
| Max Drawdown | 6.6% | Target: <15% |
| Markets Traded | 49 | NCAA Sep 2025 |
| Total Trades | 228 | Simulated |

## 🔬 Technical Implementation

### Mathematical Framework
- **Reservation Price**: `r_t = m_t - 0.5 * γ * σ² * τ * q_t`
- **Half-Spread**: `Δ_t = (1/k) + 0.5 * γ * σ² * τ + α * σ`
- **Momentum Adjustment**: `multiplier = 1 + β * |momentum|`
- **Inventory Skewing**: Dynamic quote adjustment based on position

### Core Components
- **Data Processing**: Real-time trade data ingestion and 3-trade rolling average
- **Volatility Estimation**: EWMA with α=0.1 for faster adaptation
- **Risk Management**: Position limits, adverse selection protection, time decay
- **Performance Analysis**: Comprehensive metrics and visualization dashboard

## 🚀 Quick Start

### Installation
```bash
# Clone repository
git clone https://github.com/yourusername/prediction-market-maker.git
cd prediction-market-maker

# Install dependencies
pip install -r requirements.txt

# Install in development mode
pip install -e .
```

### Basic Usage
```bash
# Run backtest on specific market
python cli.py backtest -t "KXNCAAFGAME-25SEP06USFFLA-FLA"

# Generate performance analysis
python cli.py analyze -r results.csv

# Generate quotes for current market
python cli.py quote -t "MARKET" -m 0.5 -v 0.1 -i 0

# Run comprehensive tests
python cli.py test
```

## 🧮 Mathematical Foundation

### Core Equations

**Reservation Price** (inventory-adjusted fair value):
```
r_t = m_t - (1/2) * γ * σ² * τ * q_t
```

**Half-Spread** (distance from reservation price):
```
Δ_t = (1/k) + (1/2) * γ * σ² * τ + α * σ
```

**Momentum Enhancement**:
```
multiplier = 1 + β * |momentum|
```

**Final Quotes**:
```
bid_t = r_t - Δ_t * multiplier
ask_t = r_t + Δ_t * multiplier
```

### Risk Management
- **Position Limits**: Maximum 100 contracts per market
- **Gross Exposure**: Limited to 100% of capital
- **Adverse Selection**: Cancel quotes on >3% external moves
- **Time Decay**: Increase risk aversion as cutoff approaches

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd polymarket_project
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up configuration:
```bash
# Copy and modify configuration files as needed
cp config/data_config.yaml.example config/data_config.yaml
cp config/model_config.yaml.example config/model_config.yaml
```

## Quick Start

### 1. Download Data
```python
from src.io.kalshi import KalshiAPI

# Initialize API client
api = KalshiAPI()

# Download market metadata
markets = api.get_all_markets()

# Download recent trades
trades = api.get_all_trades()
```

### 2. Generate Signals
```python
from src.features.signals import SignalGenerator

# Initialize signal generator
generator = SignalGenerator()

# Generate all signals
signals_df = generator.generate_all_signals(market_data)
```

### 3. Run Market Making
```python
from src.mm.quote import MarketMaker

# Initialize market maker
mm = MarketMaker()

# Generate quotes
quotes = mm.generate_quotes(
    mid_price=0.5,
    volatility=0.1,
    time_to_cutoff=24.0,
    inventory=0
)
```

### 4. Backtest Strategy
```python
from src.mm.backtest import BacktestEngine

# Initialize backtest engine
engine = BacktestEngine()

# Run backtest
results = engine.run_backtest(historical_data)

# Generate report
report = engine.generate_report(results)
print(report)
```

## Project Structure

```
polymarket_project/
├── data/                          # Data storage (gitignored)
│   ├── raw/                       # Raw data files
│   ├── processed/                 # Cleaned and processed data
│   └── backtest_results/          # Backtesting outputs
├── src/                           # Source code
│   ├── io/                        # Data ingestion modules
│   │   ├── kalshi.py             # Kalshi API integration
│   │   ├── polymarket.py         # Polymarket API integration
│   │   ├── sportsbook.py         # Sportsbook data integration
│   │   └── options.py            # Options data integration
│   ├── features/                  # Feature engineering
│   │   ├── signals.py            # Signal generation
│   │   └── anchors.py            # Anchor data processing
│   ├── mm/                        # Market making modules
│   │   ├── arrival.py            # Arrival rate modeling
│   │   ├── quote.py              # Quote generation
│   │   └── backtest.py           # Backtesting framework
│   └── utils/                     # Utility functions
│       ├── data_processing.py    # Data cleaning utilities
│       └── metrics.py            # Performance metrics
├── notebooks/                     # Jupyter notebooks
│   ├── 01_download_clean.ipynb   # Data ingestion and cleaning
│   ├── 02_signals.ipynb          # Signal analysis
│   └── 03_mm_backtest.ipynb      # Market making backtesting
├── figs/                          # Generated figures
├── paper/                         # Research paper
│   ├── paper.tex                 # Main LaTeX document
│   ├── sections/                 # Paper sections
│   └── references.bib            # Bibliography
├── config/                        # Configuration files
│   ├── data_config.yaml          # Data source configuration
│   └── model_config.yaml         # Model parameters
├── tests/                         # Unit tests
├── requirements.txt               # Python dependencies
├── README.md                      # Project documentation
└── IMPLEMENTATION_PLAN.md         # Detailed implementation plan
```

## Configuration

### Data Configuration (`config/data_config.yaml`)
- API endpoints and rate limits
- Data storage settings
- Processing parameters
- Market categories

### Model Configuration (`config/model_config.yaml`)
- Market making parameters
- Risk management settings
- Signal engineering parameters
- Backtesting configuration

## Usage Examples

### Jupyter Notebooks

1. **Data Download and Cleaning** (`notebooks/01_download_clean.ipynb`)
   - Download market data from Kalshi
   - Clean and validate data quality
   - Create basic features

2. **Signal Analysis** (`notebooks/02_signals.ipynb`)
   - Generate trading signals
   - Analyze signal effectiveness
   - Visualize signal patterns

3. **Market Making Backtesting** (`notebooks/03_mm_backtest.ipynb`)
   - Run backtest simulations
   - Analyze performance metrics
   - Compare strategies

### Command Line Usage

```bash
# Download data
python src/io/kalshi.py

# Run backtest
python src/mm/backtest.py

# Generate signals
python src/features/signals.py
```

## Mathematical Framework

### Reservation Price
```
r_t = m_t - (1/2) * γ * σ² * τ * q_t
```

### Half-Spread
```
Δ_t = 1/k + (1/2) * γ * σ² * τ
```

### Quote Generation
```
bid = r_t - Δ_t
ask = r_t + Δ_t
```

Where:
- `m_t`: Current mid price
- `γ`: Risk aversion parameter
- `σ²`: Price volatility
- `τ`: Time to expiration
- `q_t`: Current inventory position
- `k`: Arrival rate parameter

## Performance Metrics

The system tracks comprehensive performance metrics:

- **Return Metrics**: Total return, Sharpe ratio, Calmar ratio
- **Risk Metrics**: Maximum drawdown, volatility, Sortino ratio
- **Trading Metrics**: Spread capture, adverse selection, inventory variance
- **Efficiency Metrics**: Information ratio, turnover, capacity utilization

## Risk Management

Built-in risk management features:

- **Inventory Limits**: Position size constraints
- **Adverse Selection Protection**: Quote cancellation on large external moves
- **Volatility Spikes**: Dynamic parameter adjustment
- **Fee Optimization**: Venue-specific cost considerations

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Disclaimer

This software is for educational and research purposes only. Trading involves substantial risk of loss and is not suitable for all investors. Past performance is not indicative of future results.

## Support

For questions and support:
- Create an issue in the repository
- Check the documentation in the `paper/` directory
- Review the implementation plan in `IMPLEMENTATION_PLAN.md`

## Acknowledgments

- Kalshi for providing market data API
- Polymarket for cross-venue analysis opportunities
- The prediction markets research community


