# Mathematical Foundation of Prediction Market Market-Making

## Overview

This document provides the mathematical foundation for the prediction market market-making algorithm, based on the Avellaneda-Stoikov framework adapted for binary outcome markets.

## Core Mathematical Model

### 1. Reservation Price Calculation

The reservation price represents the fair value of the asset adjusted for inventory risk:

```
r_t = m_t - (1/2) * γ * σ² * τ * q_t
```

Where:
- `r_t`: Reservation price at time t
- `m_t`: Current market mid price
- `γ` (gamma): Risk aversion parameter (0.002)
- `σ²` (sigma²): Price volatility
- `τ` (tau): Time to market cutoff (in days)
- `q_t`: Current inventory position

**Intuition**: The reservation price is adjusted downward when long inventory (to encourage selling) and upward when short inventory (to encourage buying).

### 2. Half-Spread Calculation

The half-spread determines the distance from the reservation price to the bid/ask quotes:

```
Δ_t = (1/k) + (1/2) * γ * σ² * τ + α * σ
```

Where:
- `Δ_t`: Half-spread at time t
- `k`: Arrival rate decay parameter (0.12)
- `α` (alpha): Volatility enhancement multiplier (0.05)

**Enhanced Version with Momentum**:
```
Δ_t = [(1/k) + (1/2) * γ * σ² * τ + α * σ] * (1 + β * |momentum|)
```

Where:
- `β` (beta): Momentum multiplier factor (0.1)
- `momentum`: Price momentum over lookback window

### 3. Quote Generation

Final bid and ask quotes are generated as:

```
bid_t = r_t - Δ_t
ask_t = r_t + Δ_t
```

### 4. Inventory Skewing

Quotes are further adjusted based on inventory position:

```
skew = λ * (q_t / Q_max) * (ask_t - bid_t) / 2
bid_skewed = bid_t - skew
ask_skewed = ask_t - skew
```

Where:
- `λ` (lambda): Inventory skew factor (0.8)
- `Q_max`: Maximum inventory position (100)

## Volatility Estimation

### Exponentially Weighted Moving Average (EWMA)

Volatility is estimated using EWMA for faster adaptation:

```
σ_t = √(Σ w_i * r_i²)
```

Where:
- `w_i = (1-α)^(n-i) / Σ(1-α)^(n-j)` for j=0 to n-1
- `α`: EWMA decay parameter (0.1)
- `r_i`: Log returns
- `n`: Number of observations

### Bounds and Smoothing

```
σ_t = max(min(σ_t, σ_max), σ_min)
```

Where:
- `σ_min = 0.01` (minimum volatility floor)
- `σ_max = 1.0` (maximum volatility cap)

## Momentum Calculation

### Price Momentum

Momentum is calculated over a rolling window:

```
momentum_t = (P_t - P_{t-k}) / P_{t-k}
```

Where:
- `P_t`: Current price
- `P_{t-k}`: Price k periods ago
- `k`: Lookback window (3 trades)

### Momentum Multiplier

The momentum multiplier adjusts spreads based on trend strength:

```
multiplier_t = 1 + β * |momentum_t|
multiplier_t = max(min(multiplier_t, M_max), M_min)
```

Where:
- `β = 0.1` (momentum sensitivity)
- `M_max = 1.5` (maximum multiplier)
- `M_min = 1.0` (minimum multiplier)

## Risk Management

### Position Limits

Maximum inventory per market:
```
|q_t| ≤ Q_max = 100
```

### Gross Exposure Limit

Total exposure across all markets:
```
Σ |q_i| * P_i ≤ Capital
```

Where:
- `q_i`: Inventory in market i
- `P_i`: Price of market i
- `Capital`: Total available capital

### Adverse Selection Protection

Quotes are cancelled when:
```
|external_move| > threshold (0.03)
OR
σ_t > spike_threshold * σ_normal (1.5x)
```

## Performance Metrics

### Sharpe Ratio

Risk-adjusted return measure:

```
Sharpe = (μ - r_f) / σ
```

Where:
- `μ`: Mean return
- `r_f`: Risk-free rate (0)
- `σ`: Standard deviation of returns

### Maximum Drawdown

Maximum peak-to-trough decline:

```
MDD = max_t [max_{s≤t} V_s - V_t] / max_{s≤t} V_s
```

Where:
- `V_t`: Portfolio value at time t

### Information Ratio

Return per unit of tracking error:

```
IR = (μ_strategy - μ_benchmark) / σ_tracking
```

### Calmar Ratio

Return to maximum drawdown ratio:

```
Calmar = μ / MDD
```

## Time Decay

### Time to Cutoff

Time remaining until market resolution:

```
τ = (T_cutoff - t) / 24
```

Where:
- `T_cutoff`: Market cutoff time
- `t`: Current time
- Division by 24 converts hours to days

### Risk Aversion Scaling

Risk aversion increases as cutoff approaches:

```
γ_effective = γ * (1 + decay_factor * (1 - τ))
```

Where:
- `decay_factor = 2.0`
- `τ`: Time to cutoff (0 to 1)

## Fee Structure

### Transaction Costs

Total cost per round trip:

```
cost = maker_fee + taker_fee + spread_buffer
```

Where:
- `maker_fee = 0.0` (Kalshi)
- `taker_fee = 0.025` (2.5 basis points)
- `spread_buffer = 0.001` (0.1% safety margin)

### Minimum Spread

Ensures profitability after fees:

```
min_spread = cost + buffer
```

## Mathematical Properties

### Convexity

The reservation price function is convex in inventory:

```
∂²r/∂q² = -γ * σ² * τ < 0
```

This ensures that the cost of holding inventory increases quadratically.

### Monotonicity

Reservation price decreases monotonically with inventory:

```
∂r/∂q = -γ * σ² * τ < 0
```

### Spread Properties

1. **Volatility Dependence**: Spreads increase with volatility
2. **Time Dependence**: Spreads increase as cutoff approaches
3. **Inventory Dependence**: Spreads adjust based on position
4. **Momentum Dependence**: Spreads widen during trending markets

## Numerical Implementation

### Discretization

All continuous variables are discretized to market tick size (0.01):

```
price_discrete = round(price / tick_size) * tick_size
```

### Bounds Checking

All prices are bounded to valid range:

```
price = max(min(price, 0.99), 0.01)
```

### Convergence

The algorithm converges when:
1. Inventory approaches zero
2. Spreads stabilize
3. Volatility estimates converge

## Theoretical Justification

### Avellaneda-Stoikov Framework

The model is based on the optimal market-making problem:

```
max E[∫₀ᵀ (S_t dN_t^+ - B_t dN_t^-) dt]
```

Subject to:
- Inventory constraints
- Risk limits
- Market microstructure frictions

### Prediction Market Adaptations

1. **Binary Outcomes**: Prices bounded [0,1]
2. **Time Decay**: Increasing risk near resolution
3. **Event Risk**: High volatility before events
4. **Liquidity Patterns**: Time-varying arrival rates

## References

1. Avellaneda, M., & Stoikov, S. (2008). High-frequency trading in a limit order book.
2. Guéant, O., Lehalle, C. A., & Fernandez-Tapia, J. (2013). Dealing with the inventory risk.
3. Cartea, Á., & Jaimungal, S. (2015). Algorithmic and high-frequency trading.
4. Prediction Markets Literature: Wolfers & Zitzewitz (2004), Berg & Rietz (2003)

---

*This mathematical foundation provides the theoretical basis for the market-making algorithm, ensuring both mathematical rigor and practical applicability to prediction markets.*

