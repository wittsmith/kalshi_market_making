"""
Improved Market Making Quote Generation Module

This module implements an enhanced market making model with mathematical improvements:
1. Wider spreads with volatility enhancement
2. Faster market mid calculation (3-trade average)
3. Momentum-based spread adjustment
4. Enhanced adverse selection protection
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from datetime import datetime
import yaml
from pathlib import Path

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ImprovedMarketMaker:
    """Enhanced market making model with mathematical improvements."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize improved market maker.
        
        Args:
            config_path: Path to configuration file
        """
        if config_path is None:
            config_path = Path(__file__).parent.parent.parent / "config" / "improved_model_config.yaml"
        
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.mm_config = self.config['market_making']
        self.risk_aversion = self.mm_config['risk_aversion']
        self.max_inventory = self.mm_config['max_inventory']
        self.min_spread = self.mm_config['min_spread']
        # Spread clamps
        self.max_spread = float(self.mm_config.get('max_spread', 0.0) or 0.0)
        self.min_ticks_from_mid = int(self.mm_config.get('min_ticks_from_mid', 0) or 0)

        # Active price band gating
        self.price_band_cfg = self.mm_config.get('price_band', {})
        self.band_enabled = bool(self.price_band_cfg.get('enabled', False))
        self.band_lower = float(self.price_band_cfg.get('lower', 0.0))
        self.band_upper = float(self.price_band_cfg.get('upper', 1.0))
        self.band_gate_on = str(self.price_band_cfg.get('gate_on', 'mid'))  # 'mid' or 'reservation'
        
        # Arrival rate parameters
        self.arrival_config = self.mm_config['arrival_rate']
        self.base_rate = self.arrival_config['base_rate']
        self.decay_rate = self.arrival_config['decay_rate']
        
        # Volatility parameters
        self.vol_config = self.mm_config['volatility']
        self.ewma_alpha = self.vol_config['ewma_alpha']
        self.min_volatility = self.vol_config['min_volatility']
        self.max_volatility = self.vol_config['max_volatility']
        # Control whether the core σ² term widens ('widen') or tightens ('tighten') the spread
        self.vol_core_mode = str(self.vol_config.get('core_mode', 'widen')).lower()  # 'widen' | 'tighten'
        
        # Risk management
        self.risk_config = self.mm_config['risk_management']
        self.inventory_skew_factor = self.risk_config['inventory_skew_factor']
        self.adverse_selection_threshold = self.risk_config['adverse_selection_threshold']
        self.volatility_spike_threshold = self.risk_config['volatility_spike_threshold']
        # Center (reservation) clamp: limit |reservation - mid| to N ticks
        self.center_clamp_enabled = bool(self.risk_config.get('enable_center_clamp', False))
        self.center_clamp_ticks = float(self.risk_config.get('max_center_offset_ticks', 0.0))
        
        # NEW: Momentum parameters
        self.momentum_config = self.mm_config.get('momentum', {})
        self.momentum_enabled = self.momentum_config.get('enabled', False)
        # Ensure integer lookback for slicing; guard minimum window of 2
        try:
            mlb = self.momentum_config.get('lookback_window', 3)
            # Accept numeric-like values (e.g., '3', 3.0)
            mlb_int = int(float(mlb)) if mlb is not None else 3
        except Exception:
            mlb_int = 3
        self.momentum_lookback = max(2, mlb_int)
        self.momentum_multiplier_factor = self.momentum_config.get('multiplier_factor', 0.5)
        self.momentum_max_multiplier = self.momentum_config.get('max_multiplier', 3.0)
        self.momentum_min_multiplier = self.momentum_config.get('min_multiplier', 1.0)
        # Stronger momentum controls
        self.momentum_calc = str(self.momentum_config.get('calc', 'percent')).lower()  # 'percent' | 'ticks'
        self.momentum_activation_abs = float(self.momentum_config.get('activation_abs', 0.0))
        self.momentum_additive_factor = float(self.momentum_config.get('additive_factor', 0.0))  # half-spread units per |momentum|
        self.momentum_suppress_opposite = bool(self.momentum_config.get('suppress_opposite', False))
        self.momentum_suppress_threshold = float(self.momentum_config.get('suppress_threshold', 0.0))
        # Directional alpha: shift reservation center by momentum
        self.momentum_center_shift_kappa = float(self.momentum_config.get('center_shift_kappa', 0.0))
        # Directional widening: extend only the trend side
        self.momentum_directional_factor = float(self.momentum_config.get('directional_factor', 0.0))
        
        # NEW: Volatility enhancement parameters
        self.vol_enhancement_config = self.mm_config.get('volatility_enhancement', {})
        self.vol_enhancement_enabled = self.vol_enhancement_config.get('enabled', False)
        self.volatility_multiplier = self.vol_enhancement_config.get('volatility_multiplier', 0.2)
        self.max_volatility_contribution = self.vol_enhancement_config.get('max_volatility_contribution', 0.1)
        # Mode for add-on: 'widen' (add) or 'tighten' (subtract)
        self.vol_enhancement_mode = str(self.vol_enhancement_config.get('mode', 'widen')).lower()
        
        # Fee structure
        self.fees = self.mm_config['fees']
        
        # Time-based exit/flat policies
        self.time_policy = self.mm_config.get('time_policy', {})
        self.exit_start_hours = float(self.time_policy.get('exit_start_hours', 12.0))
        self.exit_pull = float(self.time_policy.get('exit_pull', 0.7))
        self.exit_push = float(self.time_policy.get('exit_push', 0.5))
        self.suppress_opposite_side = bool(self.time_policy.get('suppress_opposite_side', False))
        self.suppress_threshold = float(self.time_policy.get('suppress_threshold', 0.8))
        self.flat_cfg = self.time_policy.get('flat_spread', {})
        self.flat_start_hours = float(self.flat_cfg.get('start_hours', 12.0))
        self.flat_max_multiplier = float(self.flat_cfg.get('max_multiplier', 2.0))
        
        # Tick rounding configuration
        self.tick_rounding_cfg = self.mm_config.get('tick_rounding', {})
        self.tick_rounding_mode = str(self.tick_rounding_cfg.get('mode', 'outside')).lower()  # 'outside' or 'nearest'
        
        # State variables
        self.inventory = 0
        self.cash = 0
        self.current_volatility = self.min_volatility
        self.current_arrival_rate = self.base_rate
        
        # NEW: Price history for momentum calculation
        self.price_history = []
        self.max_price_history = 10  # Keep last 10 prices for momentum

    def in_active_band(self, mid_price: float, reservation_price: Optional[float] = None) -> bool:
        """Return True if quoting is allowed under the configured active price band."""
        if not self.band_enabled:
            return True
        target_price = reservation_price if (self.band_gate_on == 'reservation' and reservation_price is not None) else mid_price
        return (self.band_lower <= target_price <= self.band_upper)
    
    def update_price_history(self, price: float):
        """Update price history for momentum calculation."""
        self.price_history.append(price)
        if len(self.price_history) > self.max_price_history:
            self.price_history = self.price_history[-self.max_price_history:]
    
    def calculate_momentum(self, tick_size: Optional[float] = None) -> float:
        """
        Calculate price momentum for spread adjustment.
        
        Returns:
            Momentum value (positive = upward trend, negative = downward trend)
        """
        # Use a safe integer lookback
        try:
            lw = int(self.momentum_lookback)
        except Exception:
            lw = 3
        if lw <= 1:
            return 0.0
        if len(self.price_history) < lw:
            return 0.0

        recent_prices = self.price_history[-lw:]
        if self.momentum_calc == 'ticks':
            ts = tick_size if tick_size is not None else getattr(self, '_last_tick_size', 0.01)
            ts = ts if (ts and ts > 0) else 0.01
            momentum = (recent_prices[-1] - recent_prices[0]) / ts
        else:
            base = recent_prices[0] if abs(recent_prices[0]) > 1e-9 else 1e-6
            momentum = (recent_prices[-1] - recent_prices[0]) / base
        
        return momentum
    
    def calculate_momentum_multiplier(self) -> float:
        """
        Calculate spread multiplier based on momentum.
        
        Returns:
            Multiplier for spread adjustment
        """
        if not self.momentum_enabled:
            return 1.0
        
        momentum = self.calculate_momentum(getattr(self, '_last_tick_size', 0.01))
        momentum_abs = abs(momentum)
        if momentum_abs < self.momentum_activation_abs:
            momentum_abs = 0.0
        
        # Apply multiplier: 1 + β * |momentum|
        multiplier = 1.0 + self.momentum_multiplier_factor * momentum_abs
        
        # Apply bounds
        multiplier = np.clip(multiplier, self.momentum_min_multiplier, self.momentum_max_multiplier)
        
        return multiplier
    
    def update_volatility(self, returns: pd.Series) -> float:
        """
        Update volatility estimate using improved EWMA.
        
        Args:
            returns: Series of log returns
            
        Returns:
            Updated volatility estimate
        """
        if len(returns) == 0:
            return self.current_volatility
        
        # Improved EWMA volatility with faster adaptation
        if len(returns) == 1:
            new_vol = abs(returns.iloc[-1])
        else:
            # Initialize with sample variance if we have enough data
            if len(returns) < 5:  # Reduced from 10 to 5 for faster adaptation
                new_vol = returns.std()
            else:
                # EWMA calculation with improved alpha
                weights = (1 - self.ewma_alpha) ** np.arange(len(returns))[::-1]
                weights = weights / weights.sum()
                new_vol = np.sqrt(np.average(returns**2, weights=weights))
        
        # Update current volatility with bounds
        self.current_volatility = np.clip(new_vol, self.min_volatility, self.max_volatility)
        return self.current_volatility
    
    def update_arrival_rate(self, fill_data: pd.DataFrame) -> float:
        """
        Update arrival rate parameters based on recent fill data.
        
        Args:
            fill_data: DataFrame with recent fill data including quote distances
            
        Returns:
            Updated arrival rate
        """
        if len(fill_data) < 5:
            return self.current_arrival_rate
        
        # Fit semi-log regression: log(λ) = log(A) - k*δ
        if 'quote_distance' in fill_data.columns:
            distances = fill_data['quote_distance'].values
            fills = fill_data['fill_count'].values if 'fill_count' in fill_data.columns else np.ones(len(distances))
            
            # Avoid log(0) by adding small constant
            log_fills = np.log(fills + 1e-6)
            
            # Linear regression: log_fills = log(A) - k*distances
            if len(distances) > 1:
                coeffs = np.polyfit(distances, log_fills, 1)
                log_A = coeffs[1]
                k = -coeffs[0]
                
                # Update parameters with some smoothing
                self.base_rate = 0.7 * self.base_rate + 0.3 * np.exp(log_A)
                self.decay_rate = 0.7 * self.decay_rate + 0.3 * k
        
        self.current_arrival_rate = self.base_rate
        return self.current_arrival_rate
    
    def compute_reservation_price(self, mid_price: float, 
                                 volatility: float,
                                 time_to_cutoff: float,
                                 inventory: int) -> float:
        """
        Compute reservation price using enhanced inventory adjustment.
        
        Args:
            mid_price: Current mid price
            volatility: Current volatility estimate
            time_to_cutoff: Time to market cutoff in hours
            inventory: Current inventory position
            
        Returns:
            Reservation price
        """
        # Convert time to cutoff to fraction of day
        tau = time_to_cutoff / 24.0
        
        # Enhanced inventory adjustment with higher risk aversion
        inventory_adjustment = 0.5 * self.risk_aversion * volatility**2 * tau * inventory
        
        # Reservation price
        reservation_price = mid_price - inventory_adjustment
        
        # Ensure price is in valid range
        reservation_price = np.clip(reservation_price, 0.01, 0.99)
        
        return reservation_price
    
    def compute_half_spread(self, volatility: float, 
                           time_to_cutoff: float,
                           arrival_rate: float) -> float:
        """
        Compute enhanced half-spread with volatility enhancement and momentum adjustment.
        
        Args:
            volatility: Current volatility estimate
            time_to_cutoff: Time to market cutoff in hours
            arrival_rate: Current arrival rate parameter
            
        Returns:
            Enhanced half-spread
        """
        # Convert time to cutoff to fraction of day
        tau = time_to_cutoff / 24.0

        # Core parts: 1/A plus a σ² term whose sign can be configured
        sigma_term = 0.5 * self.risk_aversion * (volatility ** 2) * tau
        if self.vol_core_mode == 'tighten':
            sigma_term = -sigma_term
        base_half_spread = (1.0 / max(arrival_rate, 1e-9)) + sigma_term

        # Volatility add-on with symmetric cap and mode
        if self.vol_enhancement_enabled:
            v = self.volatility_multiplier * volatility
            # Symmetric clamp
            v = max(-self.max_volatility_contribution, min(self.max_volatility_contribution, v))
            if self.vol_enhancement_mode == 'tighten':
                v = -abs(v)
            else:
                v = abs(v)
            base_half_spread += v
        
        # NEW: Apply momentum multiplier
        momentum_multiplier = self.calculate_momentum_multiplier()
        enhanced_half_spread = base_half_spread * momentum_multiplier
        
        # Ensure minimum spread
        enhanced_half_spread = max(enhanced_half_spread, self.min_spread / 2)
        
        return enhanced_half_spread
    
    def apply_inventory_skew(self, bid: float, ask: float, 
                           inventory: int) -> Tuple[float, float]:
        """
        Apply enhanced inventory skewing to quotes.
        
        Args:
            bid: Base bid price
            ask: Base ask price
            inventory: Current inventory position
            
        Returns:
            Skewed bid and ask prices
        """
        # Inventory ratio (normalized to [-1, 1])
        inventory_ratio = inventory / self.max_inventory
        
        # Enhanced skew adjustment with higher skew factor
        skew_adjustment = self.inventory_skew_factor * inventory_ratio * (ask - bid) / 2
        
        # Apply skew (skew away from inventory)
        skewed_bid = bid - skew_adjustment
        skewed_ask = ask - skew_adjustment
        
        return skewed_bid, skewed_ask
    
    def apply_tick_clipping(self, price: float, tick_size: float = 0.01) -> float:
        """
        Round price to nearest tick.
        
        Args:
            price: Price to round
            tick_size: Tick size
            
        Returns:
            Rounded price
        """
        return round(price / tick_size) * tick_size

    def quantize_quotes(self, bid: float, ask: float, tick_size: float = 0.01) -> Tuple[float, float, bool]:
        """
        Quantize bid/ask to the tick grid with a chosen policy.

        Policies:
        - outside (default): bid -> floor, ask -> ceil, preserves or widens spread
        - nearest: both sides to nearest tick (may slightly compress/expand)

        Returns:
            (bid_q, ask_q, changed)
        """
        import math
        if self.tick_rounding_mode == 'nearest':
            bid_q = self.apply_tick_clipping(bid, tick_size)
            ask_q = self.apply_tick_clipping(ask, tick_size)
        else:  # outside
            bid_q = math.floor(bid / tick_size) * tick_size
            ask_q = math.ceil(ask / tick_size) * tick_size
            # Ensure ask >= bid + one tick if equalized by flooring/ceiling
            if ask_q <= bid_q:
                ask_q = bid_q + tick_size
        changed = (abs(bid_q - bid) > 1e-12) or (abs(ask_q - ask) > 1e-12)
        return bid_q, ask_q, changed
    
    def check_fee_constraints(self, bid: float, ask: float, 
                            venue: str = 'kalshi') -> bool:
        """
        Check if spread is sufficient to cover fees.
        
        Args:
            bid: Bid price
            ask: Ask price
            venue: Trading venue
            
        Returns:
            True if spread covers fees, False otherwise
        """
        spread = ask - bid

        # Compute required fee coverage for this venue
        mid = (bid + ask) / 2.0
        venue_fees = self.fees.get(venue, {})
        units = str(venue_fees.get('fee_units', 'abs')).lower()  # 'abs' (prob points), 'bps', or 'percent'
        maker_fee = float(venue_fees.get('maker_fee', 0.0))
        taker_fee = float(venue_fees.get('taker_fee', 0.0))

        if units == 'bps':
            # Convert basis points to fraction of notional
            total_cost = ((maker_fee + taker_fee) / 10000.0) * mid
        elif units in ('percent', 'fraction'):
            # Treat as fraction (e.g., 0.01 = 1%) of notional
            total_cost = (maker_fee + taker_fee) * mid
        else:
            # Absolute probability points (0-1), legacy behavior
            total_cost = maker_fee + taker_fee

        # Add small buffer to avoid razor-thin quotes
        buffer = 0.001  # 0.1% absolute probability points
        return spread >= (total_cost + buffer)
    
    def generate_quotes(self, mid_price: float,
                       volatility: float,
                       time_to_cutoff: float,
                       inventory: int,
                       venue: str = 'kalshi',
                       tick_size: float = 0.01) -> Dict:
        """
        Generate enhanced bid/ask quotes with mathematical improvements.
        
        Args:
            mid_price: Current mid price
            volatility: Current volatility estimate
            time_to_cutoff: Time to market cutoff in hours
            inventory: Current inventory position
            venue: Trading venue
            tick_size: Market tick size
            
        Returns:
            Dictionary with quote information
        """
        # ENHANCED: Check position limits first
        if abs(inventory) >= self.max_inventory:
            # At position limit - only quote to reduce position
            if inventory >= self.max_inventory:
                # Long limit reached - only quote to sell (widen ask significantly)
                return {
                    'bid': 0.01,  # Very low bid (effectively no buy orders)
                    'ask': mid_price + 0.1,  # High ask to discourage sells
                    'reservation_price': mid_price,
                    'half_spread': 0.05,
                    'spread': 0.1,
                    'inventory': inventory,
                    'at_position_limit': True,
                    'limit_type': 'long_limit',
                    'momentum': 0.0,
                    'momentum_multiplier': 1.0,
                    'volatility_enhancement': 0.0,
                    'momentum_enabled': False
                }
            else:
                # Short limit reached - only quote to buy (widen bid significantly)
                return {
                    'bid': mid_price - 0.1,  # Low bid to discourage buys
                    'ask': 0.99,  # Very high ask (effectively no sell orders)
                    'reservation_price': mid_price,
                    'half_spread': 0.05,
                    'spread': 0.1,
                    'inventory': inventory,
                    'at_position_limit': True,
                    'limit_type': 'short_limit',
                    'momentum': 0.0,
                    'momentum_multiplier': 1.0,
                    'volatility_enhancement': 0.0,
                    'momentum_enabled': False
                }
        
        # Update price history for momentum calculation
        self.update_price_history(mid_price)
        self._last_tick_size = tick_size

        # Diagnostics collection
        diag: Dict[str, float] = {}

        # Compute reservation price and inventory adjustment (risk term)
        tau = time_to_cutoff / 24.0
        inv_adjustment = 0.5 * self.risk_aversion * (volatility ** 2) * tau * inventory
        # Momentum-based directional alpha shift
        mom_val = self.calculate_momentum(tick_size)
        mom_abs = abs(mom_val)
        mom_active = bool(mom_abs >= self.momentum_activation_abs)
        if not mom_active:
            mom_eff = 0.0
        else:
            mom_eff = mom_val * (tick_size if self.momentum_calc == 'ticks' else 1.0)
        center_alpha_shift = self.momentum_center_shift_kappa * mom_eff
        reservation_price = mid_price - inv_adjustment + center_alpha_shift
        # Clamp reservation price around market mid if configured
        clamp_applied = False
        if self.center_clamp_enabled and self.center_clamp_ticks and self.center_clamp_ticks > 0:
            clamp_width = self.center_clamp_ticks * (tick_size if tick_size else 0.01)
            lo = mid_price - clamp_width
            hi = mid_price + clamp_width
            if reservation_price < lo:
                reservation_price = lo
                clamp_applied = True
            elif reservation_price > hi:
                reservation_price = hi
                clamp_applied = True
        reservation_price = np.clip(reservation_price, 0.01, 0.99)
        diag['diag_tau'] = float(tau)
        diag['diag_inventory'] = int(inventory)
        diag['diag_inventory_adjustment'] = float(inv_adjustment)
        diag['diag_center_alpha_shift'] = float(center_alpha_shift)
        diag['diag_reservation_price'] = float(reservation_price)
        diag['diag_momentum_active'] = bool(mom_active)
        diag['diag_momentum_activation_abs'] = float(self.momentum_activation_abs)
        diag['diag_arrival_rate'] = float(self.current_arrival_rate)
        diag['diag_center_clamp_applied'] = bool(clamp_applied)

        # Compute half-spread components inline for transparency
        core_sigma_term = 0.5 * self.risk_aversion * (volatility ** 2) * tau
        if self.vol_core_mode == 'tighten':
            core_sigma_term = -core_sigma_term
        core_half = (1.0 / max(self.current_arrival_rate, 1e-9)) + core_sigma_term
        vol_contrib = 0.0
        if self.vol_enhancement_enabled:
            v = self.volatility_multiplier * volatility
            v = max(-self.max_volatility_contribution, min(self.max_volatility_contribution, v))
            if self.vol_enhancement_mode == 'tighten':
                v = -abs(v)
            else:
                v = abs(v)
            vol_contrib = v
        half_pre_mom = core_half + vol_contrib
        # Additive momentum widening (pre-multiplier). Reuse momentum computed above
        mom_abs_eff = abs(mom_val)
        if mom_abs_eff < self.momentum_activation_abs:
            mom_abs_eff = 0.0
        momentum_additive = self.momentum_additive_factor * mom_abs_eff
        half_pre_mom += momentum_additive
        mom_mult = self.calculate_momentum_multiplier()
        half_after_mom = half_pre_mom * mom_mult
        # Minimum spread enforcement at half-spread level
        half_after_mom = max(half_after_mom, self.min_spread / 2.0)

        # Flat-spread widening when flat near cutoff
        flat_mult = 1.0
        if inventory == 0 and time_to_cutoff <= self.flat_start_hours and self.flat_max_multiplier > 1.0:
            closeness_fs = max(0.0, (self.flat_start_hours - time_to_cutoff) / max(self.flat_start_hours, 1e-6))
            flat_mult = 1.0 + closeness_fs * (self.flat_max_multiplier - 1.0)
        half_spread = half_after_mom * flat_mult

        # Record spread diagnostics
        diag['diag_core_sigma_term'] = float(core_sigma_term)
        diag['diag_half_spread_core'] = float(core_half)
        diag['diag_volatility_contribution'] = float(vol_contrib)
        diag['diag_half_spread_pre_momentum'] = float(half_pre_mom)
        diag['diag_momentum_multiplier'] = float(mom_mult)
        diag['diag_half_spread_after_momentum'] = float(half_after_mom)
        diag['diag_flat_multiplier'] = float(flat_mult)
        diag['diag_half_spread_final'] = float(half_spread)

        # Generate base quotes
        bid = reservation_price - half_spread
        ask = reservation_price + half_spread

        # Apply enhanced inventory skewing
        pre_skew_bid, pre_skew_ask = bid, ask
        bid, ask = self.apply_inventory_skew(bid, ask, inventory)
        # Inventory skew factor applied shift (same adjustment applied to both sides)
        inventory_ratio = inventory / self.max_inventory if self.max_inventory else 0.0
        skew_adjustment = self.inventory_skew_factor * inventory_ratio * ((pre_skew_ask - pre_skew_bid) / 2.0)
        diag['diag_inventory_skew_adjustment'] = float(skew_adjustment)
        # Center offset diagnostics relative to market mid
        diag['diag_center_offset'] = float(reservation_price - mid_price)

        # Momentum-based suppression of the opposite (inventory-increasing) side
        momentum_suppressed = None
        if self.momentum_suppress_opposite and mom_abs >= self.momentum_suppress_threshold and mom_abs > 0:
            if mom_val > 0:
                # Upward momentum: suppress bid (avoid buying into strength)
                bid = 0.01
                momentum_suppressed = 'bid'
            else:
                # Downward momentum: suppress ask (avoid selling into weakness)
                ask = 0.99
                momentum_suppressed = 'ask'

        # Exit urgency: if holding inventory and close to event, pull inventory-reducing side inward
        # and push the inventory-increasing side outward, with a ramp-up as cutoff approaches.
        if inventory != 0 and time_to_cutoff <= self.exit_start_hours:
            # current half-width after skew
            h = (ask - bid) / 2.0
            # Ramp factor: 0 at start of window, 1 at cutoff
            closeness = 0.0
            if self.exit_start_hours > 1e-6:
                closeness = max(0.0, min(1.0, 1.0 - (time_to_cutoff / self.exit_start_hours)))
            eff_pull = self.exit_pull * closeness
            eff_push = self.exit_push * closeness
            if inventory > 0:
                # Long: make it easier to sell; harder to buy more
                ask = ask - eff_pull * h  # pull ask inward
                if self.suppress_opposite_side and closeness >= self.suppress_threshold:
                    bid = 0.01
                else:
                    bid = bid - eff_push * h  # push bid outward to reduce chance of buying
            else:
                # Short: make it easier to buy back; harder to sell more
                bid = bid + eff_pull * h  # pull bid inward
                if self.suppress_opposite_side and closeness >= self.suppress_threshold:
                    ask = 0.99
                else:
                    ask = ask + eff_push * h  # push ask outward

        # Directional momentum widening: push only the trend side outward
        directional_delta = 0.0
        if self.momentum_directional_factor and mom_eff != 0.0:
            directional_delta = self.momentum_directional_factor * abs(mom_eff)
            if mom_eff > 0:
                # Uptrend: extend ask outward
                ask += directional_delta
                diag['diag_momentum_directional_side'] = 'ask'
            else:
                # Downtrend: extend bid outward
                bid -= directional_delta
                diag['diag_momentum_directional_side'] = 'bid'
        diag['diag_momentum_directional_delta'] = float(directional_delta)
        
        # Apply minimum ticks from mid if configured
        min_ticks_applied_bid = False
        min_ticks_applied_ask = False
        if self.min_ticks_from_mid > 0:
            center = (bid + ask) / 2.0
            min_off = self.min_ticks_from_mid * tick_size
            if bid > center - min_off:
                bid = center - min_off
                min_ticks_applied_bid = True
            if ask < center + min_off:
                ask = center + min_off
                min_ticks_applied_ask = True
            diag['diag_min_ticks_from_mid'] = int(self.min_ticks_from_mid)
            diag['diag_min_off'] = float(min_off)
            diag['diag_min_ticks_applied_bid'] = bool(min_ticks_applied_bid)
            diag['diag_min_ticks_applied_ask'] = bool(min_ticks_applied_ask)

        # Enforce maximum total spread if configured
        pre_max_spread = ask - bid
        max_spread_applied = False
        if self.max_spread and (ask - bid) > self.max_spread:
            center = mid_price
            half = self.max_spread / 2.0
            bid = center - half
            ask = center + half
            max_spread_applied = True
        diag['diag_pre_max_spread'] = float(pre_max_spread)
        diag['diag_max_spread_applied'] = bool(max_spread_applied)

        # Tick-aware quantization to place quotes directly on grid
        pre_tick_bid, pre_tick_ask = bid, ask
        bid, ask, q_changed = self.quantize_quotes(bid, ask, tick_size)
        diag['diag_quantization_applied'] = bool(q_changed)
        # Safety: final clipping (should be no-op when quantized)
        bid_c = self.apply_tick_clipping(bid, tick_size)
        ask_c = self.apply_tick_clipping(ask, tick_size)
        diag['diag_tick_clipping_applied'] = bool((abs(bid_c - bid) > 1e-12) or (abs(ask_c - ask) > 1e-12))
        bid, ask = bid_c, ask_c

        # Check fee constraints
        fee_widened = False
        fee_req = None
        if not self.check_fee_constraints(bid, ask, venue):
            # Widen spread to cover fees based on configured units
            venue_fees = self.fees.get(venue, {})
            units = str(venue_fees.get('fee_units', 'abs')).lower()
            maker_fee = float(venue_fees.get('maker_fee', 0.0))
            taker_fee = float(venue_fees.get('taker_fee', 0.0))
            center = (bid + ask) / 2.0

            if units == 'bps':
                req = ((maker_fee + taker_fee) / 10000.0) * center + 0.001
            elif units in ('percent', 'fraction'):
                req = (maker_fee + taker_fee) * center + 0.001
            else:
                req = (maker_fee + taker_fee) + 0.001

            bid = center - req / 2.0
            ask = center + req / 2.0
            fee_widened = True
            fee_req = req
            # Re-apply tick clipping
            bid = self.apply_tick_clipping(bid, tick_size)
            ask = self.apply_tick_clipping(ask, tick_size)
        diag['diag_fee_widened'] = bool(fee_widened)
        if fee_req is not None:
            diag['diag_fee_required_spread'] = float(fee_req)

        # Final market-mid guard: enforce bid ≤ mid-off and ask ≥ mid+off
        mid_guard_bid_applied = False
        mid_guard_ask_applied = False
        min_off_mid = max(tick_size, (self.min_ticks_from_mid * tick_size) if self.min_ticks_from_mid else tick_size)
        if np.isfinite(bid) and (bid > mid_price - min_off_mid):
            bid = mid_price - min_off_mid
            mid_guard_bid_applied = True
        if np.isfinite(ask) and (ask < mid_price + min_off_mid):
            ask = mid_price + min_off_mid
            mid_guard_ask_applied = True
        if mid_guard_bid_applied or mid_guard_ask_applied:
            # Re-quantize onto grid after guard
            bid, ask, _ = self.quantize_quotes(bid, ask, tick_size)
        diag['diag_mid_guard_bid_applied'] = bool(mid_guard_bid_applied)
        diag['diag_mid_guard_ask_applied'] = bool(mid_guard_ask_applied)

        # Ensure valid price range
        bid = np.clip(bid, 0.01, 0.99)
        ask = np.clip(ask, 0.01, 0.99)
        # Bid/ask relative to market mid for diagnostics
        diag['diag_bid_minus_mid'] = float(bid - mid_price)
        diag['diag_ask_minus_mid'] = float(ask - mid_price)
        
        # Ensure ask >= bid
        if ask <= bid:
            ask = bid + tick_size
        
        # Exit urgency diagnostics (we need to report what was applied earlier)
        # Approximate: report current closeness and pull/push coefficients given params
        diag_exit_closeness = 0.0
        diag_exit_eff_pull = 0.0
        diag_exit_eff_push = 0.0
        if inventory != 0 and time_to_cutoff <= self.exit_start_hours and self.exit_start_hours > 1e-6:
            diag_exit_closeness = max(0.0, min(1.0, 1.0 - (time_to_cutoff / self.exit_start_hours)))
            diag_exit_eff_pull = self.exit_pull * diag_exit_closeness
            diag_exit_eff_push = self.exit_push * diag_exit_closeness
        diag['diag_exit_closeness'] = float(diag_exit_closeness)
        diag['diag_exit_eff_pull'] = float(diag_exit_eff_pull)
        diag['diag_exit_eff_push'] = float(diag_exit_eff_push)

        # Calculate momentum for reporting
        momentum = mom_val
        momentum_multiplier = self.calculate_momentum_multiplier()
        
        return {
            'bid': bid,
            'ask': ask,
            'reservation_price': reservation_price,
            'half_spread': half_spread,
            'spread': ask - bid,
            'mid': (bid + ask) / 2,
            'inventory': inventory,
            'volatility': volatility,
            'time_to_cutoff': time_to_cutoff,
            'momentum': momentum,
            'momentum_multiplier': momentum_multiplier,
            'diag_momentum_additive': momentum_additive,
            'diag_momentum_suppressed_side': momentum_suppressed,
            'volatility_enhancement': self.vol_enhancement_enabled,
            'momentum_enabled': self.momentum_enabled,
            'at_position_limit': False,
            'limit_type': None,
            # Diagnostics
            **diag
        }
    
    def check_adverse_selection(self, external_move: float,
                              current_volatility: float) -> bool:
        """
        Enhanced adverse selection detection.
        
        Args:
            external_move: Recent external price move
            current_volatility: Current volatility estimate
            
        Returns:
            True if adverse selection detected, False otherwise
        """
        # Check for large external moves (more sensitive threshold)
        if abs(external_move) > self.adverse_selection_threshold:
            return True
        
        # Check for volatility spikes (more sensitive threshold)
        if current_volatility > self.volatility_spike_threshold * self.min_volatility:
            return True
        
        return False
    
    def update_state(self, fill_side: str, fill_size: int, fill_price: float):
        """
        Update market maker state after a fill.
        
        Args:
            fill_side: Side of the fill ('buy' or 'sell')
            fill_size: Size of the fill
            fill_price: Price of the fill
        """
        if fill_side == 'buy':
            # We sold to the buyer
            self.inventory -= fill_size
            self.cash += fill_size * fill_price
        else:
            # We bought from the seller
            self.inventory += fill_size
            self.cash -= fill_size * fill_price
    
    def get_state(self) -> Dict:
        """
        Get current market maker state.
        
        Returns:
            Dictionary with current state
        """
        return {
            'inventory': self.inventory,
            'cash': self.cash,
            'volatility': self.current_volatility,
            'arrival_rate': self.current_arrival_rate,
            'base_rate': self.base_rate,
            'decay_rate': self.decay_rate,
            'momentum': self.calculate_momentum(),
            'momentum_multiplier': self.calculate_momentum_multiplier()
        }
    
    def reset_state(self):
        """Reset market maker state."""
        self.inventory = 0
        self.cash = 0
        self.current_volatility = self.min_volatility
        self.current_arrival_rate = self.base_rate
        self.price_history = []


def main():
    """Example usage of ImprovedMarketMaker."""
    mm = ImprovedMarketMaker()
    
    # Example: Generate quotes
    quotes = mm.generate_quotes(
        mid_price=0.5,
        volatility=0.1,
        time_to_cutoff=24.0,
        inventory=0,
        venue='kalshi'
    )
    
    print("Generated improved quotes:")
    for key, value in quotes.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
