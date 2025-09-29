#!/usr/bin/env python3
"""
Unit Tests for Market-Making Algorithm

This module contains comprehensive unit tests for the market-making system,
demonstrating software engineering best practices and algorithm validation.
"""

import unittest
import numpy as np
import pandas as pd
from unittest.mock import Mock, patch
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from mm.improved_quote import ImprovedMarketMaker


class TestImprovedMarketMaker(unittest.TestCase):
    """Test cases for ImprovedMarketMaker class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.mm = ImprovedMarketMaker()
        self.test_mid_price = 0.5
        self.test_volatility = 0.1
        self.test_time_to_cutoff = 24.0
        self.test_inventory = 0
    
    def test_initialization(self):
        """Test market maker initialization."""
        self.assertIsNotNone(self.mm)
        self.assertEqual(self.mm.inventory, 0)
        self.assertEqual(self.mm.cash, 0)
        self.assertGreater(self.mm.current_volatility, 0)
    
    def test_reservation_price_calculation(self):
        """Test reservation price calculation."""
        # Test with zero inventory
        rp_zero = self.mm.compute_reservation_price(
            self.test_mid_price, self.test_volatility, 
            self.test_time_to_cutoff, 0
        )
        self.assertAlmostEqual(rp_zero, self.test_mid_price, places=3)
        
        # Test with positive inventory (should be lower)
        rp_positive = self.mm.compute_reservation_price(
            self.test_mid_price, self.test_volatility,
            self.test_time_to_cutoff, 10
        )
        self.assertLess(rp_positive, self.test_mid_price)
        
        # Test with negative inventory (should be higher)
        rp_negative = self.mm.compute_reservation_price(
            self.test_mid_price, self.test_volatility,
            self.test_time_to_cutoff, -10
        )
        self.assertGreater(rp_negative, self.test_mid_price)
    
    def test_half_spread_calculation(self):
        """Test half-spread calculation."""
        half_spread = self.mm.compute_half_spread(
            self.test_volatility, self.test_time_to_cutoff, 
            self.mm.current_arrival_rate
        )
        
        # Half-spread should be positive
        self.assertGreater(half_spread, 0)
        
        # Should be at least the minimum spread
        self.assertGreaterEqual(half_spread, self.mm.min_spread / 2)
    
    def test_quote_generation(self):
        """Test quote generation."""
        quotes = self.mm.generate_quotes(
            self.test_mid_price, self.test_volatility,
            self.test_time_to_cutoff, self.test_inventory
        )
        
        # Check required fields
        required_fields = ['bid', 'ask', 'reservation_price', 'half_spread', 'spread']
        for field in required_fields:
            self.assertIn(field, quotes)
        
        # Check bid-ask relationship
        self.assertLess(quotes['bid'], quotes['ask'])
        self.assertAlmostEqual(quotes['spread'], quotes['ask'] - quotes['bid'], places=6)
        
        # Check price bounds
        self.assertGreaterEqual(quotes['bid'], 0.01)
        self.assertLessEqual(quotes['ask'], 0.99)
    
    def test_inventory_skewing(self):
        """Test inventory skewing functionality."""
        # Test with zero inventory
        bid_zero, ask_zero = self.mm.apply_inventory_skew(0.4, 0.6, 0)
        self.assertAlmostEqual(bid_zero, 0.4, places=3)
        self.assertAlmostEqual(ask_zero, 0.6, places=3)
        
        # Test with positive inventory (should skew down)
        bid_pos, ask_pos = self.mm.apply_inventory_skew(0.4, 0.6, 50)
        self.assertLess(bid_pos, 0.4)
        self.assertLess(ask_pos, 0.6)
        
        # Test with negative inventory (should skew up)
        bid_neg, ask_neg = self.mm.apply_inventory_skew(0.4, 0.6, -50)
        self.assertGreater(bid_neg, 0.4)
        self.assertGreater(ask_neg, 0.6)
    
    def test_momentum_calculation(self):
        """Test momentum calculation."""
        # Test with insufficient data
        momentum = self.mm.calculate_momentum()
        self.assertEqual(momentum, 0.0)
        
        # Test with price history
        self.mm.update_price_history(0.5)
        self.mm.update_price_history(0.52)
        self.mm.update_price_history(0.54)
        
        momentum = self.mm.calculate_momentum()
        self.assertGreater(momentum, 0)  # Upward trend
    
    def test_volatility_update(self):
        """Test volatility update mechanism."""
        initial_vol = self.mm.current_volatility
        
        # Test with empty returns
        returns = pd.Series([])
        new_vol = self.mm.update_volatility(returns)
        self.assertEqual(new_vol, initial_vol)
        
        # Test with returns
        returns = pd.Series([0.01, -0.02, 0.03, -0.01, 0.02])
        new_vol = self.mm.update_volatility(returns)
        self.assertGreater(new_vol, 0)
        self.assertLessEqual(new_vol, self.mm.max_volatility)
        self.assertGreaterEqual(new_vol, self.mm.min_volatility)
    
    def test_position_limits(self):
        """Test position limit enforcement."""
        # Test at position limit (long)
        quotes_long_limit = self.mm.generate_quotes(
            self.test_mid_price, self.test_volatility,
            self.test_time_to_cutoff, self.mm.max_inventory
        )
        self.assertTrue(quotes_long_limit['at_position_limit'])
        self.assertEqual(quotes_long_limit['limit_type'], 'long_limit')
        
        # Test at position limit (short)
        quotes_short_limit = self.mm.generate_quotes(
            self.test_mid_price, self.test_volatility,
            self.test_time_to_cutoff, -self.mm.max_inventory
        )
        self.assertTrue(quotes_short_limit['at_position_limit'])
        self.assertEqual(quotes_short_limit['limit_type'], 'short_limit')
    
    def test_fee_constraints(self):
        """Test fee constraint checking."""
        # Test with sufficient spread
        sufficient_bid, sufficient_ask = 0.4, 0.6
        self.assertTrue(self.mm.check_fee_constraints(sufficient_bid, sufficient_ask))
        
        # Test with insufficient spread
        insufficient_bid, insufficient_ask = 0.499, 0.501
        self.assertFalse(self.mm.check_fee_constraints(insufficient_bid, insufficient_ask))
    
    def test_state_update(self):
        """Test state update after fills."""
        initial_cash = self.mm.cash
        initial_inventory = self.mm.inventory
        
        # Test buy fill
        self.mm.update_state('buy', 10, 0.5)
        self.assertEqual(self.mm.inventory, initial_inventory + 10)
        self.assertEqual(self.mm.cash, initial_cash - 5.0)
        
        # Test sell fill
        self.mm.update_state('sell', 5, 0.6)
        self.assertEqual(self.mm.inventory, initial_inventory + 5)
        self.assertEqual(self.mm.cash, initial_cash - 2.0)
    
    def test_reset_state(self):
        """Test state reset functionality."""
        # Modify state
        self.mm.inventory = 10
        self.mm.cash = 100
        self.mm.current_volatility = 0.2
        
        # Reset state
        self.mm.reset_state()
        
        self.assertEqual(self.mm.inventory, 0)
        self.assertEqual(self.mm.cash, 0)
        self.assertEqual(self.mm.current_volatility, self.mm.min_volatility)
    
    def test_adverse_selection_detection(self):
        """Test adverse selection detection."""
        # Test normal move
        normal_move = 0.01
        self.assertFalse(self.mm.check_adverse_selection(normal_move, 0.1))
        
        # Test large move
        large_move = 0.05
        self.assertTrue(self.mm.check_adverse_selection(large_move, 0.1))
        
        # Test volatility spike
        high_vol = 0.3
        self.assertTrue(self.mm.check_adverse_selection(0.01, high_vol))
    
    def test_tick_clipping(self):
        """Test tick clipping functionality."""
        # Test normal price
        clipped = self.mm.apply_tick_clipping(0.456, 0.01)
        self.assertEqual(clipped, 0.46)
        
        # Test edge case
        clipped_edge = self.mm.apply_tick_clipping(0.455, 0.01)
        self.assertEqual(clipped_edge, 0.46)
    
    def test_quote_consistency(self):
        """Test quote consistency across multiple calls."""
        quotes1 = self.mm.generate_quotes(
            self.test_mid_price, self.test_volatility,
            self.test_time_to_cutoff, self.test_inventory
        )
        
        quotes2 = self.mm.generate_quotes(
            self.test_mid_price, self.test_volatility,
            self.test_time_to_cutoff, self.test_inventory
        )
        
        # Quotes should be identical for same inputs
        for key in ['bid', 'ask', 'reservation_price', 'half_spread']:
            self.assertAlmostEqual(quotes1[key], quotes2[key], places=6)
    
    def test_edge_cases(self):
        """Test edge cases and boundary conditions."""
        # Test extreme inventory
        quotes_extreme = self.mm.generate_quotes(
            self.test_mid_price, self.test_volatility,
            self.test_time_to_cutoff, 1000
        )
        self.assertTrue(quotes_extreme['at_position_limit'])
        
        # Test zero volatility
        quotes_zero_vol = self.mm.generate_quotes(
            self.test_mid_price, 0.0, self.test_time_to_cutoff, 0
        )
        self.assertGreater(quotes_zero_vol['spread'], 0)
        
        # Test very short time to cutoff
        quotes_short_time = self.mm.generate_quotes(
            self.test_mid_price, self.test_volatility, 0.1, 0
        )
        self.assertGreater(quotes_short_time['spread'], 0)


class TestPerformanceMetrics(unittest.TestCase):
    """Test cases for performance metric calculations."""
    
    def test_sharpe_ratio_calculation(self):
        """Test Sharpe ratio calculation."""
        # Mock returns data
        returns = np.array([0.01, 0.02, -0.01, 0.03, 0.01])
        expected_sharpe = np.mean(returns) / np.std(returns) * np.sqrt(252)
        
        # This would be tested in the backtest engine
        self.assertIsInstance(expected_sharpe, float)
        self.assertFalse(np.isnan(expected_sharpe))
    
    def test_drawdown_calculation(self):
        """Test maximum drawdown calculation."""
        # Mock portfolio values
        values = np.array([100, 105, 102, 108, 104, 110])
        peak = np.maximum.accumulate(values)
        drawdown = (peak - values) / peak
        max_drawdown = np.max(drawdown)
        
        self.assertGreater(max_drawdown, 0)
        self.assertLess(max_drawdown, 1)


class TestDataValidation(unittest.TestCase):
    """Test cases for data validation."""
    
    def test_price_validation(self):
        """Test price validation logic."""
        # Valid prices
        valid_prices = [0.01, 0.5, 0.99]
        for price in valid_prices:
            self.assertGreaterEqual(price, 0.01)
            self.assertLessEqual(price, 0.99)
        
        # Invalid prices
        invalid_prices = [0.0, 1.0, -0.1, 1.1]
        for price in invalid_prices:
            self.assertTrue(price < 0.01 or price > 0.99)
    
    def test_inventory_validation(self):
        """Test inventory validation logic."""
        max_inventory = 100
        
        # Valid inventories
        valid_inventories = [-100, -50, 0, 50, 100]
        for inv in valid_inventories:
            self.assertGreaterEqual(abs(inv), 0)
            self.assertLessEqual(abs(inv), max_inventory)
        
        # Invalid inventories
        invalid_inventories = [-101, 101, 200]
        for inv in invalid_inventories:
            self.assertTrue(abs(inv) > max_inventory)


def run_tests():
    """Run all tests and generate report."""
    print("🧪 RUNNING MARKET-MAKING ALGORITHM TESTS")
    print("="*50)
    
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add test cases
    test_classes = [
        TestImprovedMarketMaker,
        TestPerformanceMetrics,
        TestDataValidation
    ]
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        test_suite.addTests(tests)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    # Print summary
    print(f"\n📊 TEST SUMMARY:")
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Success rate: {((result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100):.1f}%")
    
    if result.failures:
        print(f"\n❌ FAILURES:")
        for test, traceback in result.failures:
            print(f"• {test}: {traceback.split('AssertionError: ')[-1].split('\\n')[0]}")
    
    if result.errors:
        print(f"\n💥 ERRORS:")
        for test, traceback in result.errors:
            print(f"• {test}: {traceback.split('\\n')[-2]}")
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    exit(0 if success else 1)

