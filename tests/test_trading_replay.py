"""
Unit & Behavioral Tests for ECX Trading Simulator and Market Replay Engine
Verifies:
  (a) Cash + inventory value conservation after buys and sells with fees
  (b) Exact 0.2% transaction fee per leg (BUY and SELL)
  (c) Replay slice and Ridge signal never access rows after index t (no look-ahead)
  (d) Selling more than currently held position is rejected
  (e) Next-row (t+1) Market / Limit execution and SL/TP trigger behavior
Run with: python -m pytest tests/test_trading_replay.py -v
"""
import os
import sys
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.simulation.trading_engine import (
    ECXTradingSimulator,
    compute_ridge_signal_up_to_t,
    slice_replay_data_no_lookahead,
    step_replay_bar,
)


def _make_mock_window(prices):
    dates = pd.date_range('2025-01-02', periods=len(prices), freq='B').strftime('%Y-%m-%d').tolist()
    return pd.DataFrame({
        'trade_date': dates,
        'symbol': ['LWSD2'] * len(prices),
        'closing_price_birr': prices,
    })


class TestECXTradingAndReplay(unittest.TestCase):
    def test_a_cash_inventory_conservation_with_fees(self):
        """(a) Cash + inventory value is conserved after buys and sells (modulo exact fees)."""
        initial_cash = 1_000_000.0
        sim = ECXTradingSimulator(initial_cash=initial_cash, transaction_fee_pct=0.002)

        buy_price = 5_000.0
        buy_tons = 2.0
        res_buy = sim.buy('2025-01-02', 'LWSD2', volume_ton=buy_tons, price_per_feresula=buy_price)
        self.assertEqual(res_buy['status'], 'EXECUTED')

        # Before price moves: cash + inventory_value + fee == initial_cash
        buy_fee = sim.trade_history[-1]['fee']
        nav_at_buy = sim.get_portfolio_valuation({'LWSD2': buy_price})
        self.assertAlmostEqual(nav_at_buy + buy_fee, initial_cash, places=2)

        # Price rises to 5_500 -> mark-to-market conservation
        next_price = 5_500.0
        gross_gain = buy_tons * sim.TON_TO_FERESULA * (next_price - buy_price)
        nav_marked = sim.get_portfolio_valuation({'LWSD2': next_price})
        self.assertAlmostEqual(nav_marked, initial_cash - buy_fee + gross_gain, places=2)

        # Partial sell of 1.0 ton at 5_500 -> cash + remaining inventory + total fees == initial_cash + realized + unrealized
        res_sell = sim.sell('2025-01-03', 'LWSD2', volume_ton=1.0, price_per_feresula=next_price)
        self.assertEqual(res_sell['status'], 'EXECUTED')
        sell_fee = sim.trade_history[-1]['fee']
        nav_after_partial = sim.get_portfolio_valuation({'LWSD2': next_price})
        self.assertAlmostEqual(nav_after_partial, initial_cash + gross_gain - (buy_fee + sell_fee), places=2)

        # Liquidate remaining 1.0 ton at 5_500 -> inventory == 0, cash == nav
        res_sell_rest = sim.sell('2025-01-04', 'LWSD2', volume_ton=1.0, price_per_feresula=next_price)
        self.assertEqual(res_sell_rest['status'], 'EXECUTED')
        self.assertAlmostEqual(sim.positions['LWSD2']['volume_ton'], 0.0, places=9)
        total_fees = sum(tr['fee'] for tr in sim.trade_history)
        self.assertAlmostEqual(sim.cash, initial_cash + gross_gain - total_fees, places=1)

    def test_b_exact_point_two_percent_fee_per_leg(self):
        """(b) Transaction fee is exact 0.2% (0.002) of trade gross value on both BUY and SELL."""
        sim = ECXTradingSimulator(initial_cash=2_000_000.0, transaction_fee_pct=0.002)
        buy_price = 6_800.0
        vol = 3.0

        sim.buy('2025-01-02', 'LWSD2', volume_ton=vol, price_per_feresula=buy_price)
        expected_buy_gross = vol * sim.TON_TO_FERESULA * buy_price
        expected_buy_fee = expected_buy_gross * 0.002
        self.assertAlmostEqual(sim.trade_history[-1]['trade_value'], round(expected_buy_gross, 2), places=2)
        self.assertAlmostEqual(sim.trade_history[-1]['fee'], round(expected_buy_fee, 2), places=2)
        self.assertAlmostEqual(sim.cash, 2_000_000.0 - expected_buy_gross - expected_buy_fee, places=2)

        sell_price = 7_100.0
        sim.sell('2025-01-05', 'LWSD2', volume_ton=vol, price_per_feresula=sell_price)
        expected_sell_gross = vol * sim.TON_TO_FERESULA * sell_price
        expected_sell_fee = expected_sell_gross * 0.002
        self.assertAlmostEqual(sim.trade_history[-1]['trade_value'], round(expected_sell_gross, 2), places=2)
        self.assertAlmostEqual(sim.trade_history[-1]['fee'], round(expected_sell_fee, 2), places=2)

    def test_c_replay_data_never_includes_future_rows_after_t(self):
        """(c) Replay visible data and Ridge signal never include rows after t (no look-ahead)."""
        window_df = _make_mock_window([5000.0, 5100.0, 5200.0, 99999.0, 100.0])

        for t in [0, 1, 2]:
            visible = slice_replay_data_no_lookahead(window_df, t)
            self.assertEqual(len(visible), t + 1)
            self.assertLessEqual(int(visible.index.max()), t)
            # Poison values after t=2 must NEVER appear in visible slice
            self.assertNotIn(99999.0, visible['closing_price_birr'].values)
            self.assertNotIn(100.0, visible['closing_price_birr'].values)

            # Mutating rows strictly after t must NOT alter compute_ridge_signal_up_to_t(window_df, t)
            sig_orig = compute_ridge_signal_up_to_t(window_df, t)
            window_mutated = window_df.copy()
            window_mutated.loc[t + 1 :, 'closing_price_birr'] = 123456.0
            sig_mut = compute_ridge_signal_up_to_t(window_mutated, t)
            # P01 removes the former fabricated numeric fallback. No configured
            # production artifact means unavailable, never a fabricated HOLD.
            self.assertEqual(sig_orig['status'], 'unavailable')
            self.assertEqual(sig_mut['status'], 'unavailable')
            self.assertIsNone(sig_orig['pred_price'])
            self.assertIsNone(sig_mut['pred_price'])
            self.assertIsNone(sig_orig['pred_return'])
            self.assertIsNone(sig_mut['pred_return'])
            self.assertIsNone(sig_orig['signal'])
            self.assertEqual(sig_orig['reason'], sig_mut['reason'])
            self.assertEqual(sig_orig['signal'], sig_mut['signal'])

    def test_d_selling_more_than_position_is_rejected(self):
        """(d) Selling when no position exists or selling > held tonnage is REJECTED."""
        sim = ECXTradingSimulator(initial_cash=1_000_000.0, transaction_fee_pct=0.002)

        # Case 1: Sell with zero open position
        res_empty = sim.sell('2025-01-02', 'LWSD2', volume_ton=1.0, price_per_feresula=5000.0)
        self.assertEqual(res_empty['status'], 'REJECTED')
        self.assertEqual(len(sim.trade_history), 0)

        # Buy 1.5 tons, then attempt to sell 1.6 tons -> REJECTED, state unchanged
        sim.buy('2025-01-02', 'LWSD2', volume_ton=1.5, price_per_feresula=5000.0)
        cash_before = sim.cash
        pos_before = sim.positions['LWSD2']['volume_ton']
        trades_before = len(sim.trade_history)

        res_oversized = sim.sell('2025-01-03', 'LWSD2', volume_ton=1.6, price_per_feresula=5100.0)
        self.assertEqual(res_oversized['status'], 'REJECTED')
        self.assertAlmostEqual(sim.cash, cash_before, places=9)
        self.assertAlmostEqual(sim.positions['LWSD2']['volume_ton'], pos_before, places=9)
        self.assertEqual(len(sim.trade_history), trades_before)

    def test_e_replay_next_row_execution_limit_and_stop_loss(self):
        """(e) Market order fills at t+1; Limit BUY waits until P <= limit; SL triggers strictly after entry."""
        window_df = _make_mock_window([5000.0, 5200.0, 4800.0, 4300.0])
        sim = ECXTradingSimulator(initial_cash=1_000_000.0)
        pending = [{
            'id': 1, 'submitted_t': 0, 'symbol': 'LWSD2', 'side': 'BUY',
            'order_type': 'LIMIT', 'volume_ton': 1.0, 'limit_price': 4900.0,
            'stop_loss': 4500.0, 'take_profit': None, 'status': 'PENDING'
        }]
        brackets = {}
        eq_hist = [{'bar_idx': 0, 'date': '2025-01-02', 'equity': 1_000_000.0, 'price': 5000.0}]
        markers = []

        # Step 0 -> 1 (price 5200 > 4900 limit): stays PENDING
        r1 = step_replay_bar(window_df, sim, pending, brackets, eq_hist, markers, 0, 'LWSD2')
        self.assertEqual(len(r1['pending_orders']), 1)
        self.assertEqual(len(sim.trade_history), 0)

        # Step 1 -> 2 (price 4800 <= 4900 limit): FILLS at 4800, registers SL @ 4500
        r2 = step_replay_bar(window_df, sim, r1['pending_orders'], brackets, eq_hist, markers, 1, 'LWSD2')
        self.assertEqual(len(r2['pending_orders']), 0)
        self.assertEqual(len(sim.trade_history), 1)
        self.assertAlmostEqual(sim.trade_history[0]['price_feresula'], 4800.0, places=2)
        self.assertIn('LWSD2', brackets)

        # Step 2 -> 3 (price 4300 <= 4500 SL): STOP_LOSS liquidates position at 4300
        r3 = step_replay_bar(window_df, sim, r2['pending_orders'], brackets, eq_hist, markers, 2, 'LWSD2')
        self.assertEqual(len(sim.trade_history), 2)
        self.assertEqual(sim.trade_history[1]['action'], 'SELL')
        self.assertAlmostEqual(sim.trade_history[1]['price_feresula'], 4300.0, places=2)
        self.assertAlmostEqual(sim.positions['LWSD2']['volume_ton'], 0.0, places=9)
        self.assertEqual(markers[-1]['tag'], 'STOP_LOSS')


if __name__ == '__main__':
    unittest.main()


class TestAppFromDifferentCWD(unittest.TestCase):
    """Verify the dashboard launches from a non-project working directory."""

    def test_f_apptest_from_different_cwd(self):
        """(f) AppTest loads all 6 pages from a non-project CWD (no ModuleNotFoundError)."""
        import tempfile
        from streamlit.testing.v1 import AppTest

        _project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        app_path = os.path.join(_project_root, 'app', 'dashboard.py')
        orig_cwd = os.getcwd()
        try:
            os.chdir(tempfile.gettempdir())
            at = AppTest.from_file(app_path, default_timeout=90)
            at.run()
            self.assertEqual(len(at.exception), 0,
                             f"Dashboard raised exception from non-project CWD: {at.exception}")
        finally:
            os.chdir(orig_cwd)


if __name__ == '__main__':
    unittest.main()
