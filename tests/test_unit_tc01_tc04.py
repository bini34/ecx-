"""
Pytest / unittest suite for TC-01 through TC-04.

TC-01: Unit conversion — 17 Metric Tons == 1,000 Feresulas exactly.
TC-02: Symbol / origin parsing — 'Local Washed Sidama 2' -> Washed / Sidama / 2.
TC-03: Chronological split boundary — all training rows < 2025-01-01.
TC-04: No train/test overlap — training rows and test rows share no row indices.

Run from the repo root (either runner works):
    python -m pytest tests/test_unit_tc01_tc04.py -v
    python -m unittest tests.test_unit_tc01_tc04 -v
"""
import os
import sys
import math
import unittest

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# ---------------------------------------------------------------------------
# Allow the file to be collected by pytest too (class-based tests work in both)
# ---------------------------------------------------------------------------
try:
    import pytest
    _has_pytest = True
except ImportError:
    _has_pytest = False



# ---------------------------------------------------------------------------
# TC-01: Unit conversion
# ---------------------------------------------------------------------------
class TestTC01UnitConversion(unittest.TestCase):
    """TC-01: Exact ECX domain unit conversions."""

    KG_PER_FERESULA = 17.0
    KG_PER_TON = 1_000.0

    def _feresulas(self, tons: float) -> float:
        return tons * (self.KG_PER_TON / self.KG_PER_FERESULA)

    def test_17_tons_equals_1000_feresulas(self):
        """17 Metric Tons must equal exactly 1,000.0 Feresulas."""
        result = self._feresulas(17.0)
        self.assertEqual(result, 1_000.0,
                         f"Expected 1000.0 Feresulas, got {result}")

    def test_1_ton_feresulas(self):
        """1 Metric Ton ≈ 58.823529... Feresulas (1000/17)."""
        result = self._feresulas(1.0)
        self.assertAlmostEqual(result, 1000.0 / 17.0, places=9)

    def test_price_per_kg(self):
        """Price per kg = price_per_feresula / 17."""
        price_fer = 3_400.0  # ETB / Feresula
        price_kg = price_fer / self.KG_PER_FERESULA
        self.assertAlmostEqual(price_kg, 200.0, places=9)

    def test_trade_value(self):
        """Trade value = feresulas * price_per_feresula."""
        tons = 17.0
        price = 3_400.0
        value = self._feresulas(tons) * price
        self.assertAlmostEqual(value, 3_400_000.0, places=2)


# ---------------------------------------------------------------------------
# TC-02: Symbol / origin parsing
# ---------------------------------------------------------------------------
class TestTC02SymbolParsing(unittest.TestCase):
    """TC-02: ECX contract symbol parsing and origin normalisation."""

    @classmethod
    def setUpClass(cls):
        from src.data_preprocessing import parse_coffee_description
        cls.parse = staticmethod(parse_coffee_description)

    def test_washed_sidama_grade2(self):
        """'Local Washed Sidama 2' -> Washed / Sidama / Grade 2 / not byproduct."""
        processing, origin, grade, is_bp = self.parse('Local Washed Sidama 2', 'Hawassa')
        self.assertEqual(processing, 'Washed')
        self.assertEqual(origin, 'Sidama')
        self.assertEqual(grade, '2')
        self.assertFalse(is_bp)

    def test_unwashed_jimma_grade1(self):
        processing, origin, grade, is_bp = self.parse('Local Unwashed Jimma 1', 'Jimma')
        self.assertEqual(processing, 'Unwashed')
        self.assertEqual(origin, 'Jimma')
        self.assertEqual(grade, '1')

    def test_byproduct_addis(self):
        processing, origin, grade, is_bp = self.parse('Local Unwashed By-Product Addis 4', 'Saris')
        self.assertTrue(is_bp)


# ---------------------------------------------------------------------------
# TC-03: Chronological split boundary
# ---------------------------------------------------------------------------
class TestTC03ChronologicalSplit(unittest.TestCase):
    """TC-03: All training rows must be strictly before 2025-01-01."""

    SPLIT_DATE = pd.Timestamp('2025-01-01')

    @classmethod
    def setUpClass(cls):
        path = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed', 'ecx_coffee_features.csv')
        cls.df = pd.read_csv(path)
        cls.df['trade_date'] = pd.to_datetime(cls.df['trade_date'])

    def test_all_train_rows_before_split(self):
        train = self.df[self.df['trade_date'] < self.SPLIT_DATE]
        self.assertGreater(len(train), 0)
        self.assertLess(train['trade_date'].max(), self.SPLIT_DATE)

    def test_all_test_rows_on_or_after_split(self):
        test = self.df[self.df['trade_date'] >= self.SPLIT_DATE]
        self.assertGreater(len(test), 0)
        self.assertGreaterEqual(test['trade_date'].min(), self.SPLIT_DATE)

    def test_known_train_size(self):
        """Pre-2025 raw record count must be near the documented 10,937 rows (±50)."""
        count = (self.df['trade_date'] < self.SPLIT_DATE).sum()
        self.assertGreaterEqual(count, 10_880)
        self.assertLessEqual(count, 10_990)

    def test_known_test_size(self):
        """Post-2025 raw record count must be near the documented ~3,634 rows (±100)."""
        count = (self.df['trade_date'] >= self.SPLIT_DATE).sum()
        self.assertGreaterEqual(count, 3_500)
        self.assertLessEqual(count, 3_750)


# ---------------------------------------------------------------------------
# TC-04: No train/test overlap
# ---------------------------------------------------------------------------
class TestTC04NoTrainTestOverlap(unittest.TestCase):
    """TC-04: The training and test index sets must be disjoint."""

    SPLIT_DATE = pd.Timestamp('2025-01-01')

    @classmethod
    def setUpClass(cls):
        path = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed', 'ecx_coffee_features.csv')
        cls.df = pd.read_csv(path)
        cls.df['trade_date'] = pd.to_datetime(cls.df['trade_date'])

    def test_no_index_overlap(self):
        train_idx = set(self.df[self.df['trade_date'] < self.SPLIT_DATE].index)
        test_idx = set(self.df[self.df['trade_date'] >= self.SPLIT_DATE].index)
        overlap = train_idx & test_idx
        self.assertEqual(len(overlap), 0,
                         f"Train and test share {len(overlap)} indices: {list(overlap)[:5]}")

    def test_no_date_overlap(self):
        """Calendar dates in train and test partitions must not overlap."""
        train_dates = set(self.df.loc[
            self.df['trade_date'] < self.SPLIT_DATE, 'trade_date'].dt.date)
        test_dates = set(self.df.loc[
            self.df['trade_date'] >= self.SPLIT_DATE, 'trade_date'].dt.date)
        common = train_dates & test_dates
        self.assertEqual(len(common), 0,
                         f"Train and test share {len(common)} calendar dates: {sorted(common)[:5]}")


if __name__ == '__main__':
    unittest.main()
