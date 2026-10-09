"""
Tests for the Julia bridge and environment.
"""

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from diffsim.julia_bridge import JuliaBridge, julia_available, _numpy_to_python
import numpy as np


class TestJuliaBridge(unittest.TestCase):
    """Test suite for the JuliaBridge and Julia interoperability."""

    def test_numpy_to_python_conversion(self):
        """Test recursive conversion from NumPy to plain Python objects."""
        data = {
            "arr": np.array([1.0, 2.0, 3.0]),
            "int_val": np.int64(42),
            "float_val": np.float64(3.14),
            "nested": {"sub_arr": np.array([10, 20])},
        }
        res = _numpy_to_python(data)
        self.assertIsInstance(res["arr"], list)
        self.assertIsInstance(res["int_val"], int)
        self.assertIsInstance(res["float_val"], float)
        self.assertEqual(res["int_val"], 42)
        self.assertEqual(res["nested"]["sub_arr"], [10, 20])

    def test_julia_availability_check(self):
        """Test that julia_available returns a boolean."""
        avail = julia_available()
        self.assertIsInstance(avail, bool)

    def test_singleton_pattern(self):
        """JuliaBridge uses singleton pattern per process."""
        # If julia is not available, initializing might fail or return None,
        # but class identity should be handled properly.
        b1 = JuliaBridge.__new__(JuliaBridge)
        b2 = JuliaBridge.__new__(JuliaBridge)
        self.assertIs(b1, b2)


if __name__ == "__main__":
    unittest.main()
