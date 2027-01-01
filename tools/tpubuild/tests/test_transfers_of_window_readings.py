"""Every pinned kernel of the part `window_readings` keeps the rule of `tpubuild/transfers.py` (`pinned_parts.py`)."""
import unittest

from tests.pinned_parts import Part


class WindowReadings(Part, unittest.TestCase):
    part = "window_readings"


if __name__ == "__main__":
    unittest.main()
