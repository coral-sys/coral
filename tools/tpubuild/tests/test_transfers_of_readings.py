"""Every pinned kernel of the part `readings` keeps the rule of `tpubuild/transfers.py` (`pinned_parts.py`)."""
import unittest

from tests.pinned_parts import Part


class Readings(Part, unittest.TestCase):
    part = "readings"


if __name__ == "__main__":
    unittest.main()
