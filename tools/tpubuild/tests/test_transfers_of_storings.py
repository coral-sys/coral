"""Every pinned kernel of the part `storings` keeps the rule of `tpubuild/transfers.py` (`pinned_parts.py`)."""
import unittest

from tests.pinned_parts import Part


class Storings(Part, unittest.TestCase):
    part = "storings"


if __name__ == "__main__":
    unittest.main()
