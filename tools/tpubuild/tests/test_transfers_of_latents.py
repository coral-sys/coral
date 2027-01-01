"""Every pinned kernel of the part `latents` keeps the rule of `tpubuild/transfers.py` (`pinned_parts.py`)."""
import unittest

from tests.pinned_parts import Part


class Latents(Part, unittest.TestCase):
    part = "latents"


if __name__ == "__main__":
    unittest.main()
