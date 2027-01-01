"""Compiles StableHLO text into serialized TPU programs and pins both by SHA-256. No chip is needed."""


class Refused(Exception):
    """The input is not what it has to be. Nothing was written."""
