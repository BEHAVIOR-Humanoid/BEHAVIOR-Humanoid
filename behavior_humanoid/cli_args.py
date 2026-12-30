"""Argument types for policy evaluation."""
from __future__ import annotations

import argparse


def positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return result
