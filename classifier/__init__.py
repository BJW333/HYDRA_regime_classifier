"""Regime classifier — standalone three-state crypto regime detection."""
from .regime_classifier import (
    binary_classify, bull_classify, combined_classify,
    BinaryParams, BullParams,
)

__version__ = "0.3.1"
__all__ = [
    "binary_classify", "bull_classify", "combined_classify",
    "BinaryParams", "BullParams",
]
