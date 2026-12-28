"""Compatibility import for pre-1.3 scripts using the default DRAM pool."""

from .scheduled_dram import MemCache as Dram

__all__ = ["Dram"]
