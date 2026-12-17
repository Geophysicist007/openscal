"""Module 5 - one-page lab report per test.

summarize() computes what a lab reports (breakthrough, recovery,
material-balance saturations, Darcy relative permeabilities);
recommendations() turns QC flags into a short action list;
write_report() lays both out on a single A4 page.
"""

from .metrics import summarize, TestSummary, darcy_kr
from .recommend import recommendations
from .pdf import write_report

__all__ = ["summarize", "TestSummary", "darcy_kr", "recommendations", "write_report"]
