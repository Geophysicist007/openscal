"""Module 4 - data QA/QC engine.

Checks a coreflood lab record (see openscal.io.schema) for integrity,
volume balance, pressure behaviour, breakthrough consistency, steady
state and the capillary end effect. Every finding is a Flag with a
plain-English reason and a recommendation.
"""

from .flags import Flag, Severity, INTEGRITY, MEASUREMENT, PHYSICS
from .testinfo import TestInfo
from .checks import QCConfig
from .engine import run_qc, QCReport
from . import faults

__all__ = ["Flag", "Severity", "TestInfo", "QCConfig", "run_qc", "QCReport", "faults",
           "INTEGRITY", "MEASUREMENT", "PHYSICS"]
