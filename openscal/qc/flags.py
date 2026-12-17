"""What a QC finding looks like.

Every check returns Flag objects. A flag must say, in plain English,
what was seen, why it matters, and what to do about it - a lab
engineer should be able to read it without knowing the code.
"""

from dataclasses import dataclass, field, asdict
from enum import IntEnum


class Severity(IntEnum):
    PASS = 0      # check ran, nothing to report
    INFO = 1      # worth knowing, does not change the results
    WARNING = 2   # results usable only with a correction or caveat
    FAIL = 3      # data cannot be used as recorded


# Flag categories. 'measurement' and 'integrity' flags point at problems
# with the equipment or the record; 'physics' flags point at real flow
# behaviour (e.g. the capillary end effect) that limits interpretation.
INTEGRITY, MEASUREMENT, PHYSICS = "integrity", "measurement", "physics"


@dataclass
class Flag:
    check: str                 # machine-readable check id, e.g. "mass_balance"
    severity: Severity
    category: str
    title: str                 # short headline for tables
    reason: str                # what was seen and why it matters
    recommendation: str = ""
    t_start: float = None      # minutes
    t_end: float = None
    evidence: dict = field(default_factory=dict)

    def to_dict(self):
        d = asdict(self)
        d["severity"] = self.severity.name
        return d

    def __str__(self):
        when = ""
        if self.t_start is not None:
            when = f" [{self.t_start:.0f}" + (f"-{self.t_end:.0f}" if self.t_end is not None else "") + " min]"
        return f"{self.severity.name:7s} {self.title}{when}: {self.reason}"
