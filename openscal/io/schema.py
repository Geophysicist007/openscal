"""The lab-data format shared by modules 2-5.

A coreflood 'lab record' is a table with one row per logged time.
Module 2 writes it, module 4 checks it, module 3 interprets it and
module 5 reports on it. Keeping one definition here means a column
rename can only break things in one place.
"""

import pandas as pd

# column name -> (unit, meaning)
LAB_COLUMNS = {
    "time_min":       ("min", "time since injection started"),
    "pv_injected":    ("PV", "cumulative volume injected / pore volume"),
    "stage":          ("-", "index of the injection stage (rate / fraction step)"),
    "q_w_inj_ccmin":  ("cm3/min", "wetting-phase (brine) injection rate set on the pump"),
    "q_n_inj_ccmin":  ("cm3/min", "non-wetting (oil/gas/CO2) injection rate set on the pump"),
    "cum_w_prod_cc":  ("cm3", "cumulative wetting phase produced (separator reading)"),
    "cum_n_prod_cc":  ("cm3", "cumulative non-wetting phase produced (separator reading)"),
    "dp_kpa":         ("kPa", "pressure drop, inlet line - outlet line (measured outside the core)"),
}


def validate_lab_record(df: pd.DataFrame) -> list:
    """Return a list of problems with the table's structure (empty = OK).

    This checks format only. Whether the numbers make physical sense is
    the job of module 4 (QA/QC).
    """
    problems = []
    missing = [c for c in LAB_COLUMNS if c not in df.columns]
    if missing:
        problems.append(f"missing columns: {missing}")
        return problems
    if not df["time_min"].is_monotonic_increasing:
        problems.append("time_min is not increasing")
    if df[list(LAB_COLUMNS)].isna().any().any():
        problems.append("table contains empty values")
    return problems


def read_lab_record(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    problems = validate_lab_record(df)
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))
    return df
