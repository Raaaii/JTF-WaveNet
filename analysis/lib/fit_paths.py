"""Names of the R1 tables the figure scripts read. The paths live in ONE place: analysis/config.json, section fitting -> tables."""
from lib.common import load_cfg

_TABLES = load_cfg("fitting")["tables"]


def T(name: str) -> str:
    """Path of the R1 table `name`, relative to the fit-results folder the script is run in."""
    if name not in _TABLES or name.startswith("_"):
        raise KeyError(f"unknown R1 table '{name}'; defined in analysis/config.json (fitting -> tables): {[k for k in _TABLES if not k.startswith('_')]}")
    return _TABLES[name]
