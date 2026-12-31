#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Single source of the inputs of the analysis.

Every observational value, model parameter and numerical setting used by the
scripts is stored in ``parameters.json`` at the root of the repository, each with
its unit and the reference it comes from.  Only universal constants and unit
conversions are written in the code.

    from parameters import par, source

    par("bullet.velocity_required")      # 2900.0
    source("bullet.velocity_required")   # 'Lage & Farrar 2014, ApJ 787, 144: ...'
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

PARAMETERS = Path(__file__).resolve().parent.parent / "parameters.json"

# universal constants and unit conversions
G = 4.300917270e-6            # kpc (km/s)^2 / Msun
C_KMS = 299792.458            # km/s
KPC_M = 3.0856775814913673e19  # m per kpc
KPC_PER_MPC = 1000.0
GYR_S = 1.0e9 * 365.25 * 86400.0
KPC_OVER_KMS_TO_GYR = (KPC_M / 1.0e3) / GYR_S  # 1 kpc/(km/s) in Gyr
RHO_CRIT0 = 2.775e11          # h^2 Msun / Mpc^3, 3 H^2 / (8 pi G) at H = 100 h


@lru_cache(maxsize=1)
def _table() -> dict:
    with open(PARAMETERS, encoding="utf-8") as fh:
        return json.load(fh)


def _entry(key: str) -> dict:
    section, name = key.split(".")
    try:
        return _table()[section][name]
    except KeyError:
        raise KeyError(f"{key} is not in {PARAMETERS}") from None


def par(key: str):
    """The value of a parameter, in the unit declared beside it."""
    return _entry(key)["value"]


def unit(key: str) -> str:
    return _entry(key)["unit"]


def source(key: str) -> str:
    return _entry(key)["source"]


def listing() -> str:
    """Every parameter with its value, unit and reference."""
    lines = []
    for section, entries in _table().items():
        lines.append(section)
        for name, e in entries.items():
            lines.append(f"  {name:<24}{e['value']!s:<34}{e['unit']:<22}{e['source']}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(listing())
