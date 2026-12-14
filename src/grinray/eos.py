"""Equation-of-state menu: ρ(T, p) expressions with their ranges and source.

Picking an entry in the editor writes ``rho``, ``rho_valid`` and ``rho_source`` into a
species. The spec, not this table, is what runs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import sympy as sp

from grinray.expr import STATE_NAMES, ExpressionError, T, normalise, parse
from grinray.materials import (
    _KELL,
    CATALOGUE,
    KELL_SOURCE,
    KELL_VALID,
    R_GAS,
    Range,
    linear_expansion,
)


@dataclass(frozen=True)
class EosEntry:
    key: str
    name: str
    group: str  # "gas" | "water" | "solid" | "constant"
    rho: str
    valid: tuple[Range, ...]
    source: str

    def fill(self) -> dict:
        return {
            "rho": self.rho,
            "rho_file": "",
            "rho_valid": [r.to_dict() for r in self.valid],
            "rho_source": self.source,
        }


_IDEAL_VALID = (Range("T", 150.0, 1000.0), Range("p", 0.0, 1e6))


def _entries() -> list[EosEntry]:
    out = []
    for e in CATALOGUE.values():
        if e.molar_mass > 0:
            out.append(
                EosEntry(
                    f"ideal_{e.key}",
                    f"ideal gas: {e.name}",
                    "gas",
                    f"p*{e.molar_mass!r}/({R_GAS!r}*T)",
                    _IDEAL_VALID,
                    f"ideal gas ρ = pM/(RT), M = {e.molar_mass * 1e3:.6g} g/mol ({e.name}), "
                    "R = 8.314462618 J/(mol K) (CODATA 2018); compressibility neglected "
                    "(Z − 1 ≈ −4e-4 for air at 15 °C, 1 atm, growing with p/T)",
                )
            )
    out.append(
        EosEntry(
            "kell_water",
            "water, 1 atm (Kell 1975)",
            "water",
            _KELL,
            KELL_VALID,
            KELL_SOURCE,
        )
    )
    for e in CATALOGUE.values():
        if e.alpha > 0:
            out.append(
                EosEntry(
                    f"linear_{e.key}",
                    f"{e.name}: linear expansion",
                    "solid",
                    linear_expansion(e.rho_ref, e.alpha, e.T_ref),
                    e.rho_valid,
                    e.rho_source,
                )
            )
    out.append(
        EosEntry(
            "constant",
            "constant density (edit the number)",
            "constant",
            "1000",
            (),
            "constant density: no T or p dependence",
        )
    )
    return out


EOS: dict[str, EosEntry] = {e.key: e for e in _entries()}

_NUM = r"([0-9.]+(?:[eE][+-]?[0-9]+)?)"
_LINEAR = re.compile(rf"^\s*{_NUM}\*\(1 - 3\*{_NUM}\*\(T - {_NUM}\)\)\s*$")


def linear_expansion_params(text: str) -> tuple[float, float, float] | None:
    """(ρ_ref, α, T_ref) of the menu's linear-expansion text, else None."""
    m = _LINEAR.match(text)
    return None if m is None else (float(m[1]), float(m[2]), float(m[3]))


def linear_in_T(text: str) -> bool:
    """ρ is a + b·T with b ≠ 0 and no other symbol."""
    try:
        e = parse(normalise(text), STATE_NAMES)
        if e.free_symbols != {T}:
            return False
        return sp.Poly(sp.expand(e), T).degree() == 1
    except (ExpressionError, sp.PolynomialError):  # unparsable or not a polynomial in T
        return False
