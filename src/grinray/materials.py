"""Catalogue of materials: published index formulas n(λ[, T]) with their valid ranges.

Picking a material in the editor writes its K(lam, T) = (n²−1)/((n²+2)·ρ) into the spec
as a visible expression, with ranges and source. The spec, not this table, is used at
run time. The coefficients were copied from the cited sources (via the
refractiveindex.info database, whose entries name them), and every entry carries values
printed in a source (``checks``) that tests/test_materials.py reproduces.

Conventions: ``lam`` is the vacuum wavelength in metres; n is absolute (relative to
vacuum). Glass catalogues print n relative to air at the air wavelength; those formulas
are converted here with the index of the catalogue's air.
"""

from __future__ import annotations

from dataclasses import dataclass

R_GAS = 8.314462618  # J/(mol K), CODATA 2018


@dataclass(frozen=True)
class Range:
    var: str  # "lam" | "T" | "p"
    min: float
    max: float

    def to_dict(self) -> dict:
        return {"var": self.var, "min": self.min, "max": self.max}


@dataclass(frozen=True)
class Check:
    """A value printed in a source: n at ``lam`` (or n(lam) − n(lam2), a dispersion, or
    the mean slope (n(T2) − n(T))/(T2 − T), a dn/dT table value)."""

    what: str
    lam: float  # m; the air wavelength when ``relative_to_air``
    T: float
    p: float
    value: float
    tol: float  # printed precision plus the stated systematic differences
    lam2: float = 0.0
    relative_to_air: bool = False  # printed relative to air at (T, p)
    T2: float = 0.0  # when set: mean slope (n(T2) − n(T))/(T2 − T), a dn/dT table value


@dataclass(frozen=True)
class Entry:
    key: str
    name: str
    group: str  # "gas" | "water" | "glass" | "crystal" | "plastic"
    n_formula: str  # absolute n(lam[, T]) at the reference state (lam in m)
    rho_ref: float  # kg/m³ at that state
    valid: tuple[Range, ...]
    source: str
    checks: tuple[Check, ...]
    rho_formula: str = ""  # paired density (liquids, solids); "" for gases
    molar_mass: float = 0.0  # kg/mol, gases (ideal-gas density)
    alpha: float = 0.0  # 1/K, linear expansion (solids); 0 = none known
    T_ref: float = 293.15  # K, where rho_ref and alpha apply
    rho_valid: tuple[Range, ...] = ()  # range of the linear-expansion density
    rho_source: str = ""

    def k_formula(self) -> str:
        n2 = f"({self.n_formula})**2"
        rho = f"({self.rho_formula})" if self.rho_formula else repr(self.rho_ref)
        return f"({n2} - 1)/(({n2} + 2)*{rho})"

    def fill(self) -> dict:
        out = {
            "label": self.name, "K": self.k_formula(),
            "K_valid": [r.to_dict() for r in self.valid], "K_source": self.source,
            "K_assumes_rho": self.rho_formula,
        }  # fmt: skip
        if self.rho_formula:
            rv = self.rho_valid or tuple(r for r in self.valid if r.var != "lam")
            out |= {"rho": self.rho_formula, "rho_file": "",
                    "rho_valid": [r.to_dict() for r in rv],
                    "rho_source": self.rho_source or self.source}  # fmt: skip
        return out


def disperses_like(key: str, lam_ref: float, T_ref: float) -> dict:
    """Shift term n_X(lam, T_ref) − n_X(λ_ref, T_ref) for a direct-n expression."""
    from grinray.expr import LAM, STATE_NAMES, T, normalise, parse

    e = CATALOGUE[key]
    n = parse(normalise(e.n_formula), STATE_NAMES).subs(T, T_ref)
    term = n - n.subs(LAM, lam_ref)
    return {"term": f"({term})",
            "n_valid": [r.to_dict() for r in e.valid if r.var == "lam"],
            "n_source": f"dispersion of {e.name} ({e.source}) relative to "
                        f"{lam_ref * 1e9:.1f} nm, {T_ref:.2f} K"}  # fmt: skip


# --- formula builders (lam in m; sources use µm) -------------------------------------

_S2 = "(1/(lam*1e6)**2)"  # vacuum wavenumber squared, µm⁻²
_L2 = "((lam*1e6)**2)"  # wavelength squared, µm²


def _gas(c1: str, poles: list[tuple[str, str]]) -> str:
    """n = 1 + C1 + Σ Cᵢ/(Dᵢ − σ²) (refractiveindex.info formula 6)."""
    terms = ([] if c1 == "0" else [c1]) + [f"{a}/({b} - {_S2})" for a, b in poles]
    return "1 + " + " + ".join(terms)


def _sellmeier(terms: list[tuple[str, str]], l2: str = _L2) -> str:
    """n = sqrt(1 + Σ Bᵢ λ²/(λ² − Cᵢ)), Cᵢ in µm²."""
    return "sqrt(1 + " + " + ".join(f"{b}*{l2}/({l2} - {c})" for b, c in terms) + ")"


_AIR_STD_M1 = f"(0.05792105/(238.0185 - {_S2}) + 0.00167917/(57.362 - {_S2}))"


def _air_at(T: float, p: float) -> str:
    """Index of Ciddor standard air scaled by ideal-gas density to (T, p)."""
    return f"(1 + {_AIR_STD_M1}*{288.15 / T!r}*{p / 101325.0!r})"


def _absolute_from_air_relative(terms: list[tuple[str, str]], T: float, p: float) -> str:
    """Absolute n(λ_vac) = n_rel(λ_air) · n_air(λ_vac), λ_air = λ_vac / n_air."""
    air = _air_at(T, p)
    l2 = f"((lam*1e6/{air})**2)"
    return f"{_sellmeier(terms, l2)}*{air}"


def _ideal(p: float, M: float, T: float) -> float:
    return p * M / (R_GAS * T)


# --- entries ------------------------------------------------------------------------

_M_AIR = 1e-3 * (28.9635 + 12.011e-6 * (450 - 400))  # Ciddor 1996: 450 ppm CO2
_M_N2, _M_HE = 0.0280134, 0.004002602

_KELL = ("((999.83952 + 16.945176*(T - 273.15) - 7.9870401e-3*(T - 273.15)**2"
         " - 46.170461e-6*(T - 273.15)**3 + 105.56302e-9*(T - 273.15)**4"
         " - 280.54253e-12*(T - 273.15)**5)/(1 + 16.879850e-3*(T - 273.15)))")  # fmt: skip

KELL_VALID = (Range("T", 273.15, 423.15), Range("p", 9e4, 1.2e5))  # 0–150 °C, ~1 atm
KELL_SOURCE = ("Kell 1975, J. Chem. Eng. Data 20, 97, Eq. 16 (1 atm, 0–150 °C); within "
               "9e4–1.2e5 Pa compressibility (about 4.6e-10 /Pa) changes ρ by < 1e-5")  # fmt: skip


def linear_expansion(rho_ref: float, alpha: float, T_ref: float) -> str:
    """ρ(T) = ρ_ref·(1 − 3α(T − T_ref)): isotropic linear expansion to first order."""
    return f"{float(rho_ref)!r}*(1 - 3*{float(alpha)!r}*(T - {float(T_ref)!r}))"


def _iapws_water() -> str:
    """IAPWS R9-97 Eq. (1) with Kell's 1-atm density: n from Lorentz-Lorenz."""
    rb, tb, lb2 = f"({_KELL}/1000)", "(T/273.15)", "((lam*1e6/0.589)**2)"
    rhs = (f"(0.244257733 + 9.74634476e-3*{rb} - 3.73234996e-3*{tb}"
           f" + 2.68678472e-4*{lb2}*{tb} + 1.58920570e-3/{lb2}"
           f" + 2.45934259e-3/({lb2} - 0.2292020**2) + 0.900704920/({lb2} - 5.432937**2)"
           f" - 1.66626219e-2*{rb}**2)")  # fmt: skip
    L = f"({rb}*{rhs})"
    return f"sqrt((1 + 2*{L})/(1 - {L}))"


_BK7 = [("1.03961212", "0.00600069867"), ("0.231792344", "0.0200179144"),
        ("1.01046945", "103.560653")]  # fmt: skip
_F2 = [("1.34533359", "0.00997743871"), ("0.209073176", "0.0470450767"),
       ("0.937357162", "111.886764")]  # fmt: skip
_SCHOTT_AIR = (293.15, 101330.0)  # TIE-29: indices relative to air at 20 °C, 0.10133 MPa


def _schott_dn_abs(n20: str, D0: str, D1: str, D2: str, E0: str, E1: str, lam_tk: str) -> str:
    """SCHOTT TIE-19 Eq. (3): Δn_abs(λ, ΔT), ΔT = T − 20 °C, λ the vacuum wavelength in µm.

    The prefactor uses n(λ, T0) = n_abs,20, the absolute index at 20 °C (Eq. (2) is the
    T-derivative of the absolute Sellmeier; TIE-19 allows the catalogue's relative index
    there "with sufficient accuracy"). The two differ by ≤ 7e-7 in Δn (F2, 365 nm,
    +120 K), about 1e-3 of Δn, well below TIE-19's ±5e-7/K measurement precision.
    """
    dT = "(T - 293.15)"
    return (f"(({n20})**2 - 1)/(2*({n20}))*({D0}*{dT} + {D1}*{dT}**2 + {D2}*{dT}**3"
            f" + ({E0}*{dT} + {E1}*{dT}**2)/({_L2} - {lam_tk}**2))")  # fmt: skip


def _schott(terms: list[tuple[str, str]], dndt: tuple[str, ...]) -> str:
    """n_abs(λ, T) = n_abs,20(λ) + Δn_abs(λ, T) (TIE-19 Eq. (4))."""
    n20 = _absolute_from_air_relative(terms, *_SCHOTT_AIR)
    return f"({n20}) + {_schott_dn_abs(n20, *dndt)}"


# TIE-19 validity: 0.3650–1.014 µm, −100…+140 °C
_TIE19 = (Range("lam", 365e-9, 1014e-9), Range("T", 173.15, 413.15))
_ALPHA_RANGE = (Range("T", 243.15, 343.15),)  # α(−30/+70 °C)
_E, _G = 546.07e-9, 435.83e-9  # e and g lines (air wavelengths, as printed)
_TIE19_TEXT = ("SCHOTT TIE-19 (Aug 2023) Eq. (3)-(4) Δn_abs(λ, T) with the data sheet's D0, D1, "
               "D2, E0, E1, λ_TK; λ = vacuum wavelength in µm, prefactor n = absolute index "
               "at 20 °C (TIE-19 allows the catalogue's relative index: ≤ 7e-7 in Δn); "
               "valid −100…+140 °C, 0.3650–1.014 µm")  # fmt: skip


def _dndt_checks(abs_: tuple[float, ...], rel: tuple[float, ...]) -> list[Check]:
    """Data-sheet dn/dT tables, +20/+40 °C, at 1060.0 nm, e and g (10⁻⁶/K, ±0.05)."""
    out = []
    for kind, vals in (("abs", abs_), ("rel", rel)):
        for w, v in zip((1060e-9, _E, _G), vals, strict=True):
            out.append(Check(f"dn_{kind}/dT at {w * 1e9:.2f} nm, +20/+40 °C (SCHOTT)", w,
                             *_SCHOTT_AIR, v * 1e-6, 6e-8, T2=313.15,
                             relative_to_air=kind == "rel"))  # fmt: skip
    return out


# Fused silica, n(T): Waxler & Cleek 1973, J. Res. NBS 77A, 755 measured Δn(T) at 587.6 nm
# from −200 to 650 °C (Fizeau fringes in the plate, four brands incl. Corning 7940, which agree
# within error) and fitted Δn·1e4 = aT + bT² + cT³ (T in °C, Δn from 0 °C; Table 5):
_WC = (8.16638e-2, 1.04124e-4, -5.59781e-8)
# The fringes count n·t inside the glass, so Δn is taken as absolute (not stated in the paper;
# their 0.87e-5/K at 25 °C matches the absolute 8.86e-6/K of Leviton & Frey 2006 at 0.6 µm).
# λ dependence: the shape of Corning's dn/dT dispersion (HPFS 7980 data sheet, footnote 3:
# C0 + C1/λ² + C2/λ⁴ + C3/λ⁶, λ in µm, 20–25 °C) relative to 587.6 nm, applied at every T.
_CORNING_DNDT = (9.390590, 0.235290, -1.318560e-3, 3.028870e-4)
_F587 = sum(c / 0.5876 ** (2 * i) for i, c in enumerate(_CORNING_DNDT))
_t = "(T - 273.15)"
_SILICA_DNDT = (
    f" + ({_CORNING_DNDT[0]} + {_CORNING_DNDT[1]}*{_S2} + {_CORNING_DNDT[2]}*{_S2}**2"
    f" + {_CORNING_DNDT[3]}*{_S2}**3)/{_F587!r}*1e-4*({_WC[0]}*({_t} - 20)"
    f" + {_WC[1]}*({_t}**2 - 400) + {_WC[2]}*({_t}**3 - 8000))"
)  # fmt: skip
_SILICA_DNDT_TEXT = (
    "Waxler & Cleek 1973, J. Res. NBS 77A, 755, Table 5: Δn(T) at 587.6 nm, −200…650 °C, "
    "taken as absolute (Fizeau fringes inside the plate; not stated), dn/dT = 8.6e-6/K at "
    "20 °C rising to 13.8e-6/K at 400 °C; scaled in λ by the shape of the Corning HPFS 7980 "
    "dn/dT dispersion (data sheet, 20–25 °C; assumed the same at every T). Checked against "
    "Leviton & Frey 2006 (absolute, 200 and 295 K, 0.4–1.6 µm, within 0.5e-6/K) and Toyoda & "
    "Yabe 1983 (20–400 °C mean, 1.0–1.3e-6/K above, air reference not stated)"
)  # fmt: skip

# Toyoda & Yabe 1983 (J. Phys. D 16, L97, Spectrosil B) print the 20–400 °C mean dn/dT only
# as Fig. 1; its 11 points read from a 600 dpi render (λ nm, 1e-6/K; error bars ±0.18e-6/K).
# They lie 1.0–1.3e-6/K above Waxler & Cleek (0.4–0.7 if their n is relative to heated air).
_SILICA_FIG1 = ((465.6, 13.388), (518.1, 13.102), (563.0, 12.650), (617.5, 12.911),
                (667.4, 12.644), (716.2, 12.703), (843.7, 12.587), (1015.2, 12.203),
                (1212.4, 12.108), (1412.1, 12.218), (1609.3, 12.075))  # fmt: skip
# Waxler & Cleek Table 7 (Δn at 587.6 nm, 1e-4, from 0 °C) at −200, 20, 100, 400, 650 °C
_WC_TABLE7 = ((-200, -11.8), (20, 1.7), (100, 9.2), (400, 45.7), (650, 81.7))
# Leviton & Frey 2006 (arXiv:0805.0091) Table 6: absolute dn/dT of Corning 7980, 1e-6/K
_LEVITON = ((295, 0.4, 9.70), (295, 0.6, 8.86), (295, 1.0, 8.48), (295, 1.6, 8.29),
            (200, 0.6, 6.51))  # fmt: skip
_SILICA_CHECKS = (
    *(Check(f"mean dn/dT {t0} → {t1} °C at 587.6 nm (Waxler & Cleek 1973, Table 7)",
            587.6e-9, 273.15 + t0, 101325.0, (d1 - d0) * 1e-4 / (t1 - t0),
            0.1e-4 / (t1 - t0) + 2e-8, T2=273.15 + t1)
      for (t0, d0), (t1, d1) in ((_WC_TABLE7[0], _WC_TABLE7[1]),
                                 *((_WC_TABLE7[1], x) for x in _WC_TABLE7[2:]))),
    Check("dn/dT at 25 °C, 587.6 nm, 0.87e-5 (Waxler & Cleek 1973, Table 3)",
          587.6e-9, 293.15, 101325.0, 8.7e-6, 6e-8, T2=303.15),
    *(Check(f"dn/dT at {lam} µm, {T} K (Leviton & Frey 2006, Table 6, Corning 7980; other "
            "lot and method)", lam * 1e-6, T - 5.0, 101325.0, v * 1e-6, 0.5e-6, T2=T + 5.0)
      for T, lam, v in _LEVITON),
    Check("dn/dT at 632.8 nm, 20–25 °C, relative to dry N₂ (Corning HPFS 7980; compared "
          "relative to air: about 0.13e-6/K apart)", 632.8e-9, 293.15, 101325.0, 10.0e-6,
          0.3e-6, relative_to_air=True, T2=298.15),
    *(Check(f"dn/dT at {lam:.1f} nm, room T to 400 °C (Toyoda & Yabe 1983, Fig. 1, read; "
            "1.0–1.3e-6/K above Waxler & Cleek)", lam * 1e-9, 293.15, 101325.0, v * 1e-6,
            1.5e-6, T2=673.15)
      for lam, v in _SILICA_FIG1),
)  # fmt: skip

# Sapphire (Al₂O₃), ordinary ray: Malitson & Dodge 1972 Sellmeier (20 °C, 0.2–5 µm; via the
# refractiveindex.info database entry Al2O3/Malitson-o, which cites Dodge 1986, CRC Handbook of
# Laser Science and Technology IV, p. 30, for the formula). n(T): Lange & Duncan 1993, Johns
# Hopkins APL Tech. Dig. 14(1), 12, Table 3: C-cut sapphire (light along the c axis = ordinary
# ray), 0.633 µm, in vacuum (absolute), 23–500 °C, n = a0 + a1·T + a2·T², a1 = 11.7 ± 0.2e-6/°C
# (sample thickness corrected for expansion, so a1 is the true dn/dT). Their printed a2 =
# −0.0050e-9/°C² changes n by < 1.3e-9 up to 500 °C and is left out; note that their Eq. (9b)
# with Table 2 (b2 = −10.9e-6 µm/°C²) gives about −3.5e-9/°C² instead (inconsistent in the
# paper; that value would lower dn/dT to ≈ 8.2e-6/K at 500 °C). dn/dT is taken independent of
# λ (they quote the CRC handbook's 11.7e-6/°C at 457.9 nm, the same as theirs at 633 nm).
# T range: 20 °C (the Sellmeier's temperature, where the linear term vanishes) to 500 °C; λ
# range: 400–700 nm, around the two dn/dT values (457.9, 633 nm), although the Sellmeier
# holds to 5 µm.
_SAPPHIRE_DNDT = 11.7e-6
_SAPPHIRE_TEXT = (
    "Malitson & Dodge 1972, J. Opt. Soc. Am. 62, 1405 (ordinary ray, 20 °C, 0.2–5 µm; Sellmeier "
    "from Dodge 1986, CRC Handbook of Laser Science and Technology IV p. 30, via "
    "refractiveindex.info; whether n is relative to air is not stated in the accessible data: "
    "up to 5e-4 in n) with n(T) = n(20 °C) + 11.7e-6/K·(T − 20 °C): Lange & Duncan 1993, Johns "
    "Hopkins APL Tech. Dig. 14(1), 12, Table 3 (C-cut, ordinary ray, 0.633 µm, absolute, linear "
    "coefficient of a 23–500 °C fit; quadratic term left out, see materials.py; λ dependence of "
    "dn/dT neglected, CRC: 11.7e-6/K at 457.9 nm). Ordinary ray only: valid for light along the "
    "c axis (a c-cut part); 400–700 nm, 20–500 °C; off-axis rays in a c-axis part see n_e − n_o ≈ −0.008 "
    "birefringence, not modelled"
)  # fmt: skip
_SAPPHIRE = [("1.4313493", "0.0726631**2"), ("0.65054713", "0.1193242**2"),
             ("5.3414021", "18.028251**2")]  # fmt: skip

_D, _F, _C = 587.5618e-9, 486.1327e-9, 656.2725e-9  # Fraunhofer d, F, C (air wavelengths)
_ROOM = Range("T", 288.15, 298.15)

_ENTRIES: list[Entry] = [
    Entry(
        "air",
        "air (dry, 450 ppm CO₂)",
        "gas",
        _gas("0", [("0.05792105", "238.0185"), ("0.00167917", "57.362")]),
        _ideal(101325.0, _M_AIR, 288.15),
        (Range("lam", 230e-9, 1690e-9), Range("T", 233.15, 373.15), Range("p", 1e4, 1.4e5)),
        "Ciddor 1996, Appl. Opt. 35, 1566 (standard air, 15 °C, 101325 Pa); K from the "
        "ideal-gas density of standard air (compressibility, ~4e-4 of n−1, cancels when "
        "ρ is also ideal-gas)",
        (
            Check(
                "n at 633 nm, 20 °C, 101.325 kPa (NIST EMT, Ciddor)",
                633e-9,
                293.15,
                101325.0,
                1.000271800,
                2e-8,
            ),
        ),
        molar_mass=_M_AIR,
    ),
    Entry(
        "n2",
        "nitrogen N₂",
        "gas",
        _gas("6.497378e-5", [("3.0738649e-2", "144")]),
        _ideal(101325.0, _M_N2, 288.15),
        (Range("lam", 467.9e-9, 2058.7e-9), Range("T", 273.15, 293.15)),
        "Peck & Khanna 1966, J. Opt. Soc. Am. 56, 1059 (15 °C, 1 atm)",
        (
            Check(
                "n − 1 = 2.991e-4 at 546.2 nm, 0 °C, 1 atm (Peck & Khanna abstract)",
                546.2e-9,
                273.15,
                101325.0,
                1.0002991,
                1e-7,
            ),
        ),
        molar_mass=_M_N2,
    ),
    Entry(
        "he",
        "helium He",
        "gas",
        _gas("0", [("0.01470091", "423.98")]),
        _ideal(101325.0, _M_HE, 273.15),
        (Range("lam", 480.1e-9, 2058.6e-9), Range("T", 273.15, 293.15)),
        "Mansfield & Peck 1969, J. Opt. Soc. Am. 59, 199 (0 °C, 1 atm)",
        (
            Check(
                "n − 1 = 3.4950e-5 at 546.2258 nm, 0 °C, 1 atm (Mansfield & Peck abstract)",
                546.2258e-9,
                273.15,
                101325.0,
                1.000034950,
                5e-10,
            ),
        ),
        molar_mass=_M_HE,
    ),
    Entry(
        "water",
        "water (liquid)",
        "water",
        _iapws_water(),
        998.2041,
        (Range("lam", 200e-9, 1100e-9), Range("T", 273.15, 373.15)),
        "IAPWS R9-97 (refractive index of water) with Kell 1975 ρ(T) at 1 atm "
        "(J. Chem. Eng. Data 20, 97); λ taken as the vacuum wavelength (the release does "
        "not say; ≤ 5e-6 in n, below its 1.5e-5 uncertainty)",
        (
            Check(
                "n at 589 nm, 0 °C, 0.1 MPa (IAPWS R9-97 Table 3; Kell vs IAPWS-95 density "
                "≈ 1.3e-6 in n)",
                589e-9,
                273.15,
                1e5,
                1.334344,
                2e-6,
            ),
        ),
        rho_formula=_KELL,
        rho_valid=KELL_VALID,
        rho_source=KELL_SOURCE,
    ),
    Entry(
        "nbk7",
        "glass N-BK7",
        "glass",
        _schott(_BK7, ("1.86e-6", "1.31e-8", "-1.37e-11", "4.34e-7", "6.27e-10", "0.17")),
        2510.0,
        (Range("lam", 300e-9, 2500e-9), *_TIE19),
        "SCHOTT N-BK7 data sheet, catalogue 2017-01-20 p. 13 (Sellmeier; indices relative "
        "to air at 20 °C, 101330 Pa, converted to absolute with Ciddor air) and " + _TIE19_TEXT,
        (
            Check(
                "n_d relative to air (SCHOTT)",
                _D,
                *_SCHOTT_AIR,
                1.51680,
                1.5e-5,
                relative_to_air=True,
            ),
            Check(
                "n_F − n_C relative to air (SCHOTT)",
                _F,
                *_SCHOTT_AIR,
                0.008054,
                3e-6,
                lam2=_C,
                relative_to_air=True,
            ),
            *_dndt_checks((1.1, 1.6, 2.1), (2.4, 3.0, 3.5)),
        ),
        rho_formula=linear_expansion(2510.0, 7.1e-6, 293.15),
        alpha=7.1e-6,
        T_ref=293.15,
        rho_valid=_ALPHA_RANGE,
        rho_source="linear expansion ρ = 2510·(1 − 3α(T − 20 °C)), α = 7.1e-6 /K "
        "(α −30/+70 °C), ρ = 2.51 g/cm³ (SCHOTT N-BK7 data sheet, catalogue 2017-01-20 p. 13)",
    ),
    Entry(
        "f2",
        "glass F2",
        "glass",
        _schott(_F2, ("1.51e-6", "1.56e-8", "-2.78e-11", "9.34e-7", "1.04e-9", "0.25")),
        3600.0,
        (Range("lam", 320e-9, 2500e-9), *_TIE19),
        "SCHOTT F2 data sheet, catalogue 2017-01-20 p. 62 (Sellmeier; indices relative to "
        "air at 20 °C, 101330 Pa, converted to absolute with Ciddor air) and " + _TIE19_TEXT,
        (
            Check(
                "n_d relative to air (SCHOTT)",
                _D,
                *_SCHOTT_AIR,
                1.62004,
                1.5e-5,
                relative_to_air=True,
            ),
            Check(
                "n_F − n_C relative to air (SCHOTT)",
                _F,
                *_SCHOTT_AIR,
                0.017050,
                3e-6,
                lam2=_C,
                relative_to_air=True,
            ),
            *_dndt_checks((1.3, 3.0, 4.8), (2.7, 4.4, 6.3)),
        ),
        rho_formula=linear_expansion(3600.0, 8.2e-6, 293.15),
        alpha=8.2e-6,
        T_ref=293.15,
        rho_valid=_ALPHA_RANGE,
        rho_source="linear expansion ρ = 3600·(1 − 3α(T − 20 °C)), α = 8.2e-6 /K "
        "(α −30/+70 °C), ρ = 3.60 g/cm³ (SCHOTT F2 data sheet, catalogue 2017-01-20 p. 62)",
    ),
    Entry(
        "fused_silica",
        "fused silica",
        "glass",
        _sellmeier(
            [
                ("0.6961663", "0.0684043**2"),
                ("0.4079426", "0.1162414**2"),
                ("0.8974794", "9.896161**2"),
            ]
        )
        + _SILICA_DNDT,
        2200.0,
        (Range("lam", 400e-9, 1600e-9), Range("T", 73.15, 923.15)),
        "Malitson 1965, J. Opt. Soc. Am. 55, 1205 (20 °C; whether n is relative to air is "
        "not stated in the accessible data: up to 4e-4 in n) and " + _SILICA_DNDT_TEXT,
        (
            Check(
                "n at 587.725 nm, 22 °C (Corning HPFS 7980; other lot, air/vacuum reference "
                "unknown)",
                587.725e-9,
                295.15,
                101325.0,
                1.458461,
                5e-4,
            ),
            Check(
                "n_F − n_C (Corning HPFS 7980)",
                486.269e-9,
                295.15,
                101325.0,
                0.006759,
                1e-5,
                lam2=656.454e-9,
            ),
            *_SILICA_CHECKS,
        ),
        rho_formula="2200",
        rho_source="constant 2.20 g/cm³: the measured Δn(T) (Waxler & Cleek) already contains "
        "the effect of thermal expansion on n",
    ),
    Entry(
        "sapphire",
        "sapphire Al₂O₃ (ordinary ray)",
        "crystal",
        _sellmeier(_SAPPHIRE) + f" + {_SAPPHIRE_DNDT!r}*(T - 293.15)",
        3980.0,
        (Range("lam", 400e-9, 700e-9), Range("T", 293.15, 773.15)),
        _SAPPHIRE_TEXT,
        (
            Check(
                "n_o at 0.633 µm, room T, 1.7659 (Lange & Duncan 1993, Table 3, from Malitson "
                "1962)",
                632.8e-9,
                296.15,
                101325.0,
                1.7659,
                1e-4,
            ),
            Check(
                "n_o at 587.56 nm from Malitson 1962's own Sellmeier (24 °C; other lot and fit, "
                "J. Opt. Soc. Am. 52, 1377, via refractiveindex.info)",
                587.56e-9,
                297.15,
                101325.0,
                1.768234,
                3e-5,
            ),
            Check(
                "dn_o/dT at 0.633 µm, 23–500 °C, 11.7 ± 0.2e-6/K (Lange & Duncan 1993, Table 3)",
                632.8e-9,
                296.15,
                101325.0,
                11.7e-6,
                0.2e-6,
                T2=773.15,
            ),
            Check(
                "dn_o/dT at 457.9 nm, 11.7e-6/K (CRC Handbook, as quoted by Lange & Duncan 1993)",
                457.9e-9,
                296.15,
                101325.0,
                11.7e-6,
                0.3e-6,
                T2=306.15,
            ),
        ),
        rho_formula="3980",
        rho_source="constant 3.98 g/cm³ (nominal): the measured n(T) (Lange & Duncan, thickness "
        "corrected with α = 6.18e-6/°C along c) already contains the effect of expansion on n; "
        "ρ cancels in K·ρ",
    ),
    Entry(
        "caf2",
        "calcium fluoride CaF₂",
        "crystal",
        _sellmeier(
            [
                ("0.5675888", "0.050263605**2"),
                ("0.4710914", "0.1003909**2"),
                ("3.8484723", "34.649040**2"),
            ]
        ),
        3180.0,
        (Range("lam", 230e-9, 9700e-9), Range("T", 292.15, 302.15)),
        "Malitson 1963, Appl. Opt. 2, 1103 (24 °C; whether n is relative to air is not "
        "stated in the accessible data: up to 4e-4 in n)",
        (
            Check(
                "n at 588 nm (Crystran table, 4 decimals, T not stated)",
                588e-9,
                297.15,
                101325.0,
                1.4339,
                5e-4,
            ),
            Check(
                "n(486 nm) − n(656 nm) (Crystran table, 4 decimals)",
                486e-9,
                297.15,
                101325.0,
                0.0045,
                1e-4,
                lam2=656e-9,
            ),
        ),
        rho_formula="3180",
    ),
]

for _key, _name, _B, _C2, _rho, _nd in [
    ("pmma", "PMMA (acrylic)", "1.1819", "0.011313", 1180.0, 1.491),
    ("polycarbonate", "polycarbonate", "1.4182", "0.021304", 1210.0, 1.585),
    ("polystyrene", "polystyrene", "1.4435", "0.020216", 1050.0, 1.592),
]:
    _ENTRIES.append(Entry(
        _key, _name, "plastic", _sellmeier([(_B, _C2)]), _rho,
        (Range("lam", 436.8e-9, 1052e-9), _ROOM),
        "Sultanova et al. 2009, Acta Phys. Pol. A 116, 585 (measured at 20 °C, ±0.001); "
        "one-term Sellmeier fit of their table by refractiveindex.info; density typical",
        (Check("n at 587.6 nm (Sultanova table, ±0.001)", 587.6e-9, 293.15, 101325.0, _nd,
               1e-3),), rho_formula=repr(_rho)))  # fmt: skip

CATALOGUE: dict[str, Entry] = {e.key: e for e in _ENTRIES}
