"""Dispersion through sharp glass: chromatic focal shift and prism deviation per line."""

import math

import numpy as np
import pytest

from grinray import Component, ExpressionScalar
from grinray.expr import compile_state
from grinray.materials import CATALOGUE
from grinray.runner import run
from grinray.spec import LineSpec, load_preset
from tests.test_sharp import run as trace_components

LINES = (486.13e-9, 587.56e-9, 656.27e-9)  # F, d, C (vacuum wavelengths here)


def n_bk7(lam):
    e = CATALOGUE["nbk7"]
    f = compile_state(e.n_formula, lam)
    return f.evaluate(np.zeros((1, 3)), np.array([293.15]), np.array([101325.0]))[0][0]


def test_chromatic_focal_shift_matches_the_thick_lens_formula():
    spec = load_preset("chromatic_lens")
    spec.wavelengths = [LineSpec(lam) for lam in LINES]
    r = run(spec)
    comp = spec.components[0]
    r1 = r2 = 0.05
    t = comp.size[2]
    bfds = []
    for line in r.lines:
        n = n_bk7(line.lam)  # the ambient is vacuum, so the relative index is n
        f = 1 / ((n - 1) * (1 / r1 + 1 / r2 - (n - 1) * t / (n * r1 * r2)))
        bfd = f * (1 - (n - 1) * t / (n * r1))
        hits = line.result.hits
        p, d = hits.positions, hits.directions
        o = line.built.rays.origins[hits.ray_index]
        h = np.hypot(o[:, 0], o[:, 1])
        sel = (h > 1e-4) & (h < 1.5e-3)  # near-axis rays
        # a ray of a collimated beam stays in its meridional plane: use radial coordinates
        rho_hat = o[sel, :2] / h[sel, None]
        r_p = np.sum(p[sel, :2] * rho_hat, axis=1)
        r_d = np.sum(d[sel, :2] * rho_hat, axis=1)
        z_cross = p[sel, 2] - r_p * d[sel, 2] / r_d
        # paraxial focus = intercept of z(h²), with an h⁴ term for spherical aberration
        traced = np.polyfit(h[sel] ** 2, z_cross, 2)[-1] - (comp.center[2] + t / 2)
        print(f"\n[chromatic] {line.lam * 1e9:.1f} nm: n = {n:.6f}, BFD traced "
              f"{traced * 1e3:.5f} mm, thick lens {bfd * 1e3:.5f} mm ({sel.sum()} rays)")  # fmt: skip
        assert traced == pytest.approx(bfd, rel=1e-5)
        bfds.append(traced)
    assert bfds[0] < bfds[1] < bfds[2]  # blue focuses first


def test_prism_minimum_deviation_per_line():
    A = np.deg2rad(60)
    a = float(A / 2)
    # faces z·cos a + x·sin a > 0 and z·cos a − x·sin a < 0: a wedge with its apex on the
    # y axis, opening towards +x; at minimum deviation the ray inside runs along z
    g1 = f"z*{math.cos(a)!r} + x*{math.sin(a)!r}"
    g2 = f"-(z*{math.cos(a)!r} - x*{math.sin(a)!r})"
    for lam in LINES:
        n = n_bk7(lam)
        D = 2 * np.arcsin(n * np.sin(a)) - A  # minimum deviation for this n
        i1 = (A + D) / 2  # angle of incidence on each face
        comp = Component((0, 0, 0), (0.04, 0.04, 0.04), 1e-5, 1.0, index=ExpressionScalar(repr(float(n))),
                         surfaces=[g1, g2], sharp=True, name="prism")  # fmt: skip
        d_in = np.array([np.sin(a - i1), 0, np.cos(a - i1)])  # i1 from face 1's normal
        through = np.array([0.01, 0.0, 0.0])  # inside the prism body, clear of the apex
        res = trace_components([comp], through - 0.03 * d_in, d_in, 0.05)
        out = res.directions[0]
        dev = np.arccos(np.clip(out @ d_in, -1, 1))
        print(f"\n[prism] {lam * 1e9:.1f} nm: deviation {np.rad2deg(dev):.9f}°, "
              f"formula {np.rad2deg(D):.9f}°")  # fmt: skip
        assert res.status[0] == 1
        assert dev == pytest.approx(D, abs=1e-9)
