"""n: an optics simulator.

Current scope: scalar geometric ray tracing, at one or more wavelength lines,
through a smoothly varying refractive index. The scene is made of components: boxes of
matter whose index follows from species densities (Lorentz-Lorenz) or is
given directly, as expressions or sampled data. Built-in checks report when
the ray model breaks down.
"""

from grinray.component import Component, ExpressionScalar, SampledScalar, Species
from grinray.detector import Detector, DetectorHits, PixelStatistics
from grinray.expr import ExpressionError, compile_expression
from grinray.lens import GrinRodLens
from grinray.medium import (
    GAS_CONSTANT,
    grid_coordinates,
    ideal_gas_density,
    index_from_densities,
    index_from_density,
    index_from_k_rho,
    specific_refraction,
)
from grinray.rays import RayBundle
from grinray.scene import Scene, ValidityWarning
from grinray.sources import background_plane, collimated_beam, point_source, random_dot_pattern
from grinray.tracer import RayStatus, TraceOptions, TraceResult, trace
from grinray.validity import CrossingAnalysis, ValidityFlag, ValidityReport

__all__ = [
    "GAS_CONSTANT",
    "Component",
    "CrossingAnalysis",
    "Detector",
    "DetectorHits",
    "ExpressionError",
    "ExpressionScalar",
    "GrinRodLens",
    "PixelStatistics",
    "RayBundle",
    "RayStatus",
    "SampledScalar",
    "Scene",
    "Species",
    "TraceOptions",
    "TraceResult",
    "ValidityFlag",
    "ValidityReport",
    "ValidityWarning",
    "background_plane",
    "collimated_beam",
    "compile_expression",
    "grid_coordinates",
    "ideal_gas_density",
    "index_from_densities",
    "index_from_density",
    "index_from_k_rho",
    "point_source",
    "random_dot_pattern",
    "specific_refraction",
    "trace",
]
