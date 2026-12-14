"""Golden cases shared by the Python and TypeScript expression evaluators: stop
transmissions T(x, y) and component expressions f(x, y, z) (shape outlines in the editor).

Regenerate: uv run python -m tests.expr_golden
"""

import json
from pathlib import Path

import numpy as np

from grinray.expr import compile_expression, compile_transmission

OUT = Path(__file__).parents[1] / "web" / "src" / "lib" / "expr_cases.json"
POINTS = [[0.0, 0.0], [0.001, 0.002], [-0.003, 0.001], [0.5, -0.25], [0.0005, 0.0]]
TEXTS = [
    "step(0.005**2 - x**2 - y**2)", "step(0.0005**2 - x**2)", "step(x**2 + y**2 - 0.001**2)",
    "step(cos(0.3)*x + sin(0.3)*y)", "0.5 + x/0.001", "-x**2", "2**3**2", "2^3", "-2**-2",
    "exp(-(x**2 + y**2)/1e-6)", "atan2(y, x)", "abs(x) - sqrt(y**2 + 1)",
    "sin(pi*x) + cos(E*y) + tan(x)", "sinh(x) + cosh(y) + tanh(x*y)", "log(1 + x**2)",
    "1/(1 + x**2)", "3 - -x", "+x", "1e-3*x + .5", "(x + y)*(x - y)/2",
]  # fmt: skip
ERRORS = ["foo", "x.real", "exp(", "z", "[x]", "'a'", "x if y else 1", "exp", "pi(1)", "",
          "exp(x, 2)", "x y"]  # fmt: skip

POINTS_3D = [[0.0, 0.0, 0.0], [0.001, 0.002, -0.003], [-0.003, 0.001, 0.002], [0.02, -0.01, 0.1]]
TEXTS_3D = [
    "0.005**2 - x**2 - y**2", "0.001*(x**2 + y**2)/0.01", "z - (0.02 - sqrt(0.05**2 - x**2 - y**2))",
    "(0.01 - sqrt(abs(0.03**2 - x**2 - y**2))) - z", "exp(-z**2) - 2^-x", "atan2(y, z) + x*y*z",
]  # fmt: skip
ERRORS_3D = ["step(x)", "w", "x.real", "z(1)", ""]


def build() -> dict:
    cases = []
    xs, ys = np.array(POINTS).T
    for text in TEXTS:
        values = compile_transmission(text).evaluate(xs, ys)
        cases.append({"text": text, "points": POINTS, "values": [float(v) for v in values]})
    shape_cases = []
    pts = np.array(POINTS_3D)
    for text in TEXTS_3D:
        values = compile_expression(text).evaluate(pts)[0]
        shape_cases.append(
            {"text": text, "points": POINTS_3D, "values": [float(v) for v in values]}
        )
    return {"cases": cases, "errors": ERRORS, "shape_cases": shape_cases, "shape_errors": ERRORS_3D}


def render() -> str:
    return json.dumps(build(), indent=1) + "\n"


if __name__ == "__main__":
    OUT.write_text(render())
    print(f"wrote {OUT}")
