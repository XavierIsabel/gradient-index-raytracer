"""User expressions f(x, y, z) with exact first and second derivatives.

An expression is text such as ``1.225*exp(-(x**2 + y**2)/(2*0.003**2))`` in
local coordinates x, y, z (metres). Only numbers, + - * / ** (``^`` is read as
``**``), parentheses and the names in ``ALLOWED`` are accepted. The text is
checked on its Python syntax tree and converted to SymPy node by node, so it
is never evaluated as Python. SymPy differentiates it symbolically and
``lambdify`` compiles value, gradient and Hessian into one vectorised NumPy
function. Compiled expressions are cached by their normalised text.
"""

from __future__ import annotations

import ast
import operator
from functools import lru_cache

import numpy as np
import sympy as sp

X, Y, Z = sp.symbols("x y z", real=True)
FUNCTIONS = {
    "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt, "sin": sp.sin, "cos": sp.cos,
    "tan": sp.tan, "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh, "atan2": sp.atan2,
    "abs": sp.Abs,
}  # fmt: skip
CONSTANTS = {"pi": sp.pi, "E": sp.E}
ALLOWED = {"x": X, "y": Y, "z": Z, **CONSTANTS, **FUNCTIONS}
_BINARY = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow,
}  # fmt: skip
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}


class ExpressionError(ValueError):
    """The text is not a valid expression of x, y, z."""


def _names(allowed: dict) -> str:
    coords = [c for c in ("x", "y", "z") if c in allowed]
    return ", ".join(coords + sorted(set(allowed) - set(coords)))


def _to_sympy(node: ast.AST, allowed: dict = ALLOWED, functions: dict = FUNCTIONS) -> sp.Expr:
    def conv(n):
        return _to_sympy(n, allowed, functions)

    if isinstance(node, ast.Expression):
        return conv(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int | float):
            raise ExpressionError(f"only numbers are allowed as constants, got {node.value!r}")
        return sp.Integer(node.value) if isinstance(node.value, int) else sp.Float(node.value)
    if isinstance(node, ast.Name):
        if node.id not in allowed:
            raise ExpressionError(f"unknown name {node.id!r} (allowed: {_names(allowed)})")
        if node.id in functions:
            raise ExpressionError(f"{node.id!r} is a function: write {node.id}(...)")
        return allowed[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        return _BINARY[type(node.op)](conv(node.left), conv(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](conv(node.operand))
    if isinstance(node, ast.Call):
        name = node.func.id if isinstance(node.func, ast.Name) else None
        if name == "step" and "step" not in functions:
            raise ExpressionError(
                "step() is only allowed in stop transmissions: a jump in n is outside ray optics"
            )
        if name not in functions:
            raise ExpressionError(f"only these functions can be called: {', '.join(functions)}")
        if node.keywords:
            raise ExpressionError(f"{name}() takes no keyword arguments")
        return functions[name](*[conv(a) for a in node.args])
    raise ExpressionError(f"not allowed in an expression: {ast.unparse(node)!r}")


def parse(text: str, allowed: dict = ALLOWED, functions: dict = FUNCTIONS) -> sp.Expr:
    """SymPy expression for ``text`` (whitelisted names only)."""
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as e:
        raise ExpressionError(f"syntax error in {text!r} (column {e.offset})") from None
    try:
        return sp.sympify(_to_sympy(tree, allowed, functions))
    except ExpressionError:
        raise
    except (TypeError, ValueError) as e:  # e.g. wrong number of function arguments
        raise ExpressionError(f"invalid expression {text!r}: {e}") from None


class Compiled:
    """A parsed expression with vectorised value, gradient and Hessian."""

    def __init__(self, text: str, expr: sp.Expr):
        self.text = text
        self.expr = expr
        grad = [sp.diff(expr, s) for s in (X, Y, Z)]
        pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
        hess = [sp.diff(grad[a], (X, Y, Z)[b]) for a, b in pairs]
        # abs() etc.: second derivatives contain DiracDelta; zero almost everywhere.
        hess = [h.replace(sp.DiracDelta, lambda *args: sp.S.Zero) for h in hess]
        self._f1 = sp.lambdify((X, Y, Z), [expr, *grad], "numpy", cse=True)
        self._f2 = sp.lambdify((X, Y, Z), [expr, *grad, *hess], "numpy", cse=True)
        self.is_constant = not expr.free_symbols

    def __reduce__(self):
        # the lambdified functions cannot be pickled: rebuild from the text (cached)
        return compile_expression, (self.text,)

    def constant_value(self) -> float:
        if not self.is_constant:
            raise ExpressionError(f"{self.text!r} must be a number here (it depends on x, y, z)")
        return float(self.expr)

    def evaluate(self, points: np.ndarray, hessian: bool = False):
        pts = np.asarray(points, dtype=float)
        m = len(pts)
        with np.errstate(all="ignore"):
            out = (self._f2 if hessian else self._f1)(pts[:, 0], pts[:, 1], pts[:, 2])
        try:
            out = [np.broadcast_to(np.asarray(o, dtype=float), (m,)) for o in out]
        except TypeError:  # e.g. sqrt(-1): SymPy gives a complex constant
            raise ValueError(f"{self.text!r} gives complex values") from None
        v = out[0].copy()
        g = np.stack(out[1:4], axis=-1)
        if not hessian:
            return v, g, None
        xx, xy, xz, yy, yz, zz = out[4:]
        h = np.stack([np.stack([xx, xy, xz], -1), np.stack([xy, yy, yz], -1),
                      np.stack([xz, yz, zz], -1)], axis=-2)  # fmt: skip
        return v, g, h


def normalise(text: str) -> str:
    return " ".join(str(text).replace("^", "**").split())


@lru_cache(maxsize=512)
def _compile(text: str) -> Compiled:
    if not text:
        raise ExpressionError("empty expression")
    return Compiled(text, parse(text))


def compile_expression(text: str) -> Compiled:
    """Compile (or fetch from the cache) the expression ``text``."""
    return _compile(normalise(text))


# --- state expressions: x, y, z, lam, T, p ----------------------------------------

LAM, T, P = sp.symbols("lam T p", real=True, positive=True)
STATE_SYMBOLS = {"x": X, "y": Y, "z": Z, "lam": LAM, "T": T, "p": P}
STATE_NAMES = {**STATE_SYMBOLS, **CONSTANTS, **FUNCTIONS}
_VARS = (X, Y, Z, T, P)  # derivative order of StateCompiled


def free_names(text: str) -> set[str]:
    """The state symbols (x, y, z, lam, T, p) an expression uses."""
    expr = parse(normalise(text), STATE_NAMES)
    inv = {v: k for k, v in STATE_SYMBOLS.items()}
    return {inv[s] for s in expr.free_symbols}


class StateCompiled:
    """f(x, y, z, T, p) at a fixed wavelength with exact first and second derivatives."""

    def __init__(self, text: str, lam: float):
        self.text, self.lam = text, float(lam)
        expr = parse(text, STATE_NAMES).subs(LAM, self.lam)
        self.expr = expr
        d1 = [sp.diff(expr, v) for v in _VARS]
        d2 = [sp.diff(d1[a], _VARS[b]) for a in range(5) for b in range(a, 5)]
        d2 = [h.replace(sp.DiracDelta, lambda *args: sp.S.Zero) for h in d2]
        self._f1 = sp.lambdify(_VARS, [expr, *d1], "numpy", cse=True)
        self._f2 = sp.lambdify(_VARS, [expr, *d1, *d2], "numpy", cse=True)
        self.is_constant = not expr.free_symbols

    def __reduce__(self):
        return compile_state, (self.text, self.lam)

    def evaluate(self, xyz, T, p, hessian: bool = False):
        m = len(xyz)
        args = (xyz[:, 0], xyz[:, 1], xyz[:, 2], np.asarray(T, float), np.asarray(p, float))
        with np.errstate(all="ignore"):
            out = (self._f2 if hessian else self._f1)(*args)
        try:
            out = [np.broadcast_to(np.asarray(o, dtype=float), (m,)) for o in out]
        except TypeError:
            raise ValueError(f"{self.text!r} gives complex values") from None
        v, d1 = out[0].copy(), np.stack(out[1:6], axis=-1)
        if not hessian:
            return v, d1, None
        d2 = np.empty((m, 5, 5))
        k = 6
        for a in range(5):
            for b in range(a, 5):
                d2[:, a, b] = d2[:, b, a] = out[k]
                k += 1
        return v, d1, d2


@lru_cache(maxsize=1024)
def _compile_state(text: str, lam: float) -> StateCompiled:
    if not text:
        raise ExpressionError("empty expression")
    return StateCompiled(text, lam)


def compile_state(text: str, lam: float) -> StateCompiled:
    """Compile (cached per text and λ) an expression of x, y, z, lam, T, p."""
    return _compile_state(normalise(text), float(lam))


STOP_FUNCTIONS = {**FUNCTIONS, "step": lambda u: sp.Heaviside(u, 0)}
STOP_NAMES = {"x": X, "y": Y, **CONSTANTS, **STOP_FUNCTIONS}


class Transmission:
    """A stop's transmission T(x, y) (no derivatives needed)."""

    def __init__(self, text: str, expr: sp.Expr):
        self.text = text
        self.expr = expr
        self._f = sp.lambdify((X, Y), expr, "numpy")

    def __reduce__(self):
        return compile_transmission, (self.text,)

    def evaluate(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        with np.errstate(all="ignore"):
            out = self._f(x, np.asarray(y, dtype=float))
        try:
            return np.broadcast_to(np.asarray(out, dtype=float), x.shape).copy()
        except TypeError:
            raise ValueError(f"{self.text!r} gives complex values") from None


@lru_cache(maxsize=256)
def _compile_transmission(text: str) -> Transmission:
    if not text:
        raise ExpressionError("empty expression")
    return Transmission(text, parse(text, STOP_NAMES, STOP_FUNCTIONS))


def compile_transmission(text: str) -> Transmission:
    """Compile a stop transmission T(x, y); ``step`` is allowed, z is not."""
    return _compile_transmission(normalise(text))
