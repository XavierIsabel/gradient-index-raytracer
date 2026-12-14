"""The TypeScript evaluator's golden file must match what Python computes now."""

import pytest

from grinray.expr import ExpressionError, compile_expression, compile_transmission
from tests.expr_golden import ERRORS, ERRORS_3D, OUT, render


def test_golden_file_is_up_to_date():
    assert OUT.read_text() == render(), "run: uv run python -m tests.expr_golden"


@pytest.mark.parametrize("text", ERRORS)
def test_error_cases_fail_in_python(text):
    with pytest.raises(ExpressionError):
        compile_transmission(text)


@pytest.mark.parametrize("text", ERRORS_3D)
def test_shape_error_cases_fail_in_python(text):
    with pytest.raises(ExpressionError):
        compile_expression(text)
