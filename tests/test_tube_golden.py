"""The TypeScript tube deposit's golden file must match what Python computes now."""

from tests.tube_golden import OUT, render


def test_tube_golden_file_is_up_to_date():
    assert OUT.read_text() == render(), "run: uv run python -m tests.tube_golden"
