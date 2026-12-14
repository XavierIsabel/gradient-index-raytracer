"""Golden cases shared by the Python and TypeScript tube deposits.

Regenerate: uv run python -m tests.tube_golden
"""

import json
from pathlib import Path

import numpy as np

from grinray.tubes import deposit

OUT = Path(__file__).parents[1] / "web" / "src" / "lib" / "tube_cases.json"


def _cases():
    rng = np.random.default_rng(7)
    sq = np.array([[0.0, 0.0], [0.004, 0.0], [0.004, 0.004], [0.0, 0.004]]) - 0.001
    yield "square", sq, [[0, 1, 2, 3]], [1.0], (0.01, 0.01, (7, 5))
    yield "folded", sq[::-1].copy(), [[0, 1, 2, 3]], [0.5], (0.01, 0.01, (6, 6))
    yield "bow-tie", sq[[0, 1, 3, 2]], [[0, 1, 2, 3]], [1.0], (0.01, 0.01, (6, 6))
    yield "point", np.full((4, 2), 0.0013), [[0, 1, 2, 3]], [2.0], (0.01, 0.01, (5, 5))
    yield "off-sensor", sq + 0.004, [[0, 1, 2, 3]], [1.0], (0.01, 0.01, (8, 8))
    pts = rng.uniform(-0.006, 0.006, (9, 2))
    yield (
        "random",
        pts,
        [[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]],
        [0.3, 0.2, 0.4, 0.1],
        (0.01, 0.008, (9, 7)),
    )


def render() -> str:
    out = []
    for name, uv, corners, power, (w, h, px) in _cases():
        uv = np.float32(np.asarray(uv, float)).astype(float)  # the browser gets float32
        img, _ = deposit(uv, np.asarray(corners), np.asarray(power, float),
                         w, h, px, np.ones(len(uv), bool))  # fmt: skip
        out.append({"name": name, "uv": np.asarray(uv).ravel().tolist(), "corners":
                    np.asarray(corners).ravel().tolist(), "power": list(power), "width": w,
                    "height": h, "pixels": list(px), "image": img.ravel().tolist()})  # fmt: skip
    return json.dumps(out, indent=1) + "\n"


if __name__ == "__main__":
    OUT.write_text(render())
    print(f"wrote {OUT}")
