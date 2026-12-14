"""Self-description of a simulation: which models ran, in what order, with what values.

Every component describes its own stage (``describe()`` methods on fields,
lenses, the scene, sources and detectors); ``trace`` adds the integrator,
event handling and validity stages and attaches the assembled ``Workflow``
to its result. Because the descriptions live next to the code that
implements them, the workflow stays correct when a model or design choice
changes.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field


@dataclass
class Stage:
    """One step of the data path.

    Attributes
    ----------
    key:          unique id, used by edges.
    title:        short name ("Refractive index from density").
    model:        the model / method / equation used, one line.
    what:         plain-language explanation of what the stage does.
    params:       parameter name -> value actually used (as display strings).
    assumptions:  simplifications this stage relies on.
    code:         where it is implemented (module.function).
    stats:        results of this stage in the run (filled after tracing).
    warnings:     validity or configuration warnings raised by this stage.
    kind:         "input", "model", "numerics", "output" or "check" (for styling).
    """

    key: str
    title: str
    model: str
    what: str
    params: dict[str, str] = field(default_factory=dict)
    assumptions: list[str] = field(default_factory=list)
    code: str = ""
    stats: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    kind: str = "model"


@dataclass
class Workflow:
    """Ordered stages plus the data passed between them."""

    stages: list[Stage] = field(default_factory=list)
    edges: list[tuple[str, str, str]] = field(default_factory=list)  # (from, to, data)

    def add(
        self, stage: Stage, after: str | list[str] | None = None, data: str | list[str] = ""
    ) -> Stage:
        """Append ``stage`` with an edge from each stage in ``after``, labelled by ``data``
        (one label for all edges, or one per edge)."""
        self.stages.append(stage)
        sources = [after] if isinstance(after, str) else list(after or [])
        labels = [data] * len(sources) if isinstance(data, str) else data
        self.edges += [(src, stage.key, label) for src, label in zip(sources, labels, strict=True)]
        return stage

    def to_dict(self) -> dict:
        return {
            "stages": [dataclasses.asdict(s) for s in self.stages],
            "edges": [list(e) for e in self.edges],
        }

    @classmethod
    def from_dict(cls, data: dict) -> Workflow:
        return cls(
            stages=[Stage(**s) for s in data.get("stages", [])],
            edges=[tuple(e) for e in data.get("edges", [])],
        )

    def stage(self, key: str) -> Stage:
        return next(s for s in self.stages if s.key == key)

    def to_dot(self) -> str:
        """Graphviz description of the data path."""
        fill = {
            "input": ("#f0efec", "#898781"),
            "model": ("#eef4fc", "#2a78d6"),
            "numerics": ("#e9f7f1", "#1baf7a"),
            "output": ("#f3f0fb", "#4a3aa7"),
            "check": ("#fdf0e9", "#eb6834"),
        }
        lines = [
            "digraph {",
            (
                '  rankdir=TB; node [shape=box, style="rounded,filled", fontname="sans-serif",'
                ' fontsize=12, margin="0.15,0.08"]; edge [fontname="sans-serif", fontsize=9, color="#52514e"];'
            ),
        ]
        for s in self.stages:
            bg, border = fill.get(s.kind, fill["model"])
            if s.warnings:
                border = "#d03b3b"
            label = f"{s.title}\\n{_short(s.model)}"
            if s.warnings:
                label += "\\n⚠ " + str(len(s.warnings)) + " warning(s)"
            lines.append(
                f'  "{s.key}" [label="{_esc(label)}", fillcolor="{bg}", color="{border}",'
                f" penwidth={2 if s.warnings else 1}];"
            )
        for a, b, data in self.edges:
            lines.append(f'  "{a}" -> "{b}" [label="{_esc(data)}"];')
        lines.append("}")
        return "\n".join(lines)

    def to_text(self) -> str:
        out = []
        for i, s in enumerate(self.stages, 1):
            out.append(f"{i}. {s.title}: {s.model}")
            out.append(f"   {s.what}")
            for k, v in s.params.items():
                out.append(f"   - {k}: {v}")
            for k, v in s.stats.items():
                out.append(f"   = {k}: {v}")
            for a in s.assumptions:
                out.append(f"   assumes: {a}")
            for w in s.warnings:
                out.append(f"   WARNING: {w}")
        return "\n".join(out)


def _short(text: str, width: int = 48) -> str:
    return text if len(text) <= width else text[: width - 1] + "…"


def _esc(text: str) -> str:
    return text.replace('"', '\\"')


def fmt(value: float, unit: str = "", digits: int = 4) -> str:
    """Compact number formatting for parameter tables."""
    if value == 0:
        s = "0"
    elif 1e-3 <= abs(value) < 1e4:
        s = f"{value:.{digits}g}"
    else:
        s = f"{value:.{digits - 1}e}"
    return f"{s} {unit}".strip()
