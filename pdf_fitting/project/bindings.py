"""
TOPAS-style parameter cells.

A value cell of any parameter table accepts:

    4.71232            plain value; removes any tie of this parameter
    latt_a 4.71232     tie the parameter to the named parameter latt_a and
                       set latt_a = 4.71232 (created when it does not exist)
    latt_a             tie to latt_a (created from the current value)
    !latt_a 4.71232    as above, latt_a is not refined
    = 1 - occ_s2       derive the parameter from an expression
    occ_s2             tie to another parameter of the same phase (same as
                       "= occ_s2")

Everything is stored in the project: named parameters in
``project.named`` and ties in ``project.constraints`` ({full name:
expression}), which the fit engine already evaluates. Nothing is tied
unless the user types it.

Names in expressions resolve in this order: named parameter, parameter of
the same phase, parameter of the same dataset; dotted names
(ds1.calcite.biso_O) are used as written.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, Optional, Tuple

from .model import Parameter, Project

_FUNCS = {"abs", "min", "max", "sqrt", "log", "log10", "exp"}
_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_\-]*(?:\.[A-Za-z_][A-Za-z0-9_\-]*)*")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NAMED_CELL = re.compile(
    r"(?P<fix>!)?\s*(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*(?P<value>[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)?"
)


def _fmt(value) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if v == 0.0:
        return "0"
    if not math.isfinite(v):
        return str(v)
    return f"{v:.10g}"


def _number(text: str) -> Optional[float]:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


class Binder:
    """Reads and writes TOPAS-style cell text for one dataset / phase scope."""

    def __init__(self, project: Project, dataset=None, phase=None):
        self.project = project
        self.dataset = dataset
        self.phase = phase
        self._values: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------
    # Names
    # ------------------------------------------------------------------

    def full_name(self, local: str) -> str:
        """Full name of a parameter of this scope's tables."""
        if self.phase is not None and local in self.phase.parameters:
            return f"{self.dataset.id}.{self.phase.id}.{local}"
        if self.dataset is not None and local in self.dataset.parameters:
            return f"{self.dataset.id}.{local}"
        if self.phase is not None:
            return f"{self.dataset.id}.{self.phase.id}.{local}"
        if self.dataset is not None:
            return f"{self.dataset.id}.{local}"
        return local

    def resolve(self, token: str) -> Optional[str]:
        """Full name of a name typed by the user, or None when unknown."""
        token = str(token).strip()
        if "." in token:
            return token if self.project.find_parameter(token) is not None else None
        if token in self.project.named:
            return token
        if self.phase is not None and token in self.phase.parameters:
            return f"{self.dataset.id}.{self.phase.id}.{token}"
        if self.dataset is not None and token in self.dataset.parameters:
            return f"{self.dataset.id}.{token}"
        return None

    def namespace(self, expr: str) -> str:
        """Expression with every local name replaced by its full name."""

        def repl(m):
            tok = m.group(0)
            if tok in _FUNCS:
                return tok
            full = self.resolve(tok)
            if full is not None:
                return full
            if "-" in tok and "." not in tok:
                # "a-b" without spaces: a minus between two names.
                return "-".join(self.resolve(t) or t for t in tok.split("-"))
            return tok

        return _TOKEN.sub(repl, str(expr))

    def localize(self, expr: str) -> str:
        """Expression shortened back to the names the user can type here."""

        def repl(m):
            tok = m.group(0)
            if "." not in tok:
                return tok
            short = tok.rsplit(".", 1)[-1]
            return short if self.resolve(short) == tok else tok

        return _TOKEN.sub(repl, str(expr))

    # ------------------------------------------------------------------
    # Current values (derived parameters follow their expressions)
    # ------------------------------------------------------------------

    def value_of(self, full: str, default=None):
        if self._values is None:
            initial, _r, _b = self.project.flat_tables()
            for name, p in self.project.named.items():
                initial.setdefault(name, p.value)
            try:
                from pdf_fitting.fit_engine import apply_constraints

                self._values = apply_constraints(dict(initial), dict(self.project.constraints))
            except Exception:  # noqa: BLE001 - unresolved expression: show stored values
                self._values = initial
        return self._values.get(full, default)

    # ------------------------------------------------------------------
    # Cells
    # ------------------------------------------------------------------

    def binding(self, local: str) -> Tuple[str, Optional[str]]:
        """("", None) free · ("named", name) · ("expr", expression)."""
        expr = self.project.constraints.get(self.full_name(local))
        if expr is None:
            return "", None
        e = expr.strip()
        if e in self.project.named:
            return "named", e
        return "expr", e

    def display(self, local: str, p: Parameter) -> str:
        kind, what = self.binding(local)
        if kind == "named":
            return f"{what} {_fmt(self.project.named[what].value)}"
        if kind == "expr":
            value = self.value_of(self.full_name(local), p.value)
            return f"= {self.localize(what)} : {_fmt(value)}"
        return _fmt(p.value) if p.value is not None else ""

    def is_bound(self, local: str) -> bool:
        return self.binding(local)[0] != ""

    def refine_state(self, local: str, p: Parameter) -> Optional[bool]:
        """Refine flag to show; None when the parameter is derived (no flag)."""
        kind, what = self.binding(local)
        if kind == "named":
            return bool(self.project.named[what].refine)
        if kind == "expr":
            return None
        return bool(p.refine)

    def set_refine(self, local: str, p: Parameter, on: bool) -> None:
        kind, what = self.binding(local)
        if kind == "named":
            self.project.named[what].refine = bool(on)
        elif kind == "":
            p.refine = bool(on)

    def set_bounds(self, local: str, p: Parameter, lo, hi) -> None:
        kind, what = self.binding(local)
        target = self.project.named[what] if kind == "named" else p
        target.min, target.max = lo, hi

    def unbind(self, local: str) -> None:
        self.project.constraints.pop(self.full_name(local), None)
        self._values = None

    def apply(self, local: str, p: Parameter, text: Any) -> bool:
        """
        Interpret cell text for parameter `local`. Returns True when the
        project changed; raises ValueError for text it cannot read.
        """
        self._values = None
        full = self.full_name(local)

        if isinstance(text, (int, float)) and not isinstance(text, bool):
            self.unbind(local)
            p.value = float(text)
            return True

        t = str(text or "").strip()
        if t == "":
            return False

        num = _number(t)
        if num is not None:
            changed = self.is_bound(local) or p.value != num
            self.unbind(local)
            p.value = num
            return changed

        if t.startswith("="):
            expr = t[1:].split(":", 1)[0].strip()
            if not expr:
                self.unbind(local)
                return True
            if expr in self.project.named:
                self.project.constraints[full] = expr
                return True
            self._check_expression(expr)
            self.project.constraints[full] = self.namespace(expr)
            return True

        m = _NAMED_CELL.fullmatch(t)
        if m is None:
            raise ValueError(
                f"Cannot read {t!r}. Type a number, a name with an optional value "
                "(latt_a 4.71), or = expression."
            )

        name = m.group("name")
        value = _number(m.group("value")) if m.group("value") else None

        if name == local and name not in self.project.named:
            # The parameter's own name: just a value.
            self.unbind(local)
            if value is not None:
                p.value = value
            return True

        other = self.resolve(name)
        if other is not None and other not in self.project.named:
            # An existing parameter of this scope: tie to it (TOPAS: same name).
            if other == full:
                return False
            self.project.constraints[full] = other
            return True

        named = self.project.named.get(name)
        if named is None:
            if name in _FUNCS:
                raise ValueError(f"{name!r} is reserved for a function.")
            named = Parameter(value=p.value, refine=p.refine, min=p.min, max=p.max)
            self.project.named[name] = named
        if value is not None:
            named.value = value
        if m.group("fix"):
            named.refine = False
        self.project.constraints[full] = name
        p.value = named.value
        return True

    def _check_expression(self, expr: str) -> None:
        unknown = []
        for tok in _TOKEN.findall(expr):
            if tok in _FUNCS or self.resolve(tok) is not None:
                continue
            if "-" in tok and "." not in tok and all(
                self.resolve(t) is not None or _number(t) is not None for t in tok.split("-") if t
            ):
                continue
            unknown.append(tok)
        if unknown:
            raise ValueError("Unknown name(s) in expression: " + ", ".join(unknown))


def remove_named(project: Project, name: str) -> None:
    """Delete a named parameter; parameters tied to it become free (keep its value)."""
    named = project.named.pop(name, None)
    for full, expr in list(project.constraints.items()):
        if expr.strip() == name:
            project.constraints.pop(full)
            p = project.find_parameter(full)
            if p is not None and named is not None:
                p.value = named.value


def usage(project: Project, name: str) -> int:
    """Number of constraints that mention `name`."""
    pat = re.compile(rf"(?<![A-Za-z0-9_.]){re.escape(name)}(?![A-Za-z0-9_.])")
    return sum(1 for expr in project.constraints.values() if pat.search(expr))
