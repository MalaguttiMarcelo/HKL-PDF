"""
DIFFaX / TOPAS-style stacking definition.

The user describes the stacking like in DIFFaX or a TOPAS
``generate_stack_sequences`` block:

    layers       A, A0, B, B0 ...        (each one a layer type, "" = whole CIF)
    transitions  A -> B  probability "P_alt*f_slip"
                         dx "dx_AB"  dy "dy_AB"  h "h_AB"
    variables    P_alt = 0.98 (grid 0.5..1 step 0.01), f_slip = 0.85 ...

Probabilities are expressions of the grid variables; dx/dy/h are expressions
of the grid variables and of the phase parameters (refinable, like TOPAS
``prm``).

The existing engine is a Markov chain whose *current state* emits the
translation to the next layer. A transition-dependent model is mapped onto it
exactly with one state per transition ("edge" i -> j):

    state (i -> j): layer type of layer i, emits t_ij
    P[(i -> j) -> (j -> k)] = p_jk

Translation frames
------------------
normal  t = dx a + dy b + h n          (n: unit normal of the layer plane)
c_axis  t = dx a + dy b + h c/|c|      (TOPAS: heights along the tilted c axis)
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

STATE_PREFIX = "dfx"
_NAME = re.compile(r"[^A-Za-z0-9]+")
_IDENT = re.compile(r"(?<![\w.])([A-Za-z_][A-Za-z0-9_]*(?:-[A-Za-z0-9_]+)*)(?![\w(])")
_FUNCS = {"abs", "min", "max", "sqrt", "log", "log10", "exp"}


def _safe(name: str) -> str:
    return _NAME.sub("_", str(name)).strip("_") or "L"


def _evaluate(expr: Any, values: Mapping[str, Any]) -> float:
    from pdf_fitting.fit_engine import _safe_eval_expr

    if isinstance(expr, (int, float)):
        return float(expr)
    text = str(expr).strip()
    if not text:
        return 0.0
    try:
        return float(text)
    except ValueError:
        pass
    return float(_safe_eval_expr(text, dict(values)))


def expression_names(expr: Any) -> List[str]:
    """Identifiers used by an expression (functions excluded)."""
    text = str(expr or "")
    try:
        float(text)
        return []
    except ValueError:
        pass
    return [n for n in _IDENT.findall(text) if n not in _FUNCS]


@dataclass
class DiffaxLayer:
    name: str = "A"
    layer_type: str = ""          # LayerStackSpec.layer_types label; "" = whole structure

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "DiffaxLayer":
        return cls(name=str(d.get("name", "A")), layer_type=str(d.get("layer_type", "") or ""))


@dataclass
class DiffaxTransition:
    source: str = "A"
    target: str = "A"
    probability: str = "1"
    dx: str = "0"
    dy: str = "0"
    h: str = "3.5"

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "DiffaxTransition":
        return cls(**{k: str(d.get(k, getattr(cls(), k))) for k in ("source", "target", "probability", "dx", "dy", "h")})


@dataclass
class DiffaxVariable:
    """Grid variable (TOPAS ``#list`` grid); probabilities may only use these."""

    name: str = "P_alt"
    value: float = 0.5
    scan: bool = False
    minimum: float = 0.0
    maximum: float = 1.0
    step: float = 0.05

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "DiffaxVariable":
        return cls(
            name=str(d.get("name", "P")),
            value=float(d.get("value", 0.5)),
            scan=bool(d.get("scan", False)),
            minimum=float(d.get("minimum", 0.0)),
            maximum=float(d.get("maximum", 1.0)),
            step=float(d.get("step", 0.05)),
        )

    def grid_values(self) -> np.ndarray:
        if not self.scan:
            return np.asarray([self.value], float)
        lo, hi = sorted((float(self.minimum), float(self.maximum)))
        step = max(abs(float(self.step)), 1e-9)
        n = int(np.floor((hi - lo) / step + 1e-9)) + 1
        vals = lo + step * np.arange(n)
        if abs(vals[-1] - hi) > 1e-9:
            vals = np.append(vals, hi)
        return np.round(vals, 10)


@dataclass
class DiffaxParameter:
    """TOPAS ``prm``: a phase parameter used by dx / dy / h (created when missing)."""

    name: str = "dx_AB"
    value: float = 0.0
    refine: bool = False
    minimum: Optional[float] = None
    maximum: Optional[float] = None

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "DiffaxParameter":
        def opt(x):
            try:
                return None if x is None or x == "" else float(x)
            except (TypeError, ValueError):
                return None

        return cls(
            name=str(d.get("name", "p")),
            value=float(d.get("value", 0.0) or 0.0),
            refine=bool(d.get("refine", False)),
            minimum=opt(d.get("minimum")),
            maximum=opt(d.get("maximum")),
        )


@dataclass
class DiffaxModel:
    layers: List[DiffaxLayer] = field(default_factory=list)
    transitions: List[DiffaxTransition] = field(default_factory=list)
    variables: List[DiffaxVariable] = field(default_factory=list)
    parameters: List[DiffaxParameter] = field(default_factory=list)
    frame: str = "normal"          # "normal" | "c_axis"
    start_layer: str = ""

    # ------------------------------------------------------------------
    # (de)serialisation
    # ------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_any(cls, raw: Any) -> Optional["DiffaxModel"]:
        if raw is None or raw == "" or raw == {}:
            return None
        if isinstance(raw, DiffaxModel):
            return raw
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except ValueError:
                return None
        if not isinstance(raw, Mapping) or not raw.get("layers"):
            return None
        return cls(
            layers=[DiffaxLayer.from_dict(d) for d in raw.get("layers", [])],
            transitions=[DiffaxTransition.from_dict(d) for d in raw.get("transitions", [])],
            variables=[DiffaxVariable.from_dict(d) for d in raw.get("variables", [])],
            parameters=[DiffaxParameter.from_dict(d) for d in raw.get("parameters", [])],
            frame=str(raw.get("frame", "normal") or "normal"),
            start_layer=str(raw.get("start_layer", "") or ""),
        )

    # ------------------------------------------------------------------
    # structure
    # ------------------------------------------------------------------
    @property
    def layer_names(self) -> List[str]:
        return [l.name for l in self.layers]

    def variable_values(self, overrides: Optional[Mapping[str, float]] = None) -> Dict[str, float]:
        out = {v.name: float(v.value) for v in self.variables}
        out.update({k: float(v) for k, v in (overrides or {}).items()})
        return out

    def edges(self) -> List[DiffaxTransition]:
        """Transitions between known layers (one Markov state each)."""
        names = set(self.layer_names)
        return [t for t in self.transitions if t.source in names and t.target in names]

    def edge_uid(self, t: DiffaxTransition) -> str:
        i = self.layer_names.index(t.source)
        j = self.layer_names.index(t.target)
        return f"{STATE_PREFIX}{i}_{j}_{_safe(t.source)}_{_safe(t.target)}"

    def vector_classes(self) -> Dict[str, str]:
        """
        Edge uid -> uid of the first edge with the same (dx, dy, h) expressions.

        Such states always emit the same stacking vector, so pair geometry only
        needs one coefficient column per class (16 TOPAS D023 states -> 4).
        """
        first: Dict[Tuple[str, str, str], str] = {}
        out: Dict[str, str] = {}
        for t in self.edges():
            key = tuple("".join(str(x).split()) for x in (t.dx, t.dy, t.h))
            uid = self.edge_uid(t)
            out[uid] = first.setdefault(key, uid)
        return out

    def validate(self, values: Optional[Mapping[str, float]] = None, tol: float = 1e-6) -> List[str]:
        """Problems of the definition (empty when usable)."""
        problems: List[str] = []
        names = self.layer_names
        if not names:
            return ["Define at least one layer."]
        if len(set(names)) != len(names):
            problems.append("Layer names must be unique.")
        seen = set()
        for t in self.transitions:
            if t.source not in names or t.target not in names:
                problems.append(f"Transition {t.source} -> {t.target}: unknown layer.")
            if (t.source, t.target) in seen:
                problems.append(f"Transition {t.source} -> {t.target} is defined twice.")
            seen.add((t.source, t.target))
        var_names = {v.name for v in self.variables}
        for t in self.transitions:
            for n in expression_names(t.probability):
                if n not in var_names:
                    problems.append(
                        f"Probability of {t.source} -> {t.target} uses '{n}', which is not a grid variable."
                    )
        if problems:
            return problems
        try:
            _, P = self.probability_matrix(values)
        except Exception as exc:  # noqa: BLE001
            return [f"Probability: {exc}"]
        for i, name in enumerate(names):
            s = float(P[i].sum())
            if np.any(P[i] < -tol):
                problems.append(f"Layer {name}: negative probability.")
            reachable = any(t.target == name for t in self.transitions) or name == self.start_name()
            if reachable and abs(s - 1.0) > tol:
                problems.append(f"Probabilities from {name} add up to {s:.4g}, not 1.")
        return problems

    def start_name(self) -> str:
        if self.start_layer in self.layer_names:
            return self.start_layer
        return self.layer_names[0] if self.layers else ""

    def probability_matrix(self, values: Optional[Mapping[str, float]] = None) -> Tuple[List[str], np.ndarray]:
        names = self.layer_names
        vals = self.variable_values(values)
        P = np.zeros((len(names), len(names)))
        for t in self.edges():
            P[names.index(t.source), names.index(t.target)] = _evaluate(t.probability, vals)
        return names, P

    # ------------------------------------------------------------------
    # compile onto the generic Markov engine
    # ------------------------------------------------------------------
    def compile(
        self,
        values: Optional[Mapping[str, float]] = None,
        parameters: Optional[Mapping[str, Any]] = None,
        lattice: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        """
        Edge states, their transition matrix and start state for the
        generic Markov engine (``model = "generic_markov"``).
        """
        names, P = self.probability_matrix(values)
        edges = self.edges()
        if not edges:
            raise ValueError("Define at least one transition.")
        layer_type = {l.name: l.layer_type for l in self.layers}
        try:
            vectors = self.state_vectors({**(parameters or {}), **self.variable_values(values)}, lattice)
        except Exception:  # noqa: BLE001 - parameters not known yet: neutral vectors
            vectors = {self.edge_uid(t): (0.0, 0.0, 3.5) for t in edges}
        states = []
        for t in edges:
            uid = self.edge_uid(t)
            du, dv, h = vectors[uid]
            states.append(
                {"uid": uid, "label": f"{t.source}->{t.target}", "layer_type": layer_type.get(t.source, ""),
                 "du": du, "dv": dv, "h": max(h, 1e-6)}
            )
        n = len(edges)
        T = np.zeros((n, n))
        for a, ta in enumerate(edges):
            j = names.index(ta.target)
            for b, tb in enumerate(edges):
                if tb.source == ta.target:
                    T[a, b] = P[j, names.index(tb.target)]
        # Dead ends (no outgoing transition from the target): stay put.
        for a in range(n):
            s = T[a].sum()
            T[a] = T[a] / s if s > 0 else np.eye(n)[a]
        start = self.start_name()
        start_edges = [a for a, t in enumerate(edges) if t.source == start] or [0]
        return {
            "markov_states": states,
            "markov_transition_matrix": T.round(12).tolist(),
            "markov_start_state": int(start_edges[0]),
        }

    def state_vectors(
        self,
        parameters: Mapping[str, Any],
        lattice: Optional[Sequence[float]] = None,
    ) -> Dict[str, Tuple[float, float, float]]:
        """{edge uid: (du, dv, h_normal)} from the current parameters."""
        # Only the names the expressions use (parameter tables are large).
        values = {p.name: float(p.value) for p in self.parameters}
        for name in self.parameter_names():
            if name in parameters and _is_number(parameters[name]):
                values[name] = float(parameters[name])
        for v in self.variables:
            if v.name in parameters and _is_number(parameters[v.name]):
                values[v.name] = float(parameters[v.name])
            values.setdefault(v.name, float(v.value))
        ka = kb = 0.0
        kn = 1.0
        if self.frame == "c_axis" and lattice is not None:
            ka, kb, kn = c_axis_coefficients(lattice)
        out = {}
        for t in self.edges():
            dx = _evaluate(t.dx, values)
            dy = _evaluate(t.dy, values)
            h = _evaluate(t.h, values)
            out[self.edge_uid(t)] = (dx + h * ka, dy + h * kb, h * kn)
        return out

    def state_parameters(
        self,
        parameters: Mapping[str, Any],
        lattice: Optional[Sequence[float]] = None,
    ) -> Dict[str, float]:
        """stack_state_<uid>_du/dv/h for the engine."""
        out = {}
        for uid, (du, dv, h) in self.state_vectors(parameters, lattice).items():
            out[f"stack_state_{uid}_du"] = du
            out[f"stack_state_{uid}_dv"] = dv
            out[f"stack_state_{uid}_h"] = max(h, 1e-6)
        return out

    def parameter_names(self) -> List[str]:
        """Phase parameters used by dx/dy/h (TOPAS prm), grid variables excluded."""
        var_names = {v.name for v in self.variables}
        out: List[str] = [p.name for p in self.parameters if p.name not in var_names]
        for t in self.transitions:
            for e in (t.dx, t.dy, t.h):
                for n in expression_names(e):
                    if n not in var_names and n not in out:
                        out.append(n)
        return out

    # ------------------------------------------------------------------
    # grid (TOPAS #list grid of the scanned variables)
    # ------------------------------------------------------------------
    def grid_points(self) -> List[Dict[str, float]]:
        scanned = [v for v in self.variables if v.scan]
        if not scanned:
            return [self.variable_values()]
        axes = [v.grid_values() for v in scanned]
        mesh = np.meshgrid(*axes, indexing="ij")
        points = []
        for combo in zip(*(m.ravel() for m in mesh)):
            points.append(self.variable_values({v.name: float(x) for v, x in zip(scanned, combo)}))
        return points

    def grid_candidates(self, maximum: int = 100000) -> List[Tuple[Dict[str, float], np.ndarray]]:
        """(variable values, edge transition matrix) of every valid grid point."""
        out = []
        for values in self.grid_points():
            if self.validate(values):
                continue
            out.append((values, np.asarray(self.compile(values)["markov_transition_matrix"], float)))
            if len(out) >= maximum:
                break
        return out

    # ------------------------------------------------------------------
    # text view
    # ------------------------------------------------------------------
    def syntax(self) -> str:
        lines = ["' DIFFaX / TOPAS-style stacking definition",
                 f"' frame: {'heights along c (TOPAS)' if self.frame == 'c_axis' else 'heights along the layer normal'}"]
        for v in self.variables:
            grid = f"   ' grid {v.minimum:g} .. {v.maximum:g} step {v.step:g}" if v.scan else ""
            lines.append(f"prm {'' if v.scan else '!'}{v.name} {v.value:g}{grid}")
        declared = {p.name: p for p in self.parameters}
        for name in self.parameter_names():
            p = declared.get(name)
            if p is None:
                lines.append(f"prm {name}   ' undeclared: value from the phase parameters")
            else:
                lim = "".join(
                    f" {k} {v:g}" for k, v in (("min", p.minimum), ("max", p.maximum)) if v is not None
                )
                lines.append(f"prm {'' if p.refine else '!'}{p.name} {p.value:g}{lim}")
        lines.append("generate_stack_sequences")
        lines.append("{")
        for layer in self.layers:
            outs = [t for t in self.edges() if t.source == layer.name]
            lt = f"   ' layer type {layer.layer_type}" if layer.layer_type else ""
            lines.append(f"   Transition({layer.name}){lt}")
            for t in outs:
                lines.append(f"      to {t.target} = {t.probability};")
                lines.append(f"         a_add = {t.dx}; b_add = {t.dy}; z_add = {t.h};")
        lines.append("}")
        return "\n".join(lines)


def _is_number(v: Any) -> bool:
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def lattice_matrix(a, b, c, alpha, beta, gamma) -> np.ndarray:
    al, be, ga = np.radians([alpha, beta, gamma])
    va = np.array([a, 0.0, 0.0])
    vb = np.array([b * np.cos(ga), b * np.sin(ga), 0.0])
    cx = c * np.cos(be)
    cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    cz = np.sqrt(max(c * c - cx * cx - cy * cy, 0.0))
    return np.array([va, vb, [cx, cy, cz]])


def c_axis_coefficients(lattice: Sequence[float]) -> Tuple[float, float, float]:
    """c/|c| = ka a + kb b + kn n  (n: unit normal of the a-b plane)."""
    a, b, _c, al, be, ga = (float(x) for x in lattice)
    M = lattice_matrix(a, b, 1.0, al, be, ga)
    n = np.cross(M[0], M[1])
    n /= np.linalg.norm(n)
    ka, kb, kn = np.linalg.solve(np.column_stack([M[0], M[1], n]), M[2])
    return float(ka), float(kb), float(kn)


def lattice_from(parameters: Mapping[str, Any], fallback: Sequence[float]) -> Tuple[float, ...]:
    keys = ("a", "b", "c", "alpha", "beta", "gamma")
    out = []
    for k, f in zip(keys, fallback):
        try:
            out.append(float(parameters.get(k, f)))
        except (TypeError, ValueError):
            out.append(float(f))
    return tuple(out)


def topas_d023_template() -> DiffaxModel:
    """TOPAS ModelD023: A/B height states x slip/S0 interfaces."""
    layers = [DiffaxLayer(n) for n in ("A", "A0", "B", "B0")]
    tr = []
    for src in ("A", "A0", "B", "B0"):
        same, other = ("A", "B") if src.startswith("A") else ("B", "A")
        hh = "h_AB" if src.startswith("A") else "h_BA"
        dx = "dx_AB" if src.startswith("A") else "dx_BA"
        dy = "dy_AB" if src.startswith("A") else "dy_BA"
        tr += [
            DiffaxTransition(src, other, "P_alt*f_slip", dx, dy, hh),
            DiffaxTransition(src, other + "0", "P_alt*(1-f_slip)", "0", "0", hh),
            DiffaxTransition(src, same, "(1-P_alt)*f_slip", dx, dy, hh),
            DiffaxTransition(src, same + "0", "(1-P_alt)*(1-f_slip)", "0", "0", hh),
        ]
    return DiffaxModel(
        layers=layers,
        transitions=tr,
        variables=[
            DiffaxVariable("P_alt", 0.98, True, 0.5, 1.0, 0.01),
            DiffaxVariable("f_slip", 0.85, True, 0.0, 1.0, 0.05),
        ],
        parameters=[
            DiffaxParameter("dx_AB", 0.043690, True, -0.2, 0.2),
            DiffaxParameter("dy_AB", -0.001730, True, -0.2, 0.2),
            DiffaxParameter("dx_BA", -0.034908, True, -0.2, 0.2),
            DiffaxParameter("dy_BA", 0.010222, True, -0.2, 0.2),
            DiffaxParameter("h_AB", 3.583354, True, 3.0, 4.5),
            DiffaxParameter("h_BA", 4.102324, True, 3.0, 4.5),
        ],
        frame="c_axis",
        start_layer="A",
    )


def two_layer_random_template() -> DiffaxModel:
    """DIFFaX classic: two layers, random A/B with one probability."""
    return DiffaxModel(
        layers=[DiffaxLayer("A"), DiffaxLayer("B")],
        transitions=[
            DiffaxTransition("A", "A", "1-p_AB", "0", "0", "h"),
            DiffaxTransition("A", "B", "p_AB", "dx", "dy", "h"),
            DiffaxTransition("B", "A", "p_AB", "-dx", "-dy", "h"),
            DiffaxTransition("B", "B", "1-p_AB", "0", "0", "h"),
        ],
        variables=[DiffaxVariable("p_AB", 0.5, True, 0.0, 1.0, 0.05)],
        parameters=[
            DiffaxParameter("dx", 0.0, True, -0.5, 0.5),
            DiffaxParameter("dy", 0.0, True, -0.5, 0.5),
            DiffaxParameter("h", 3.6, True, 3.0, 4.5),
        ],
        frame="normal",
        start_layer="A",
    )
