"""
TOPAS ``generate_stack_sequences`` stacking model, 100 % TOPAS semantics.

The model is stored in TOPAS terms so that an INP can be read, used for a
PDF refinement and written back without translation:

    transition <name>  use_layer <layer>  height <h>
        to <target> = <probability>;
            a_add / b_add  (fractional, relative to the previous layer)
            ta / tb        (fractional, absolute)
            z_add          (Angstrom, added to the height)
            tz             (Angstrom, absolute)
    site <label> x .. y .. z = <frac of Get(generated_c)>; occ <El> ..
         beq .. layer <layer>

Generation rules (verified against TOPAS 7 output, see
``tests/test_topas_stack.py`` and the notes in topas_supercell_pdf.py):

    * the layer of state t is placed, then the next state u is drawn from the
      row of t; the in-plane position of the next layer is
          s_{k+1} = s_k + (a_add, b_add)   or   (ta, tb) when given
      and its height  z_{k+1} = z_k + height(t) + z_add(t -> u)
    * every sequence of number_of_stacks_per_sequence layers is placed in
      ONE cell whose c = Get(generated_c) = mean thickness of all sequences
      (thickness = sum of the heights, plus the z_add of internal edges);
      al, be, ga are those of the str (c may be tilted)
    * the cell is periodic along c with no in-plane shift across the seam
    * the pattern is the average over number_of_sequences sequences

Expressions use the TOPAS syntax (``^``, implicit multiplication, Sqrt, Ln,
Get(generated_c), #list functions of Run_Number, ...).
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np


# ----------------------------------------------------------------------
# expressions
# ----------------------------------------------------------------------
_FUNCTIONS = {
    "sqrt": math.sqrt,
    "exp": math.exp,
    "ln": math.log,
    "log": math.log10,
    "abs": abs,
    "min": min,
    "max": max,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "mod": math.fmod,
    "floor": math.floor,
    "ceil": math.ceil,
    "round": round,
    "if": lambda c, a, b: a if c else b,
    "gauss": lambda x0, fwhm: 1.0,  # only used by instrument terms
}
_CONSTANTS = {"pi": math.pi, "deg": math.pi / 180.0, "rad": 180.0 / math.pi}

_TOKEN = re.compile(
    r"\s*(?:"
    r"(?P<num>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?)"
    r"|(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<op>\*\*|==|!=|<=|>=|&&|\|\||[-+*/^(),<>!])"
    r")"
)


class ExpressionError(ValueError):
    pass


def _strip_value(token: str) -> str:
    """'39.15`_0.02_LIMIT_MIN_1' -> '39.15'."""
    return str(token).split("`", 1)[0].strip()


def translate_expression(expr: Any) -> str:
    """TOPAS expression -> Python expression (names lower-cased for functions)."""
    text = _strip_value(str(expr)).strip().rstrip(";").strip()
    text = re.sub(r"\bGet\s*\(\s*generated_c\s*\)", "generated_c", text, flags=re.I)
    text = re.sub(r"\bRun_Number\b", "Run_Number", text)
    pos = 0
    out: List[str] = []
    prev = None  # kind of the previous token: 'operand', 'func', 'op', '('
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m or m.end() == pos:
            if text[pos:].strip() == "":
                break
            raise ExpressionError(f"Cannot read expression {expr!r} at {text[pos:]!r}")
        pos = m.end()
        if m.group("num") is not None:
            if prev in ("operand", ")"):
                out.append("*")
            out.append(m.group("num"))
            prev = "operand"
        elif m.group("name") is not None:
            name = m.group("name")
            nxt = text[pos:].lstrip()[:1]
            if prev in ("operand", ")"):
                out.append("*")
            if nxt == "(":
                out.append(f"_f_{name.lower()}")
                prev = "func"
            else:
                low = name.lower()
                out.append(f"_c_{low}" if low in _CONSTANTS else name)
                prev = "operand"
        else:
            op = m.group("op")
            if op == "(":
                if prev in ("operand", ")"):
                    out.append("*")
                out.append("(")
                prev = "("
            elif op == ")":
                out.append(")")
                prev = ")"
            elif op == "^":
                out.append("**")
                prev = "op"
            elif op == "&&":
                out.append(" and ")
                prev = "op"
            elif op == "||":
                out.append(" or ")
                prev = "op"
            elif op == "!":
                out.append(" not ")
                prev = "op"
            else:
                out.append(op)
                prev = "op"
    return "".join(out)


_COMPILED: Dict[str, Any] = {}


def expression_names(expr: Any) -> List[str]:
    """Parameter names used by a TOPAS expression (functions/constants excluded)."""
    try:
        py = translate_expression(expr)
    except ExpressionError:
        return []
    names = re.findall(r"(?<![\w.])([A-Za-z_][A-Za-z0-9_]*)", py)
    return [n for n in dict.fromkeys(names) if not n.startswith(("_f_", "_c_"))]


def evaluate_expression(expr: Any, values: Mapping[str, Any]) -> float:
    """Evaluate a TOPAS expression with the given parameter values."""
    if isinstance(expr, (int, float, np.floating, np.integer)):
        return float(expr)
    text = _strip_value(str(expr))
    try:
        return float(text)
    except ValueError:
        pass
    code = _COMPILED.get(text)
    if code is None:
        py = translate_expression(text)
        try:
            code = compile(py, "<topas>", "eval")
        except SyntaxError as exc:
            raise ExpressionError(f"Cannot read expression {expr!r}: {exc}") from None
        _COMPILED[text] = code
    env: Dict[str, Any] = {"__builtins__": {}}
    for k, f in _FUNCTIONS.items():
        env[f"_f_{k}"] = f
    for k, v in _CONSTANTS.items():
        env[f"_c_{k}"] = v
    lists = values.get("__lists__") if isinstance(values, Mapping) else None
    if lists:
        for lname, arr in lists.items():
            env[f"_f_{lname.lower()}"] = (lambda a: (lambda i: float(a[int(i) % len(a)])))(arr)
    try:
        return float(eval(code, env, _ValueView(values)))  # noqa: S307 - restricted namespace
    except NameError as exc:
        raise ExpressionError(f"{expr!r}: {exc}") from None
    except ZeroDivisionError:
        raise ExpressionError(f"{expr!r}: division by zero") from None


class _ValueView(dict):
    """Name lookup for eval (case-sensitive, like TOPAS)."""

    def __init__(self, values: Mapping[str, Any]):
        super().__init__()
        self._v = values
        self._lc = None

    def __missing__(self, key):
        # TOPAS names are case-sensitive (b_PBB and B_PBB are different).
        if key in self._v:
            return float(self._v[key])
        raise KeyError(key)  # eval then tries the globals (functions)


def _is_number(text: Any) -> bool:
    try:
        float(_strip_value(str(text)))
        return True
    except ValueError:
        return False


# ----------------------------------------------------------------------
# model
# ----------------------------------------------------------------------
@dataclass
class TopasPrm:
    """TOPAS ``prm``: a value (refinable unless fixed) or an equation."""

    name: str
    value: float = 0.0
    expression: str = ""          # "= expr;" parameters (dependent)
    refine: bool = False
    minimum: Optional[float] = None
    maximum: Optional[float] = None

    @property
    def is_equation(self) -> bool:
        return bool(self.expression.strip())


@dataclass
class TopasTo:
    target: str
    probability: str = "1"
    a_add: Optional[str] = None
    b_add: Optional[str] = None
    z_add: Optional[str] = None
    ta: Optional[str] = None
    tb: Optional[str] = None
    tz: Optional[str] = None


@dataclass
class TopasTransition:
    name: str
    layer: str = ""
    height: str = "0"
    to: List[TopasTo] = field(default_factory=list)


@dataclass
class TopasSite:
    """One site line of a layer. z is a fraction of Get(generated_c) (TOPAS)."""

    label: str
    element: str
    layer: str
    x: str = "0"
    y: str = "0"
    z: str = "0"
    occ: str = "1"
    beq: str = "1"


@dataclass
class TopasStackModel:
    transitions: List[TopasTransition] = field(default_factory=list)
    sites: List[TopasSite] = field(default_factory=list)
    prms: List[TopasPrm] = field(default_factory=list)
    cell: Dict[str, str] = field(
        default_factory=lambda: {"a": "a", "b": "b", "al": "alpha", "be": "beta", "ga": "gamma"}
    )
    number_of_sequences: int = 50
    stacks_per_sequence: int = 50
    seed: int = 12345
    start: str = ""               # user_defined_starting_transition
    lists: Dict[str, List[float]] = field(default_factory=dict)   # #list columns
    source: str = ""
    # Explicit sequences (TOPAS save_sequences_as_strs): list of state-name
    # lists. When present they replace the random generation.
    fixed_sequences: Optional[List[List[str]]] = None
    notes: List[str] = field(default_factory=list)

    # -------------------------------------------------------------- io
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "TopasStackModel":
        if isinstance(raw, TopasStackModel):
            return raw
        if isinstance(raw, str):
            import json

            raw = json.loads(raw)
        tr = [
            TopasTransition(
                name=str(t["name"]),
                layer=str(t.get("layer", "")),
                height=str(t.get("height", "0")),
                to=[TopasTo(**{k: v for k, v in d.items() if k in TopasTo.__dataclass_fields__}) for d in t.get("to", [])],
            )
            for t in raw.get("transitions", [])
        ]
        sites = [TopasSite(**{k: v for k, v in d.items() if k in TopasSite.__dataclass_fields__}) for d in raw.get("sites", [])]
        prms = [TopasPrm(**{k: v for k, v in d.items() if k in TopasPrm.__dataclass_fields__}) for d in raw.get("prms", [])]
        return cls(
            transitions=tr,
            sites=sites,
            prms=prms,
            cell=dict(raw.get("cell") or cls().cell),
            number_of_sequences=int(raw.get("number_of_sequences", 50)),
            stacks_per_sequence=int(raw.get("stacks_per_sequence", 50)),
            seed=int(raw.get("seed", 12345)),
            start=str(raw.get("start", "") or ""),
            lists={k: list(map(float, v)) for k, v in (raw.get("lists") or {}).items()},
            source=str(raw.get("source", "") or ""),
            fixed_sequences=raw.get("fixed_sequences"),
            notes=list(raw.get("notes") or []),
        )

    # -------------------------------------------------------------- structure
    @property
    def state_names(self) -> List[str]:
        return [t.name for t in self.transitions]

    @property
    def layer_names(self) -> List[str]:
        out: List[str] = []
        for t in self.transitions:
            if t.layer not in out:
                out.append(t.layer)
        return out

    def sites_of(self, layer: str) -> List[TopasSite]:
        return [s for s in self.sites if s.layer == layer]

    def prm(self, name: str) -> Optional[TopasPrm]:
        for p in self.prms:
            if p.name == name:
                return p
        return None

    def expressions(self) -> List[str]:
        """Every expression of the stacking model (cell, transitions, sites)."""
        out = list(self.cell.values())
        for t in self.transitions:
            out.append(t.height)
            for d in t.to:
                out.extend(v for v in (d.probability, d.a_add, d.b_add, d.z_add, d.ta, d.tb, d.tz) if v is not None)
        for s in self.sites:
            out.extend([s.x, s.y, s.z, s.occ, s.beq])
        return [str(e) for e in out]

    def used_prm_names(self) -> List[str]:
        """prms the stacking model depends on (through equations too)."""
        known = {p.name: p for p in self.prms}
        todo = [n for e in self.expressions() for n in expression_names(e)]
        used: List[str] = []
        while todo:
            n = todo.pop()
            if n in used or n not in known:
                continue
            used.append(n)
            if known[n].is_equation:
                todo.extend(expression_names(known[n].expression))
        return used

    def prune_unused_prms(self) -> None:
        """Drop prms of the rest of the INP (instrument, background, ...)."""
        used = set(self.used_prm_names()) | {"Nstr", "Nv"}
        self.prms = [p for p in self.prms if p.name in used]
        names = {p.name for p in self.prms}
        lists = set()
        for p in self.prms:
            if p.is_equation:
                lists.update(n for n in re.findall(r"([A-Za-z_]\w*)\s*\(", p.expression) if n in self.lists)
        for e in self.expressions():
            lists.update(n for n in re.findall(r"([A-Za-z_]\w*)\s*\(", str(e)) if n in self.lists)
        self.lists = {k: v for k, v in self.lists.items() if k in lists}
        _ = names

    def grid_points(self) -> int:
        """Number of #list grid points (Run_Number 0 .. n-1); 0 without #list."""
        return max((len(v) for v in self.lists.values()), default=0)

    def list_driven_prms(self) -> List[str]:
        """Equation prms that read a #list column directly (e.g. P_alt, f_slip)."""
        out = []
        for p in self.prms:
            if p.is_equation and any(n in self.lists for n in re.findall(r"([A-Za-z_]\w*)\s*\(", p.expression)):
                out.append(p.name)
        return out

    def sequence_prms(self) -> List[str]:
        """
        Independent prms that set the stacking probabilities (directly or
        through equation prms), e.g. P_alt, f_slip. They pick the random
        sequences, so Rwp is a staircase in them: grid-search, don't refine.
        """
        eqs = {p.name: p.expression for p in self.prms if p.is_equation}
        free = {p.name for p in self.prms if not p.is_equation}
        seen, out = set(), []
        todo = [str(d.probability) for t in self.transitions for d in t.to]
        while todo:
            for name in re.findall(r"[A-Za-z_]\w*", todo.pop()):
                if name in seen:
                    continue
                seen.add(name)
                if name in eqs:
                    todo.append(eqs[name])
                elif name in free:
                    out.append(name)
        return [p.name for p in self.prms if p.name in out]

    def refinable_prms(self) -> List[TopasPrm]:
        return [p for p in self.prms if p.refine and not p.is_equation]

    def validate(self) -> List[str]:
        problems: List[str] = []
        names = self.state_names
        if not names:
            return ["No transitions defined."]
        if len(set(names)) != len(names):
            problems.append("Transition names must be unique.")
        for t in self.transitions:
            if not t.to:
                problems.append(f"Transition {t.name} has no 'to'.")
            for d in t.to:
                if d.target not in names:
                    problems.append(f"{t.name}: 'to {d.target}' is not a transition.")
            if not self.sites_of(t.layer):
                problems.append(f"Layer {t.layer!r} (transition {t.name}) has no sites.")
        return problems

    # -------------------------------------------------------------- values
    def values(
        self,
        parameters: Optional[Mapping[str, Any]] = None,
        generated_c: Optional[float] = None,
        run_number: int = 0,
    ) -> Dict[str, Any]:
        """
        All prm values: refinable/fixed values (overridden by ``parameters``)
        then the equations, resolved in dependency order.
        """
        parameters = parameters or {}
        vals: Dict[str, Any] = {
            "__lists__": self.lists,
            "Run_Number": float(run_number),
            "Nstr": float(self.number_of_sequences),
            "Nv": float(self.stacks_per_sequence),
        }
        for p in self.prms:
            if p.is_equation:
                continue
            v = parameters.get(p.name, p.value)
            try:
                vals[p.name] = float(v)
            except (TypeError, ValueError):
                vals[p.name] = float(p.value)
        for k, v in parameters.items():
            if k not in vals and isinstance(v, (int, float, np.floating)):
                vals[k] = float(v)
        if generated_c is not None:
            vals["generated_c"] = float(generated_c)
        pending = [p for p in self.prms if p.is_equation]
        for _ in range(len(pending) + 1):
            if not pending:
                break
            rest = []
            for p in pending:
                try:
                    vals[p.name] = evaluate_expression(p.expression, vals)
                except ExpressionError:
                    rest.append(p)
            if len(rest) == len(pending):
                break
            pending = rest
        return vals

    def evaluate(self, expr: Any, values: Mapping[str, Any]) -> float:
        return evaluate_expression(expr, values)

    def probability_matrix(self, values: Mapping[str, Any]) -> np.ndarray:
        names = self.state_names
        P = np.zeros((len(names), len(names)))
        for i, t in enumerate(self.transitions):
            for d in t.to:
                P[i, names.index(d.target)] += evaluate_expression(d.probability, values)
        return P

    def start_index(self, P: np.ndarray) -> int:
        """user_defined_starting_transition, else the most probable state."""
        if self.start in self.state_names:
            return self.state_names.index(self.start)
        n = P.shape[0]
        rows = P / np.maximum(P.sum(axis=1, keepdims=True), 1e-300)
        try:
            w, v = np.linalg.eig(rows.T)
            k = int(np.argmin(np.abs(w - 1.0)))
            pi = np.abs(np.real(v[:, k]))
            return int(np.argmax(pi))
        except np.linalg.LinAlgError:
            return 0 if n else -1


# ----------------------------------------------------------------------
# TOPAS INP reader
# ----------------------------------------------------------------------
_BUILTIN_MACROS = {
    # topas.inc
    ("transition", 3): (["t", "l", "h"], "transition t use_layer l height = h;"),
    ("transition", 2): (["l", "h"], "transition l use_layer l height = h;"),
}


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    out = []
    for line in text.splitlines():
        res, in_str = [], False
        for ch in line:
            if ch == '"':
                in_str = not in_str
            if ch == "'" and not in_str:
                break
            res.append(ch)
        out.append("".join(res))
    return "\n".join(out)


def _expand_includes(path: str, seen: Optional[set] = None, depth: int = 0) -> str:
    seen = seen if seen is not None else set()
    path = os.path.abspath(path)
    if path in seen or depth > 20:
        return ""
    seen.add(path)
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        text = _strip_comments(fh.read())
    base = os.path.dirname(path)

    def repl(m):
        name = m.group(1).strip().strip('"')
        cand = os.path.join(base, name)
        if os.path.isfile(cand):
            return _expand_includes(cand, seen, depth + 1)
        return ""  # library include (TOPAS dir) - not needed for stacking

    return re.sub(r"(?im)^[ \t]*#include[ \t]+(\S+)[ \t]*$", repl, text)


def _matching(text: str, i: int, open_ch: str, close_ch: str) -> int:
    """Index of the bracket closing the one at text[i]."""
    depth = 0
    for k in range(i, len(text)):
        if text[k] == open_ch:
            depth += 1
        elif text[k] == close_ch:
            depth -= 1
            if depth == 0:
                return k
    raise ValueError(f"Unbalanced {open_ch}{close_ch}")


def _split_args(text: str) -> List[str]:
    out, depth, cur = [], 0, []
    for ch in text:
        if ch in "({":
            depth += 1
        elif ch in ")}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur).strip())
    return out


def _extract_macros(text: str) -> Tuple[str, Dict[Tuple[str, int], Tuple[List[str], str]]]:
    macros: Dict[Tuple[str, int], Tuple[List[str], str]] = {}
    out = []
    pos = 0
    pat = re.compile(r"\bmacro\s+&?\s*([A-Za-z_]\w*)\s*(\([^)]*\))?\s*\{")
    while True:
        m = pat.search(text, pos)
        if not m:
            out.append(text[pos:])
            break
        out.append(text[pos:m.start()])
        brace = m.end() - 1
        end = _matching(text, brace, "{", "}")
        body = text[brace + 1:end]
        args = []
        if m.group(2):
            args = [a.replace("&", "").strip() for a in m.group(2)[1:-1].split(",") if a.strip()]
        macros[(m.group(1).lower(), len(args))] = (args, body)
        pos = end + 1
    return "".join(out), macros


def _expand_macros(text: str, macros, rounds: int = 8) -> str:
    allm = dict(_BUILTIN_MACROS)
    allm.update(macros)
    no_arg = {k[0]: v[1] for k, v in allm.items() if k[1] == 0}
    with_arg = {k for k in allm if k[1] > 0}
    for _ in range(rounds):
        changed = False
        # macros with arguments: Name( ... )
        res, pos = [], 0
        pat = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
        while True:
            m = pat.search(text, pos)
            if not m:
                res.append(text[pos:])
                break
            name = m.group(1).lower()
            paren = m.end() - 1
            try:
                close = _matching(text, paren, "(", ")")
            except ValueError:
                res.append(text[pos:])
                break
            args = _split_args(text[paren + 1:close])
            key = (name, len(args))
            if key in with_arg:
                params, body = allm[key]
                for p, a in sorted(zip(params, args), key=lambda pa: -len(pa[0])):
                    body = re.sub(rf"(?<![\w#]){re.escape(p)}(?!\w)", a, body)
                body = body.replace("##", "")
                res.append(text[pos:m.start()])
                res.append(" " + body + " ")
                pos = close + 1
                changed = True
            else:
                res.append(text[pos:m.end()])
                pos = m.end()
        text = "".join(res)
        if no_arg:
            def repl(m):
                return " " + no_arg[m.group(0).lower()] + " "

            new = re.sub(
                r"(?<![\w.])(" + "|".join(re.escape(k) for k in sorted(no_arg, key=len, reverse=True)) + r")(?![\w(])",
                repl,
                text,
                flags=re.I,
            )
            if new != text:
                text = new
                changed = True
        if not changed:
            break
    return text


_TOK = re.compile(r'"[^"]*"|[{}();=,]|[^\s{}();=,]+')


class _Tokens:
    def __init__(self, text: str):
        self.t = _TOK.findall(text)
        self.i = 0

    def peek(self, k: int = 0) -> str:
        j = self.i + k
        return self.t[j] if j < len(self.t) else ""

    def next(self) -> str:
        tok = self.peek()
        self.i += 1
        return tok

    def done(self) -> bool:
        return self.i >= len(self.t)

    def equation(self) -> str:
        """After '=': tokens up to ';' (joined)."""
        parts = []
        depth = 0
        while not self.done():
            tok = self.next()
            if tok == ";" and depth == 0:
                break
            if tok == "(":
                depth += 1
            elif tok == ")":
                depth -= 1
            parts.append(tok)
        return " ".join(parts)

    def skip_block(self) -> None:
        depth = 0
        while not self.done():
            tok = self.next()
            if tok == "{":
                depth += 1
            elif tok == "}":
                depth -= 1
                if depth <= 0:
                    return


_PRM_ATTRS = {"min", "max", "del", "update", "stop_when", "val_on_continue", "lo", "hi"}


def _read_value(tok: _Tokens) -> Tuple[Optional[str], str, bool]:
    """
    TOPAS value forms after a keyword:
        value | @ value | ! value | name value | !name value | = expr ; | name
    Returns (name or None, value-or-expression, is_equation). A bare name
    (no value) is a reference to a prm: (name, "", False).
    """
    nxt = tok.peek()
    if nxt == "=":
        tok.next()
        return None, tok.equation(), True
    if _is_number(nxt):
        return None, _strip_value(tok.next()), False
    if nxt in ("", "{", "}", "(", ")", ";", ","):
        return None, "", False
    cand = tok.next()
    fixed = cand.startswith("!")
    clean = cand.lstrip("!@")
    if clean == "":
        if tok.peek() == "=":
            tok.next()
            return None, tok.equation(), True
        if _is_number(tok.peek()):
            return None, _strip_value(tok.next()), False
        return None, "", False
    if _is_number(clean):
        return None, _strip_value(clean), False
    name = ("!" if fixed else "") + clean
    if tok.peek() == "=":
        tok.next()
        return name, tok.equation(), True
    if _is_number(tok.peek()):
        return name, _strip_value(tok.next()), False
    return name, "", False


def _register_prm(model: TopasStackModel, name: Optional[str], value: str, is_eq: bool) -> Optional[str]:
    """Named value -> prm. Returns the expression to use (name or value)."""
    if not name:
        return value
    fixed = name.startswith("!")
    clean = name.lstrip("!@")
    if not clean:
        return value
    if value == "" and not is_eq:
        return clean  # reference to a prm declared elsewhere
    existing = model.prm(clean)
    if existing is None:
        if is_eq:
            model.prms.append(TopasPrm(clean, 0.0, value, False))
        else:
            try:
                v = float(value) if value != "" else 0.0
            except ValueError:
                v = 0.0
            model.prms.append(TopasPrm(clean, v, "", not fixed))
    return clean


def _skip_prm_attributes(tok: _Tokens, prm: Optional[TopasPrm]) -> None:
    while tok.peek().lower() in _PRM_ATTRS:
        kw = tok.next().lower()
        if tok.peek() == "=":
            tok.next()
            tok.equation()
            continue
        val = tok.next()
        if prm is not None and _is_number(val):
            if kw == "min":
                prm.minimum = float(_strip_value(val))
            elif kw == "max":
                prm.maximum = float(_strip_value(val))


def read_topas_stacking(path: str, run_number: int = 0) -> TopasStackModel:
    """
    Read the stacking part of a TOPAS INP: prms, #list grids, the str cell,
    generate_stack_sequences and the layer sites (``#include`` files are read).
    """
    text = _expand_includes(path)
    text, macros = _extract_macros(text)
    model = TopasStackModel(source=os.path.abspath(path))
    model.prms = []

    # #list grids
    def list_repl(m):
        names = m.group(1).split()
        rows = [r.split() for r in m.group(2).strip().splitlines() if r.strip()]
        cols = list(zip(*rows)) if rows else [[] for _ in names]
        for n, col in zip(names, cols):
            try:
                model.lists[n] = [float(_strip_value(x)) for x in col]
            except ValueError:
                pass
        return " "

    text = re.sub(r"#list\s+([^\n{]+?)\s*\{([^}]*)\}", list_repl, text)
    text = re.sub(r"(?m)^[ \t]*#.*$", " ", text)  # other preprocessor lines
    text = _expand_macros(text, macros)

    tok = _Tokens(text)
    current_site: Optional[TopasSite] = None
    in_gss = 0
    current_tr: Optional[TopasTransition] = None
    current_to: Optional[TopasTo] = None
    cell_keys = {"a": "a", "b": "b", "al": "al", "be": "be", "ga": "ga"}
    pending_mixed: List[TopasSite] = []
    in_str = False

    def finish_site():
        nonlocal current_site, pending_mixed
        if current_site is not None:
            for s in [current_site] + pending_mixed:
                if s.layer:
                    model.sites.append(s)
        current_site = None
        pending_mixed = []

    while not tok.done():
        t = tok.next()
        low = t.lower()
        if low in ("prm", "local"):
            finish_site()
            raw = tok.next()
            fixed = raw.startswith("!")
            name = raw.lstrip("!@")
            if tok.peek() == "=":
                tok.next()
                expr = tok.equation()
                p = model.prm(name)
                if p is None:
                    p = TopasPrm(name, 0.0, expr, False)
                    model.prms.append(p)
                else:
                    p.expression, p.refine = expr, False
                _skip_prm_attributes(tok, p)
            else:
                val = tok.next() if _is_number(tok.peek()) else "0"
                p = model.prm(name)
                if p is None:
                    p = TopasPrm(name, float(_strip_value(val)), "", not fixed and low == "prm")
                    model.prms.append(p)
                _skip_prm_attributes(tok, p)
            continue
        if low == "seed":
            if _is_number(tok.peek()):
                model.seed = int(float(_strip_value(tok.next())))
            continue
        if low == "generate_stack_sequences":
            finish_site()
            if tok.peek() == "{":
                tok.next()
                in_gss = 1
            continue
        if in_gss:
            if t == "{":
                in_gss += 1
                continue
            if t == "}":
                in_gss -= 1
                if in_gss == 0:
                    current_tr = current_to = None
                continue
            if low in ("number_of_sequences", "number_of_stacks_per_sequence"):
                name, val, is_eq = _read_value(tok)
                try:
                    n = int(round(evaluate_expression(val, model.values())))
                except ExpressionError:
                    n = 50
                if low == "number_of_sequences":
                    model.number_of_sequences = n
                else:
                    model.stacks_per_sequence = n
                if name:
                    clean = name.lstrip("!@")
                    if model.prm(clean) is None:
                        model.prms.append(TopasPrm(clean, float(n), "", False))
                continue
            if low == "transition":
                current_tr = TopasTransition(name=tok.next())
                model.transitions.append(current_tr)
                current_to = None
                continue
            if low == "use_layer" and current_tr is not None:
                current_tr.layer = tok.next()
                continue
            if low == "height" and current_tr is not None:
                name, val, is_eq = _read_value(tok)
                current_tr.height = _register_prm(model, name, val, is_eq)
                continue
            if low == "to" and current_tr is not None:
                target = tok.next()
                name, val, is_eq = _read_value(tok)
                current_to = TopasTo(target=target, probability=_register_prm(model, name, val, is_eq))
                current_tr.to.append(current_to)
                continue
            if low in ("a_add", "b_add", "z_add", "ta", "tb", "tz") and current_to is not None:
                name, val, is_eq = _read_value(tok)
                setattr(current_to, low, _register_prm(model, name, val, is_eq))
                continue
            if low == "user_defined_starting_transition":
                model.start = tok.next()
                continue
            if low == "n":
                _read_value(tok)
                continue
            if tok.peek() == "{":
                tok.skip_block()
            continue
        if low == "str":
            finish_site()
            in_str = True
            continue
        if low in cell_keys and current_site is None and in_str:
            name, val, is_eq = _read_value(tok)
            expr = _register_prm(model, name, val, is_eq)
            model.cell[cell_keys[low]] = expr
            continue
        if low == "site":
            finish_site()
            current_site = TopasSite(label=tok.next(), element="", layer="")
            continue
        if current_site is not None:
            if low in ("x", "y", "z"):
                name, val, is_eq = _read_value(tok)
                setattr(current_site, low, _register_prm(model, name, val, is_eq))
                continue
            if low == "occ":
                element = re.sub(r"[^A-Za-z].*$", "", tok.next())
                name, val, is_eq = _read_value(tok)
                occ = _register_prm(model, name, val, is_eq)
                if not current_site.element:
                    current_site.element, current_site.occ = element, occ
                else:  # mixed site: one more species on the same position
                    s = TopasSite(**asdict(current_site))
                    s.label = f"{current_site.label}_{element}"
                    s.element, s.occ = element, occ
                    pending_mixed.append(s)
                continue
            if low in ("beq", "biso"):
                name, val, is_eq = _read_value(tok)
                b = _register_prm(model, name, val, is_eq)
                current_site.beq = b
                for s in pending_mixed:
                    s.beq = b
                continue
            if low == "layer":
                lay = tok.next()
                current_site.layer = lay
                for s in pending_mixed:
                    s.layer = lay
                continue
            if low == "num_posns":
                tok.next()
                continue
            if low in ("xdd", "hkl_is", "xdd_is", "dummy_str", "pdf_data"):
                finish_site()
                in_str = False
                continue
            if low in ("adps", "u11", "u22", "u33", "u12", "u13", "u23", "rand_xyz"):
                _read_value(tok)
                continue
            # anything else ends the site
            finish_site()
            continue
    finish_site()

    # beq written as a bare name refers to a prm (e.g. beq = B_PBB;)
    used = {s.layer for s in model.sites}
    for t in model.transitions:
        if not t.layer:
            t.layer = t.name
    missing = [t.layer for t in model.transitions if t.layer not in used]
    if missing:
        model.notes.append("Layers without sites: " + ", ".join(sorted(set(missing))))
    model.cell.pop("c", None)
    for key, default in (("a", "a"), ("b", "b"), ("al", "90"), ("be", "90"), ("ga", "90")):
        if key not in model.cell or model.cell[key] in ("", None):
            model.cell[key] = default
    model.sites = [s for s in model.sites if s.layer in {t.layer for t in model.transitions}]
    model.prune_unused_prms()
    return model


def read_topas_sequences(path: str) -> List[Tuple[float, List[Tuple[str, float, float, float]]]]:
    """
    TOPAS ``save_sequences_as_strs`` file -> [(c, [(layer, sx, sy, sz), ...]), ...]
    (sz is a fraction of that str's c).
    """
    text = open(path, "r", encoding="utf-8", errors="replace").read()
    blocks = re.split(r"\bstr\b[^\n]*", text)[1:]
    out = []
    num = r"\(\s*([^()]*(?:\([^()]*\)[^()]*)*)\s*\)"
    for b in blocks:
        m = re.search(r"(?m)^\s*c\s+([-\d.eE]+)", b)
        if not m:
            continue
        c = float(m.group(1))
        rows = []
        for sm in re.finditer(r"Stack_(\w+)\s*\(\s*" + num + r"\s*,\s*" + num + r"\s*,\s*" + num + r"\s*\)", b):
            vals = [evaluate_expression(sm.group(k).replace("=", ""), {}) for k in (2, 3, 4)]
            rows.append((sm.group(1), *vals))
        out.append((c, rows))
    return out


# ----------------------------------------------------------------------
# TOPAS INP writer
# ----------------------------------------------------------------------
def _fmt(v: Any) -> str:
    if isinstance(v, (float, int, np.floating)):
        return f"{float(v):.10g}"
    return str(v)


def _value_text(expr: Optional[str]) -> str:
    """'0.5' -> '0.5', expression -> '= expr;'."""
    if expr is None:
        return ""
    text = str(expr).strip()
    if _is_number(text):
        return text
    return f"= {text};"


def write_stacking_block(model: TopasStackModel, indent: str = "      ") -> List[str]:
    """prm declarations + generate_stack_sequences block + c, as INP lines."""
    i1, i2, i3 = indent, indent + "   ", indent + "      "
    lines: List[str] = []
    for p in model.prms:
        if p.name in ("Nstr", "Nv"):
            continue
        if p.is_equation:
            lines.append(f"{i1}prm !{p.name} = {p.expression};")
        else:
            lim = "".join(f" {k} {v:.10g}" for k, v in (("min", p.minimum), ("max", p.maximum)) if v is not None)
            lines.append(f"{i1}prm {'' if p.refine else '!'}{p.name} {p.value:.10g}{lim}")
    lines.append("")
    lines.append(f"{i1}generate_stack_sequences")
    lines.append(f"{i1}{{")
    lines.append(f"{i2}number_of_sequences Nstr {int(model.number_of_sequences)}")
    lines.append(f"{i2}number_of_stacks_per_sequence Nv {int(model.stacks_per_sequence)}")
    if model.start:
        lines.append(f"{i2}user_defined_starting_transition {model.start}")
    for t in model.transitions:
        lines.append("")
        h = _value_text(t.height)
        lines.append(f"{i2}transition {t.name} use_layer {t.layer} height {h}")
        for d in t.to:
            lines.append(f"{i3}to {d.target} = {str(d.probability).strip()};")
            parts = []
            for key in ("a_add", "b_add", "z_add", "ta", "tb", "tz"):
                v = getattr(d, key)
                if v is not None and str(v).strip() != "":
                    parts.append(f"{key} = {str(v).strip()};")
            if parts:
                lines.append(f"{i3}   " + " ".join(parts))
    lines.append(f"{i1}}}")
    lines.append(f"{i1}c = Get(generated_c);")
    return lines


def write_layer_sites(model: TopasStackModel, layer: str, indent: str = "      ") -> List[str]:
    lines = []
    for s in model.sites_of(layer):
        lines.append(
            f"{indent}site {s.label} num_posns 0 x {_value_text(s.x)} y {_value_text(s.y)} "
            f"z {_value_text(s.z)} occ {s.element} {_value_text(s.occ)} beq {_value_text(s.beq)} layer {s.layer}"
        )
    return lines
