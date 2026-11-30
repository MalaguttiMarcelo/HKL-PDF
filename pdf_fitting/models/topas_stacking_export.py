"""
Builder stacking model <-> TOPAS generate_stack_sequences.

``topas_model_from_stack_spec`` turns the builder's stacking model into a
TopasStackModel (models/topas_stack.py), the model the TOPAS supercell PDF
engine refines and the INP writer writes.

Frames
------
The TOPAS cell keeps the cell of the source structure (a, b, al, be, ga;
c may be tilted). The builder's layer vector

    t = du a + dv b + h n          (n: unit normal of the a-b plane)

is written along the TOPAS c direction  c/|c| = ka a + kb b + kn n  as

    height = h / kn,   a_add = du - height ka,   b_add = dv - height kb

which is the same vector. Sites keep their fractional x, y; z becomes the
height (Angstrom along c) above the layer mid-plane / Get(generated_c).

Models
------
  * periodic sequence    -> cyclic transitions with probability 1
  * correlated A/B       -> A, B with P_alt / 1 - P_alt
  * generic Markov       -> one transition per state (vector of the state)
  * DIFFaX definition    -> one transition per layer, vector per 'to'
                            (a_add, b_add, z_add of each edge)

Writers
-------
  * ``write_topas_inp``  new INP (xdd skeleton) + one .inc per layer
  * ``update_topas_inp`` copy of an existing INP (e.g. the imported one)
                         with the refined prm values: everything else of
                         the file (instrument, background, ...) is kept.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from pdf_fitting.models.layer_stacking import (
    LayerStackSpec,
    build_layer_type_table,
    sequence_row_type_indices,
    stochastic_state_type_indices,
)
from pdf_fitting.models.topas_stack import (
    TopasPrm,
    TopasSite,
    TopasStackModel,
    TopasTo,
    TopasTransition,
    write_layer_sites,
    write_stacking_block,
)


def _name(text: str, fallback: str = "L") -> str:
    """A TOPAS-safe name: letters, digits and _, not starting with a digit."""
    name = re.sub(r"[^A-Za-z0-9_]", "_", str(text or "").strip())
    if not name:
        name = fallback
    if name[0].isdigit():
        name = f"{fallback}{name}"
    return name


def _fmt(value: float, digits: int = 10) -> str:
    return f"{float(value):.{digits}g}"


def _c_axis_coefficients(lattice_matrix: np.ndarray) -> Tuple[float, float, float]:
    """c/|c| = ka a + kb b + kn n (n: unit normal of a x b)."""
    va, vb, vc = (np.asarray(v, dtype=float) for v in lattice_matrix)
    n = np.cross(va, vb)
    n /= np.linalg.norm(n)
    ka, kb, kn = np.linalg.solve(np.column_stack([va, vb, n]), vc / np.linalg.norm(vc))
    return float(ka), float(kb), float(kn)


def _states(spec: LayerStackSpec, type_labels: List[str], table) -> Tuple[List[Dict[str, Any]], np.ndarray, str]:
    """[(label, layer, du, dv, h)], transition matrix and a model description."""
    model = spec.model

    if model == "generic_markov" or (model == "correlated_ab_disorder" and spec.markov_states):
        state_types = stochastic_state_type_indices(spec, table)
        states = []
        for index, state in enumerate(spec.markov_states):
            get = state.get if isinstance(state, dict) else (lambda k, d=None, s=state: getattr(s, k, d))
            states.append(
                {
                    "label": str(get("label", f"S{index}")),
                    "layer": type_labels[int(state_types[index])],
                    "du": float(get("du", 0.0)),
                    "dv": float(get("dv", 0.0)),
                    "h": float(get("h", 3.5)),
                }
            )
        matrix = np.asarray(spec.markov_transition_matrix, dtype=float)
        return states, matrix, "Generic Markov stacking"

    if model == "correlated_ab_disorder":
        state_types = stochastic_state_type_indices(spec, table)
        p = float(spec.p_alternate)
        states = [
            {"label": "A", "layer": type_labels[int(state_types[0])],
             "du": spec.state_a_du, "dv": spec.state_a_dv, "h": spec.state_a_h},
            {"label": "B", "layer": type_labels[int(state_types[1])],
             "du": spec.state_b_du, "dv": spec.state_b_dv, "h": spec.state_b_h},
        ]
        matrix = np.asarray([[1.0 - p, p], [p, 1.0 - p]], dtype=float)
        return states, matrix, "Correlated A/B stacking (P_alt)"

    from pdf_fitting.models.stacking_transitions import transitions_from_stack_spec

    transitions = transitions_from_stack_spec(spec)
    row_types = sequence_row_type_indices(spec, table)
    states = []
    for row_index, row in enumerate(spec.sequence):
        t = transitions[row_index]
        states.append(
            {
                "label": str(row.label or f"R{row_index}"),
                "layer": type_labels[int(row_types[row_index])],
                "du": float(t.du),
                "dv": float(t.dv),
                "h": float(t.h),
            }
        )
    n = len(states)
    matrix = np.zeros((n, n), dtype=float)
    for i in range(n):
        matrix[i, (i + 1) % n] = 1.0
    return states, matrix, "Periodic stacking sequence (cyclic, probability 1)"


def _layer_sites(structure, table, type_index: int, layer: str, beq: str) -> List[TopasSite]:
    """Sites of one layer type in the source cell (z: Angstrom along c / generated c)."""
    frac = np.asarray(structure.frac_coords, dtype=float)
    c_len = float(structure.lattice.c)
    idx = list(table.sites(type_index))
    zrel = np.array([frac[i, 2] - table.site_offsets[type_index, i] for i in idx])
    mid = 0.5 * (float(zrel.min()) + float(zrel.max())) if zrel.size else 0.0
    out: List[TopasSite] = []
    used = set()
    for k, site_index in enumerate(idx):
        site = structure[int(site_index)]
        z_angstrom = (zrel[k] - mid) * c_len
        base = _name(f"{layer}_{getattr(site, 'label', '') or f'{site.species_string}{site_index}'}")
        species = list(site.species.items())
        for m, (specie, occupancy) in enumerate(species):
            label = base if len(species) == 1 else f"{base}_{m + 1}"
            suffix = 2
            while label in used:
                label = f"{base}_{suffix}"
                suffix += 1
            used.add(label)
            element = getattr(specie, "symbol", str(specie))
            x = round(float(frac[site_index, 0]) % 1.0, 8) % 1.0
            y = round(float(frac[site_index, 1]) % 1.0, 8) % 1.0
            out.append(
                TopasSite(
                    label=label, element=element, layer=layer,
                    x=_fmt(x, 8), y=_fmt(y, 8),
                    z=f"{z_angstrom:.6f}/Get(generated_c)",
                    occ=_fmt(float(occupancy), 6), beq=beq,
                )
            )
    return out


def topas_model_from_stack_spec(
    *,
    structure,
    stack_spec: LayerStackSpec,
    number_of_layers: int = 50,
    number_of_sequences: Optional[int] = None,
    seed: int = 12345,
    biso_by_element: bool = True,
) -> TopasStackModel:
    """
    The builder stacking model as a TopasStackModel (cell of ``structure``).
    beq of the sites: ``biso_<El>`` (the program's names) or ``B_<layer>``.
    """
    spec = stack_spec.normalized()
    table = build_layer_type_table(spec, structure.frac_coords)
    type_labels = [_name(label, "L") if label else "Lall" for label in table.labels]
    lat = np.asarray(structure.lattice.matrix, dtype=float)
    ka, kb, kn = _c_axis_coefficients(lat)
    L = structure.lattice

    model = TopasStackModel()
    model.cell = {"a": "a", "b": "b", "al": "alpha", "be": "beta", "ga": "gamma"}
    model.prms = [
        TopasPrm("a", float(L.a), "", True, 0.9 * float(L.a), 1.1 * float(L.a)),
        TopasPrm("b", float(L.b), "", True, 0.9 * float(L.b), 1.1 * float(L.b)),
        TopasPrm("alpha", float(L.alpha), "", False),
        TopasPrm("beta", float(L.beta), "", False),
        TopasPrm("gamma", float(L.gamma), "", False),
    ]
    model.seed = int(seed)
    model.stacks_per_sequence = int(number_of_layers)
    model.notes.append("Exported from the HKL-PDF crystallite builder.")

    diffax = None
    if getattr(spec, "diffax", None):
        from pdf_fitting.models.diffax_stacking import DiffaxModel

        diffax = DiffaxModel.from_any(spec.diffax)
        if diffax is not None and diffax.validate():
            diffax = None

    used_layers: List[str] = []
    if diffax is not None:
        # Transition-dependent vectors: one TOPAS transition per DIFFaX layer,
        # the vector of every edge on its 'to' (a_add, b_add, z_add).
        label_of = {l.name: (_name(l.layer_type, "L") if l.layer_type else "Lall") for l in diffax.layers}
        for v in diffax.variables:
            model.prms.append(TopasPrm(v.name, float(v.value), "", False, v.minimum, v.maximum))
        for p in diffax.parameters:
            if model.prm(p.name) is None:
                model.prms.append(TopasPrm(p.name, float(p.value), "", bool(p.refine), p.minimum, p.maximum))
        for layer in diffax.layers:
            tr = TopasTransition(name=_name(layer.name, "S"), layer=label_of[layer.name], height="0")
            for t in diffax.edges():
                if t.source != layer.name:
                    continue
                if diffax.frame == "c_axis":
                    a_add, b_add, z_add = str(t.dx), str(t.dy), str(t.h)
                else:  # heights along the layer normal
                    hc = f"({t.h})/{_fmt(kn)}"
                    a_add = f"({t.dx}) - {hc}*{_fmt(ka)}" if abs(ka) > 1e-12 else str(t.dx)
                    b_add = f"({t.dy}) - {hc}*{_fmt(kb)}" if abs(kb) > 1e-12 else str(t.dy)
                    z_add = hc if abs(kn - 1.0) > 1e-12 else str(t.h)
                tr.to.append(TopasTo(target=_name(t.target, "S"), probability=str(t.probability),
                                     a_add=a_add, b_add=b_add, z_add=z_add))
            model.transitions.append(tr)
            if tr.layer not in used_layers:
                used_layers.append(tr.layer)
        if diffax.start_layer:
            model.start = _name(diffax.start_layer, "S")
        description = "DIFFaX / TOPAS transitions"
    else:
        states, matrix, description = _states(spec, type_labels, table)
        names = [_name(s["label"], "S") for s in states]
        seen: Dict[str, int] = {}
        for i, n in enumerate(names):
            seen[n] = seen.get(n, 0) + 1
            if seen[n] > 1:
                names[i] = f"{n}_{seen[n]}"
        for name, state in zip(names, states):
            h = max(float(state["h"]), 1.0e-3)
            height = h / kn
            a_add = float(state["du"]) - height * ka
            b_add = float(state["dv"]) - height * kb
            model.prms.append(TopasPrm(f"du_{name}", a_add, "", True, -0.5, 0.5))
            model.prms.append(TopasPrm(f"dv_{name}", b_add, "", True, -0.5, 0.5))
            model.prms.append(TopasPrm(f"h_{name}", height, "", True, max(0.5 * height, 0.1), 1.5 * height))
        n = len(states)
        for i in range(n):
            tr = TopasTransition(name=names[i], layer=states[i]["layer"], height=f"h_{names[i]}")
            for j in range(n):
                if matrix[i, j] > 0.0:
                    pname = f"P_{names[i]}_{names[j]}"
                    model.prms.append(TopasPrm(pname, float(matrix[i, j]), "", False))
                    tr.to.append(TopasTo(target=names[j], probability=pname,
                                         a_add=f"du_{names[i]}", b_add=f"dv_{names[i]}"))
            model.transitions.append(tr)
            if tr.layer not in used_layers:
                used_layers.append(tr.layer)
        if spec.model == "periodic_sequence":
            model.start = names[0]
    if number_of_sequences is None:
        number_of_sequences = 1 if (spec.model == "periodic_sequence" and diffax is None) else max(
            1, int(getattr(spec, "ensemble_samples", 50) or 50))
    model.number_of_sequences = int(number_of_sequences)

    for layer in used_layers:
        type_index = type_labels.index(layer)
        model.sites.extend(
            _layer_sites(structure, table, type_index, layer, "" if biso_by_element else f"B_{layer}")
        )
        if not biso_by_element:
            model.prms.append(TopasPrm(f"B_{layer}", 1.0, "", True, 0.0, 10.0))
    if biso_by_element:
        for s in model.sites:
            s.beq = f"biso_{s.element}"
    model.notes.append(description)
    return model


# ----------------------------------------------------------------------
# INP writers
# ----------------------------------------------------------------------
def _stem_path(path: str) -> Tuple[str, str, str]:
    path = os.path.abspath(path)
    if not path.lower().endswith(".inp"):
        path += ".inp"
    folder = os.path.dirname(path)
    stem = os.path.splitext(os.path.basename(path))[0].replace(".", "p")  # TOPAS cuts at the first dot
    return os.path.join(folder, stem + ".inp"), folder, stem


def write_topas_inp(
    model: TopasStackModel,
    path: str,
    *,
    values: Optional[Mapping[str, Any]] = None,
    data_file: str = "your_data.xye",
    title: str = "",
    run_number: int = 0,
) -> List[str]:
    """
    New TOPAS INP (xdd skeleton) with the stacking model and one .inc per
    layer. ``values`` (e.g. refined parameters) replace the prm values.
    Returns the written paths, the .inp first.
    """
    import copy

    model = copy.deepcopy(model)
    for p in model.prms:
        if values and p.name in values and not p.is_equation:
            try:
                p.value = float(values[p.name])
            except (TypeError, ValueError):
                pass
    # #list grid functions are not written: their prms get the value of the
    # current grid point (run_number).
    if model.lists:
        vals = model.values(values or {}, run_number=int(run_number))
        for p in model.prms:
            if p.is_equation and any(re.search(rf"\b{re.escape(n)}\s*\(", p.expression) for n in model.lists):
                p.expression, p.value, p.refine = "", float(vals.get(p.name, 0.0)), False
        model.lists = {}
    path, folder, stem = _stem_path(path)
    out: List[str] = []
    w = out.append
    w("'=======================================================================")
    w(f"' {title or stem}")
    w("' TOPAS stacking-fault model written by HKL-PDF.")
    w("' Same model as the HKL-PDF TOPAS-supercell PDF refinement:")
    w("'   cell a, b, al, be, ga of the str (c may be tilted),")
    w("'   c = Get(generated_c) = mean thickness of the sequences.")
    w("' Complete the xdd block (instrument, background, wavelength).")
    w("'=======================================================================")
    w("")
    w("iters 100000")
    w("do_errors")
    w("")
    w(f"seed {int(model.seed)}")
    w("")
    w(f"xdd \"{data_file}\"")
    w("   ' Placeholder instrument (Cu Ka1, Gaussian peaks): replace with yours,")
    w("   ' or use 'Update TOPAS INP' on your own INP to keep its instrument.")
    w("   lam ymin_on_ymax 0.0001 la 1 lo 1.540596 lh 1e-6")
    w("   x_calculation_step 0.002")
    w("   gauss_fwhm @ 0.05 min 0.001 max 2")
    w("   bkg @ 0 0 0 0 0 0")
    w("")
    w("   str")
    w(f"      phase_name \"{_name(stem, 'P')}\"")
    w("      space_group P1")
    w("")
    # Cell: a prm used only as a cell value is written as a named value of
    # the keyword ("a a_PBB 39.1 min .. max .."); single-letter program
    # names (a, b, alpha, ...) get a _cell suffix in the file.
    reserved = {"a", "b", "c", "al", "be", "ga", "alpha", "beta", "gamma"}
    cell_prm_names = set()
    for key in ("a", "b", "al", "be", "ga"):
        expr = "".join(str(model.cell.get(key, "90")).split())
        p = model.prm(expr)
        if p is not None and not p.is_equation:
            name = f"{expr}_cell" if expr in reserved else expr
            lim = "".join(f" {k} {v:.10g}" for k, v in (("min", p.minimum), ("max", p.maximum)) if v is not None)
            w(f"      {key} {'' if p.refine else '!'}{name} {p.value:.10g}{lim}")
            cell_prm_names.add(expr)
            continue
        try:
            float(expr)
            w(f"      {key} {expr}")
        except ValueError:
            w(f"      {key} = {expr};")
    w("")
    model.prms = [p for p in model.prms if p.name not in cell_prm_names]
    out.extend(write_stacking_block(model))
    w("")
    beqs = sorted({str(s.beq) for s in model.sites})
    w("      ' Biso of the sites (TOPAS beq)")
    declared = {p.name for p in model.prms}
    for b in beqs:
        if re.fullmatch(r"[A-Za-z_]\w*", b) and b not in declared:
            w(f"      prm {b} 1 min 0 max 10")
    inc_paths = []
    for layer in model.layer_names:
        inc_name = f"{stem}_layer_{_name(layer)}.inc"
        inc_paths.append((layer, os.path.join(folder, inc_name)))
        w(f"      #include \"{inc_name}\"")
    w("")
    w("      prm s_stack 1e-6 min 1e-15")
    w("      scale = s_stack / (Nv Nstr);")
    w("")
    w(f"      Out_CIF_STR({stem}_generated.cif)")
    w("")
    os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out))
    written = [path]
    for layer, inc in inc_paths:
        lines = [f"'  Layer {layer}: z = height (Angstrom along c) / Get(generated_c)"]
        lines += write_layer_sites(model, layer)
        with open(inc, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        written.append(inc)
    return written


_NUM = r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?(?:`[^\s;]*)?"


def update_topas_inp(source: str, path: str, values: Mapping[str, Any],
                     number_of_sequences: Optional[int] = None,
                     stacks_per_sequence: Optional[int] = None) -> str:
    """
    Copy ``source`` to ``path`` with new values of named parameters
    (``prm [!]name value`` and ``keyword [!]name value``), and optionally new
    number_of_sequences / number_of_stacks_per_sequence. Everything else is
    kept, so the instrument and background of the original file stay.
    """
    with open(source, "r", encoding="utf-8", errors="replace", newline="") as fh:
        text = fh.read()  # keep the line endings of the original
    for name, value in values.items():
        try:
            v = float(value)
        except (TypeError, ValueError):
            continue
        # "prm !name 1.2`_0.3" / "a a_PBB 39.1": the name follows a keyword on
        # the same line; table rows of the .out (C_matrix "name  19:") start
        # with the name and are left alone.
        pat = re.compile(
            rf"(?m)(^[ \t]*[^\s'][^\n]*?[ \t])([!@]?){re.escape(name)}([ \t]+)({_NUM})(?![\w.:])"
        )
        text = pat.sub(lambda m: f"{m.group(1)}{m.group(2)}{name}{m.group(3)}{v:.10g}", text)
    if number_of_sequences is not None:
        text = re.sub(r"(number_of_sequences\s+(?:[!@]?[A-Za-z_]\w*\s+)?)(\d+)",
                      lambda m: f"{m.group(1)}{int(number_of_sequences)}", text)
    if stacks_per_sequence is not None:
        text = re.sub(r"(number_of_stacks_per_sequence\s+(?:[!@]?[A-Za-z_]\w*\s+)?)(\d+)",
                      lambda m: f"{m.group(1)}{int(stacks_per_sequence)}", text)
    path, _folder, _stem = _stem_path(path)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)
    return path


def write_topas_stacking_input(
    *,
    structure,
    stack_spec: LayerStackSpec,
    path: str,
    number_of_layers: int = 50,
    number_of_sequences: Optional[int] = None,
    seed: int = 12345,
    data_file: str = "your_data.xye",
    title: str = "",
) -> List[str]:
    """Builder button: TOPAS INP + layer .inc files of the builder's model."""
    spec = stack_spec.normalized()
    if not spec.enabled:
        raise ValueError("Enable periodic layer stacking first.")
    model = topas_model_from_stack_spec(
        structure=structure,
        stack_spec=spec,
        number_of_layers=number_of_layers,
        number_of_sequences=number_of_sequences,
        seed=seed,
        biso_by_element=False,
    )
    return write_topas_inp(model, path, data_file=data_file, title=title)
