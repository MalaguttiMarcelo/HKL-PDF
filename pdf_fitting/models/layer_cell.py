"""
Orthogonal layer cell for layer stacking.

A layered structure (COF, graphite, ...) is often given in a cell whose c
axis is tilted (alpha, beta != 90) and whose layers may cross the z = 0/1
boundary. For stacking it is simpler to work with ONE layer in an orthogonal
cell:

    x || a,   y in the a-b plane (perpendicular to a),   z || a x b

    a' = |a|
    b' = |b| sin(gamma)            (area of the a-b mesh / |a|)
    c' = layer thickness along the normal + padding
    alpha' = beta' = gamma' = 90

The atomic geometry of the layer is kept exactly (rotation only).

The CIF is never modified. The layer cell is stored in the stacking
specification as a recipe (source-site indices, their c-image shifts and the
padding) and rebuilt from the source structure by every stacking backend:

    LayerStackSpec.layer_cell = {
        "enabled": True,
        "site_indices": [...],   # sites of the source structure
        "c_shifts": [...],       # integer c images making the layer contiguous
        "padding": 0.0,          # Angstrom added to c' (half below, half above)
        "bond_tolerance": 1.2,   # only used to find the layer
    }

The phase lattice parameters (a, b, c, alpha, beta, gamma, those of the
source cell) are mapped onto the layer cell by map_parameters():
a' follows a, b' follows b sin(gamma); c' and the angles are fixed.
"""

from __future__ import annotations

import functools

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


DEFAULT_BOND_TOLERANCE = 1.20
MINIMUM_C = 0.5  # Angstrom; c' of a perfectly flat layer without padding

LATTICE_KEYS = ("a", "b", "c", "alpha", "beta", "gamma")

# Public methods of the stacked models whose first argument is the parameter
# dictionary.
_PARAMETER_METHODS = (
    "evaluate",
    "build_warren_plot",
    "build_local_trends",
    "compute_isotropic_shape_factor",
    "build_shape_factor_directions",
    "build_pdf_tick_data",
)


# ---------------------------------------------------------------- spec


def normalize_layer_cell(value: Any) -> Dict[str, Any]:
    """Clean layer-cell dict; {} when disabled or invalid."""
    if not isinstance(value, Mapping):
        return {}

    if not bool(value.get("enabled", False)):
        return {}

    try:
        sites = [int(i) for i in value.get("site_indices", []) or []]
    except (TypeError, ValueError):
        return {}

    if not sites:
        return {}

    shifts_raw = value.get("c_shifts", None) or []
    try:
        shifts = [int(round(float(s))) for s in shifts_raw]
    except (TypeError, ValueError):
        shifts = []
    if len(shifts) != len(sites):
        shifts = [0] * len(sites)

    try:
        padding = max(0.0, float(value.get("padding", 0.0) or 0.0))
    except (TypeError, ValueError):
        padding = 0.0

    try:
        tolerance = float(value.get("bond_tolerance", DEFAULT_BOND_TOLERANCE))
    except (TypeError, ValueError):
        tolerance = DEFAULT_BOND_TOLERANCE

    return {
        "enabled": True,
        "site_indices": sites,
        "c_shifts": shifts,
        "padding": padding,
        "bond_tolerance": tolerance,
    }


def layer_cell_enabled(value: Any) -> bool:
    return bool(normalize_layer_cell(value))


# ------------------------------------------------------- layer detection


def _covalent_radius(site) -> float:
    from pymatgen.analysis.molecule_structure_comparator import CovalentRadius

    try:
        element = max(site.species.items(), key=lambda kv: kv[1])[0]
        symbol = getattr(element, "symbol", str(element))
    except Exception:  # noqa: BLE001
        symbol = str(getattr(site, "species_string", ""))
    return float(CovalentRadius.radius.get(symbol, 1.5))


def layer_frame(lattice_matrix) -> np.ndarray:
    """Rows: x || a, y in the a-b plane, z || a x b."""
    a_vec, b_vec, _c_vec = np.asarray(lattice_matrix, dtype=float).reshape(3, 3)
    ex = a_vec / np.linalg.norm(a_vec)
    ez = np.cross(a_vec, b_vec)
    ez /= np.linalg.norm(ez)
    ey = np.cross(ez, ex)
    return np.vstack([ex, ey, ez])


def find_bonded_layers(
    structure,
    bond_tolerance: float = DEFAULT_BOND_TOLERANCE,
) -> List[Dict[str, Any]]:
    """
    Split the structure into covalently bonded layers.

    Two atoms are bonded when d < bond_tolerance * (r_cov,i + r_cov,j),
    periodic images included. Every connected component is one layer; its
    atoms get the integer c shift that makes the layer contiguous (layers
    crossing the z = 0/1 boundary are unwrapped).

    Returns the layers sorted by mean height along the layer normal:

        {"site_indices": [...], "c_shifts": [...], "height": float,
         "thickness": float, "composition": str}

    Raises RuntimeError when an atom is bonded to its own image along c
    (the structure is connected along c, i.e. not made of 2D layers).
    """
    n = len(structure)
    if n == 0:
        return []

    radii = np.array([_covalent_radius(site) for site in structure])
    r_max = 2.0 * float(radii.max()) * float(bond_tolerance)

    centers, points, images, distances = structure.get_neighbor_list(r_max)

    neighbors: List[List[Tuple[int, int]]] = [[] for _ in range(n)]
    for i, j, image, d in zip(centers, points, images, distances):
        i, j = int(i), int(j)
        if 0.1 < d < bond_tolerance * (radii[i] + radii[j]):
            neighbors[i].append((j, int(round(image[2]))))

    c_shift: Dict[int, int] = {}
    components: List[List[int]] = []

    for seed in range(n):
        if seed in c_shift:
            continue
        c_shift[seed] = 0
        component = [seed]
        stack = [seed]
        while stack:
            i = stack.pop()
            for j, dc in neighbors[i]:
                target = c_shift[i] + dc
                if j not in c_shift:
                    c_shift[j] = target
                    component.append(j)
                    stack.append(j)
                elif c_shift[j] != target:
                    raise RuntimeError(
                        f"Atoms {i + 1} and {j + 1} are bonded across layers: "
                        "the structure is connected along c (not 2D layers), "
                        "or the bond tolerance is too large."
                    )
        components.append(sorted(component))

    lattice = np.asarray(structure.lattice.matrix, dtype=float)
    frame = layer_frame(lattice)
    cart = np.asarray(structure.cart_coords, dtype=float)

    layers = []
    for component in components:
        idx = np.asarray(component, dtype=np.int64)
        shifts = np.asarray([c_shift[i] for i in component], dtype=np.int64)
        local = (cart[idx] + shifts[:, None] * lattice[2]) @ frame.T
        z = local[:, 2]

        counts: Dict[str, int] = {}
        for i in component:
            symbol = str(getattr(structure[int(i)].specie, "symbol", structure[int(i)].species_string)) \
                if structure[int(i)].is_ordered else structure[int(i)].species_string
            counts[symbol] = counts.get(symbol, 0) + 1

        layers.append(
            {
                "site_indices": [int(i) for i in component],
                "c_shifts": [int(s) for s in shifts],
                "height": float(z.mean()),
                "thickness": float(z.max() - z.min()),
                "composition": " ".join(
                    f"{el}{cnt if cnt > 1 else ''}" for el, cnt in sorted(counts.items())
                ),
            }
        )

    layers.sort(key=lambda layer: layer["height"])
    return layers


# ------------------------------------------------------ cell building


def build_layer_cell(
    structure,
    site_indices: Sequence[int],
    c_shifts: Optional[Sequence[int]] = None,
    padding: float = 0.0,
    for_stacking: bool = True,
):
    """
    Orthogonal cell holding one layer of `structure`.

    Returns (layer_structure, info) where info holds the new cell, the
    rotation and the parent c vector in the layer frame (used to build the
    stacking that reproduces the parent cell).

    for_stacking: the stacking backends make each layer contiguous along c
    by moving the cell boundary into the largest empty gap along z
    (layer_stacking._contiguous_along_c). A corrugated layer has gaps inside
    it, so the padding is raised until the gap across the boundary is the
    largest one; otherwise the layer would be torn apart. Off for a CIF
    export, where the padding is used as given.
    """
    from pymatgen.core import Lattice, Structure

    idx = np.asarray([int(i) for i in site_indices], dtype=np.int64)
    if idx.size == 0:
        raise ValueError("The layer has no atoms.")
    if np.any(idx < 0) or np.any(idx >= len(structure)):
        raise ValueError(
            "The layer cell refers to atoms that are not in the structure "
            "(was the CIF changed?). Detect the layer again."
        )

    if c_shifts is None or len(c_shifts) != idx.size:
        c_shifts = [0] * int(idx.size)
    shifts = np.asarray([int(s) for s in c_shifts], dtype=float)

    lattice = np.asarray(structure.lattice.matrix, dtype=float)
    a_vec, b_vec, c_vec = lattice
    frame = layer_frame(lattice)

    cart = np.asarray(structure.cart_coords, dtype=float)[idx] + shifts[:, None] * c_vec
    local = cart @ frame.T

    a_new = float(np.linalg.norm(a_vec))
    b_new = float(np.linalg.norm(np.cross(a_vec, b_vec)) / a_new)

    z = local[:, 2]
    z_min = float(z.min())
    thickness = float(z.max() - z_min)
    padding = max(0.0, float(padding))
    requested_padding = padding
    largest_internal_gap = 0.0
    if z.size > 1:
        largest_internal_gap = float(np.max(np.diff(np.sort(z))))
    if for_stacking:
        padding = max(padding, largest_internal_gap + 0.1)
    c_new = thickness + padding
    if c_new < MINIMUM_C:
        padding += MINIMUM_C - c_new
        c_new = MINIMUM_C

    frac = np.empty_like(local)
    frac[:, 0] = np.mod(local[:, 0] / a_new, 1.0)
    frac[:, 1] = np.mod(local[:, 1] / b_new, 1.0)
    frac[:, 2] = (z - z_min + 0.5 * padding) / c_new
    xy = frac[:, :2]
    xy[np.isclose(xy, 1.0, atol=1.0e-8)] = 0.0

    new_lattice = Lattice.from_parameters(a_new, b_new, c_new, 90.0, 90.0, 90.0)

    sites = [structure[int(i)] for i in idx]
    species = [site.species for site in sites]
    labels = [getattr(site, "label", None) for site in sites]

    site_properties: Dict[str, list] = {}
    for key in (structure.site_properties or {}):
        values = structure.site_properties[key]
        site_properties[key] = [values[int(i)] for i in idx]

    kwargs = dict(
        coords_are_cartesian=False,
        to_unit_cell=False,  # keep z in [0, 1] (top atoms at z = 1)
        site_properties=site_properties or None,
    )
    try:
        layer = Structure(new_lattice, species, frac, labels=labels, **kwargs)
    except TypeError:  # older pymatgen without labels
        layer = Structure(new_lattice, species, frac, **kwargs)

    gamma = float(structure.lattice.gamma)
    info = {
        "a": a_new,
        "b": b_new,
        "c": c_new,
        "thickness": thickness,
        "padding": padding,
        "requested_padding": requested_padding,
        "largest_internal_gap": largest_internal_gap,
        "parent_gamma": gamma,
        "parent_lattice": [float(v) for v in structure.lattice.parameters],
        "parent_c_local": [float(v) for v in frame @ c_vec],
        "interlayer_spacing": float(abs((frame @ c_vec)[2])),
        "gamma_forced": abs(gamma - 90.0) > 0.01,
        "n_atoms": int(idx.size),
    }

    layer._layer_cell_info = info  # marks the structure as already converted
    return layer, info


def layer_cell_structure(structure, layer_cell: Any):
    """
    Stacking source structure: the orthogonal layer cell when enabled,
    otherwise `structure` itself. Returns (structure, info or None).
    """
    if structure is None:
        return structure, None

    existing = getattr(structure, "_layer_cell_info", None)
    if existing is not None:
        return structure, existing

    spec = normalize_layer_cell(layer_cell)
    if not spec:
        return structure, None

    return build_layer_cell(
        structure,
        spec["site_indices"],
        spec["c_shifts"],
        spec["padding"],
    )


def parent_stack_lattice(info: Mapping[str, Any]) -> np.ndarray:
    """
    Lattice whose a, b rows are the layer cell and whose c row is the parent
    c vector in the layer frame: parent_cell_layer_stack() on it gives the
    stacking vector reproducing the parent cell.
    """
    return np.array(
        [
            [float(info["a"]), 0.0, 0.0],
            [0.0, float(info["b"]), 0.0],
            [float(v) for v in info["parent_c_local"]],
        ],
        dtype=float,
    )


# ------------------------------------------------- parameter mapping


def map_parameters(parameters: Any, info: Optional[Mapping[str, Any]]):
    """
    Lattice parameters of the source cell -> layer cell.

        a' = a,  b' = b sin(gamma),  c' fixed,  alpha' = beta' = gamma' = 90

    Idempotent (after one pass gamma = 90 and b' is unchanged).
    """
    if info is None or not isinstance(parameters, Mapping):
        return parameters

    out = dict(parameters)

    if "a" in out:
        try:
            out["a"] = float(out["a"])
        except (TypeError, ValueError):
            out["a"] = float(info["a"])

    if "b" in out:
        try:
            gamma = float(out.get("gamma", info["parent_gamma"]))
            out["b"] = float(out["b"]) * abs(np.sin(np.deg2rad(gamma)))
        except (TypeError, ValueError):
            out["b"] = float(info["b"])

    for key in ("c", "alpha", "beta", "gamma"):
        if key in out:
            out[key] = float(info["c"]) if key == "c" else 90.0

    return out


def install_parameter_mapping(model, info: Optional[Mapping[str, Any]]) -> None:
    """
    Map the parameters passed to the public methods of a stacked model onto
    the layer cell. Instance attributes shadow the class methods, so internal
    calls through self.<method> are mapped too (the mapping is idempotent).
    """
    if info is None:
        return

    for name in _PARAMETER_METHODS:
        method = getattr(model, name, None)
        if method is None or getattr(method, "_layer_cell_mapped", False):
            continue

        @functools.wraps(method)
        def wrapped(*args, __method=method, **kwargs):
            if args:
                args = (map_parameters(args[0], info),) + tuple(args[1:])
            for key in ("parameters", "params"):
                if key in kwargs:
                    kwargs[key] = map_parameters(kwargs[key], info)
            return __method(*args, **kwargs)

        wrapped._layer_cell_mapped = True
        setattr(model, name, wrapped)


def prepare_stacking_source(
    source_structure,
    stack_spec,
    reference_parameters: Optional[Mapping[str, Any]] = None,
):
    """
    For the stacked models' constructors: returns
    (source_structure, reference_parameters, info).
    """
    layer_cell = getattr(stack_spec, "layer_cell", None)
    structure, info = layer_cell_structure(source_structure, layer_cell)

    if info is not None:
        print(
            "[LAYER CELL] Stacking uses the orthogonal layer cell "
            f"a={info['a']:.5f} b={info['b']:.5f} c={info['c']:.5f} "
            f"(90/90/90), {info['n_atoms']} atoms.",
            flush=True,
        )

    reference = map_parameters(dict(reference_parameters or {}), info)
    return structure, reference, info


# --------------------------------------------------------------- export


def write_layer_cif(layer_structure, path: str) -> None:
    from pymatgen.io.cif import CifWriter

    CifWriter(layer_structure, symprec=None).write_file(str(path))
