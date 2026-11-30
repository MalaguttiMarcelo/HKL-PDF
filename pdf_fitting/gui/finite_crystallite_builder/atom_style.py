"""
Atom colours, sizes and mixed-occupancy handling for the 3D previews of the
finite-crystallite builder and the layer picker.

Colours and radii are those of the unit-cell viewer (structure_studio), so a
structure looks the same everywhere. Mixed or partially occupied sites
("Bi0.67 Te0.33") can be drawn as

    random   one realization of the disorder: every atom of the finite
             crystallite takes one species with the site probabilities
             (vacancies are left empty), as in a real crystallite;
    blend    the occupancy-weighted colour;
    major    the colour of the majority species;

and, for single sites (layer picker), as VESTA-style spheres split into
azimuthal sectors proportional to the occupancies.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from pdf_fitting.gui.structure_studio.chemistry import (
    clean_element_symbol,
    display_radius,
    element_color,
)

COLOR_RANDOM = "random"
COLOR_BLEND = "blend"
COLOR_MAJOR = "major"

VACANCY_RGBA = (0.82, 0.82, 0.82, 1.0)

_SPECIES_PATTERN = re.compile(r"([A-Z][a-z]?)(?:[+-]?\d*[+-])?\s*:?\s*([0-9]*\.?[0-9]+)?")


def _hex_rgba(text: str) -> Tuple[float, float, float, float]:
    value = str(text or "#808080").lstrip("#")
    if len(value) != 6:
        value = "808080"
    return (
        int(value[0:2], 16) / 255.0,
        int(value[2:4], 16) / 255.0,
        int(value[4:6], 16) / 255.0,
        1.0,
    )


def element_rgba(element: str) -> Tuple[float, float, float, float]:
    return _hex_rgba(element_color(element))


def parse_species(text) -> List[Tuple[str, float]]:
    """
    [(element, occupancy)] of a site species string, e.g.
    "Bi0.67 Te0.33" -> [("Bi", 0.67), ("Te", 0.33)], "Bi1" / "Bi" -> [("Bi", 1.0)].
    """
    text = str(text or "").strip()
    out: List[Tuple[str, float]] = []
    for match in _SPECIES_PATTERN.finditer(text):
        element = match.group(1)
        amount = match.group(2)
        try:
            occupancy = float(amount) if amount not in (None, "") else 1.0
        except ValueError:
            occupancy = 1.0
        out.append((clean_element_symbol(element), occupancy))
    if not out:
        out = [(clean_element_symbol(text), 1.0)]
    # Pure sites written with one component and no number are fully occupied.
    if len(out) == 1 and not re.search(r"\d", text):
        out = [(out[0][0], 1.0)]
    return out


class SpeciesTable:
    """Parsed species of a list of per-atom species strings (cached per string)."""

    def __init__(self, species: Sequence[str]):
        species = [str(item) for item in species]
        self.unique, self.inverse = np.unique(np.asarray(species, dtype=object), return_inverse=True)
        self.components = [parse_species(text) for text in self.unique]

    def is_mixed(self) -> np.ndarray:
        """Per atom: True for mixed or partially occupied sites."""
        flags = np.asarray(
            [len(c) > 1 or sum(o for _e, o in c) < 0.999 for c in self.components],
            dtype=bool,
        )
        return flags[self.inverse] if self.inverse.size else np.zeros(0, dtype=bool)


def atom_colors(
    species: Sequence[str],
    *,
    mode: str = COLOR_RANDOM,
    seed: int = 12345,
):
    """
    Per-atom RGBA colours, visibility and realized element.

    Returns (rgba (N, 4), keep (N,) bool, elements (N,) list of str). In
    random mode a vacancy draw gives keep = False.
    """
    table = SpeciesTable(species)
    n = int(table.inverse.size)
    rgba = np.zeros((n, 4), dtype=np.float32)
    keep = np.ones(n, dtype=bool)
    realized = np.empty(n, dtype=object)

    rng = np.random.default_rng(int(seed))

    for unique_index, components in enumerate(table.components):
        rows = np.flatnonzero(table.inverse == unique_index)
        if rows.size == 0:
            continue

        elements = [element for element, _occ in components]
        occupancies = np.asarray([max(float(occ), 0.0) for _e, occ in components], dtype=float)
        total = float(np.sum(occupancies))
        colors = np.asarray([element_rgba(element) for element in elements], dtype=np.float32)
        major = int(np.argmax(occupancies)) if occupancies.size else 0

        if len(components) == 1 and total >= 0.999 or mode == COLOR_MAJOR:
            rgba[rows] = colors[major]
            realized[rows] = elements[major]
            continue

        if mode == COLOR_BLEND:
            weights = occupancies / max(total, 1.0)
            vacancy = max(0.0, 1.0 - float(np.sum(weights)))
            mixed = weights @ colors[:, :3] + vacancy * np.asarray(VACANCY_RGBA[:3])
            rgba[rows, :3] = mixed
            rgba[rows, 3] = 1.0
            realized[rows] = elements[major]
            continue

        # Random realization of the disorder (vacancy = last outcome).
        probabilities = occupancies / max(total, 1.0)
        vacancy = max(0.0, 1.0 - float(np.sum(probabilities)))
        probabilities = np.append(probabilities, vacancy)
        probabilities /= float(np.sum(probabilities))
        draw = rng.choice(probabilities.size, size=rows.size, p=probabilities)
        for outcome in range(len(elements)):
            chosen = rows[draw == outcome]
            rgba[chosen] = colors[outcome]
            realized[chosen] = elements[outcome]
        empty = rows[draw == len(elements)]
        keep[empty] = False
        rgba[empty] = VACANCY_RGBA
        realized[empty] = ""

    return rgba, keep, list(realized)


def atom_diameters(elements: Sequence[str], scale: float = 1.0) -> np.ndarray:
    """Sphere diameters (Å) from the viewer's display radii."""
    elements = [str(e) for e in elements]
    if not elements:
        return np.zeros(0, dtype=np.float32)
    unique, inverse = np.unique(np.asarray(elements, dtype=object), return_inverse=True)
    radii = np.asarray(
        [display_radius(e) if e else 0.3 for e in unique],
        dtype=np.float32,
    )
    return (2.0 * float(scale) * radii[inverse]).astype(np.float32)


def element_counts(elements: Sequence[str]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for element in elements:
        if element:
            counts[element] = counts.get(element, 0) + 1
    return dict(sorted(counts.items()))


def legend_html(counts: Dict[str, int], *, note: str = "") -> str:
    """Coloured legend: one square and count per element."""
    parts = []
    for element, count in counts.items():
        parts.append(
            f"<span style='color:{element_color(element)};font-size:15px'>&#9632;</span>"
            f"&nbsp;<b>{element}</b>&nbsp;{count:,}"
        )
    text = "&nbsp;&nbsp;&nbsp;".join(parts) if parts else "No atoms drawn."
    if note:
        text += f"<br><span style='color:#666'>{note}</span>"
    return text


def sector_sphere_mesh(
    centers: np.ndarray,
    radii: np.ndarray,
    components: Sequence[Sequence[Tuple[str, float]]],
    *,
    n_theta: int = 24,
    n_phi: int = 12,
):
    """
    VESTA-style split spheres: each component colours an azimuthal sector
    (about z) proportional to its occupancy; an unoccupied remainder is
    drawn light grey. Returns (vertices, faces, vertex_colors) for one mesh.
    """
    centers = np.asarray(centers, dtype=np.float32).reshape(-1, 3)
    radii = np.asarray(radii, dtype=np.float32).reshape(-1)

    theta = np.linspace(0.0, 2.0 * np.pi, n_theta + 1)
    phi = np.linspace(0.0, np.pi, n_phi + 1)
    tt, pp = np.meshgrid(theta, phi)
    unit = np.stack(
        [np.sin(pp) * np.cos(tt), np.sin(pp) * np.sin(tt), np.cos(pp)],
        axis=-1,
    ).reshape(-1, 3).astype(np.float32)
    azimuth = tt.reshape(-1)

    faces_one = []
    width = n_theta + 1
    for i in range(n_phi):
        for j in range(n_theta):
            a = i * width + j
            b = a + 1
            c = a + width
            d = c + 1
            # Counter-clockwise seen from outside: normals point outwards.
            faces_one.append((a, b, c))
            faces_one.append((b, d, c))
    faces_one = np.asarray(faces_one, dtype=np.uint32)

    n_vert = unit.shape[0]
    vertices = []
    faces = []
    colors = []

    for k in range(centers.shape[0]):
        comps = list(components[k]) if k < len(components) else []
        occupancies = np.asarray([max(float(o), 0.0) for _e, o in comps], dtype=float)
        total = float(np.sum(occupancies))
        scale = max(total, 1.0)
        bounds = np.cumsum(np.append(occupancies / scale, max(0.0, 1.0 - total / scale)))
        sector_colors = [element_rgba(e) for e, _o in comps] + [VACANCY_RGBA]

        fraction = (azimuth % (2.0 * np.pi)) / (2.0 * np.pi)
        index = np.searchsorted(bounds, fraction, side="right")
        index = np.clip(index, 0, len(sector_colors) - 1)
        palette = np.asarray(sector_colors, dtype=np.float32)

        vertices.append(centers[k][None, :] + radii[k] * unit)
        faces.append(faces_one + np.uint32(k * n_vert))
        colors.append(palette[index])

    if not vertices:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.uint32),
            np.zeros((0, 4), dtype=np.float32),
        )

    return (
        np.vstack(vertices).astype(np.float32),
        np.vstack(faces).astype(np.uint32),
        np.vstack(colors).astype(np.float32),
    )
