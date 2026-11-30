"""
Replace the CIF of a phase.

Site parameters (x_/y_/z_/occ_/biso_/beta??_<label>) belong to the old
structure. Left in place they override atoms of the new CIF that happen to
share a label, so the phase would silently keep (part of) the old model.

Rules
-----
* labels that are not in the new CIF: their site parameters, and the
  constraints that use them, are removed;
* labels that are in the new CIF: x/y/z/occ take the new CIF values (their
  refine flags are kept); per-site biso / beta are removed (the element
  biso applies);
* the cell takes the new CIF values unless ``keep_cell``;
* biso_<El> is added for new elements.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set

from .model import Dataset, Parameter, Phase, Project

LATTICE = ("a", "b", "c", "alpha", "beta", "gamma")
_COORD = re.compile(r"^(x|y|z|occ)_(.+)$")
_ADP = re.compile(r"^(biso|beta\d\d)_(.+)$")


@dataclass
class ReplaceSummary:
    reset: int = 0                 # x/y/z/occ set to the new CIF values
    removed: List[str] = field(default_factory=list)
    constraints_removed: List[str] = field(default_factory=list)
    cell_changed: bool = False
    added_elements: List[str] = field(default_factory=list)

    def text(self) -> str:
        parts = [f"{self.reset} site value(s) taken from the new CIF"]
        if self.removed:
            parts.append(f"{len(self.removed)} parameter(s) of the old structure removed")
        if self.constraints_removed:
            parts.append(f"{len(self.constraints_removed)} constraint(s) removed")
        parts.append("cell taken from the new CIF" if self.cell_changed else "cell kept")
        if self.added_elements:
            parts.append("added biso for " + ", ".join(self.added_elements))
        return "; ".join(parts) + "."


def _site_key(name: str, elements: Set[str]) -> Optional[str]:
    """Site key of a site parameter (None for global / element parameters)."""
    m = _COORD.match(name)
    if m:
        return m.group(2).lower()
    m = _ADP.match(name)
    if m and m.group(2) not in elements:
        return m.group(2).lower()
    return None


def _uses(expression: str, names: Iterable[str]) -> bool:
    for n in names:
        if re.search(rf"(?<![\w.]){re.escape(n)}(?![\w-])", expression):
            return True
    return False


def replace_phase_cif(
    project: Project,
    dataset: Dataset,
    phase: Phase,
    new_cif: str,
    *,
    sites: List[Dict],
    lattice: Dict[str, float],
    elements: Iterable[str],
    keep_cell: bool = False,
) -> ReplaceSummary:
    """
    Point ``phase`` at ``new_cif`` and make its parameters describe it.
    ``sites``/``lattice``/``elements`` are those of the new CIF (ASU records
    with "label", "frac", "occ").
    """
    from pdf_fitting.structure_handler import safe_param_key

    summary = ReplaceSummary()
    elements = {str(e) for e in elements}
    known_elements = elements | {
        m.group(1) for k in phase.parameters if (m := re.match(r"^biso_([A-Z][a-z]?)$", k))
    }

    new_sites: Dict[str, Dict] = {}
    for rec in sites:
        key = safe_param_key(str(rec.get("label", "")))
        if key and key not in new_sites:
            new_sites[key] = rec

    removed: List[str] = []
    for name in list(phase.parameters):
        key = _site_key(name, known_elements)
        if key is None:
            continue
        rec = new_sites.get(key)
        m = _COORD.match(name)
        if rec is None or not m:
            removed.append(name)
            del phase.parameters[name]
            continue
        kind = m.group(1)
        try:
            value = float(rec["occ"]) if kind == "occ" else float(rec["frac"]["xyz".index(kind)])
        except (KeyError, TypeError, ValueError, IndexError):
            removed.append(name)
            del phase.parameters[name]
            continue
        phase.parameters[name].value = value
        summary.reset += 1
    # Element biso of elements the new CIF does not contain.
    for name in list(phase.parameters):
        m = re.match(r"^biso_([A-Z][a-z]?)$", name)
        if m and m.group(1) not in elements:
            removed.append(name)
            del phase.parameters[name]
    summary.removed = removed

    # Constraints of / on removed parameters.
    full_removed = [f"{dataset.id}.{phase.id}.{n}" for n in removed]
    if full_removed:
        for target in list(project.constraints):
            expr = str(project.constraints[target])
            if target in full_removed or _uses(expr, full_removed):
                summary.constraints_removed.append(target)
                del project.constraints[target]

    if not keep_cell:
        for k in LATTICE:
            if k in lattice:
                p = phase.parameters.get(k)
                if p is None:
                    phase.parameters[k] = Parameter(float(lattice[k]))
                else:
                    p.value = float(lattice[k])
        summary.cell_changed = True

    for el in sorted(elements):
        if f"biso_{el}" not in phase.parameters:
            phase.parameters[f"biso_{el}"] = Parameter(0.5, min=0.0, max=10.0)
            summary.added_elements.append(el)

    (phase.sections or {}).pop("structure_edit", None)
    phase.cif = new_cif
    return summary
