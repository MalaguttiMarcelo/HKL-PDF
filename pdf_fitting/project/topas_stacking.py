"""Put a TOPAS stacking model on a project phase (section + parameters)."""

from __future__ import annotations

from typing import Any, Dict, Optional

from pdf_fitting.models.topas_stack import TopasStackModel, read_topas_stacking
from pdf_fitting.models.topas_supercell_pdf import model_parameters

from .model import Parameter, Phase

PDF_TERMS = {
    # name: (value, refine, min, max)
    "scale": (1.0, True, 0.0, None),
    "topas_sphere_diameter": (0.0, False, 0.0, None),
}


def install_topas_model(
    phase: Phase,
    model: TopasStackModel,
    *,
    enabled: bool = True,
    run_number: int = 0,
    overwrite_values: bool = False,
) -> Dict[str, Any]:
    """
    Store ``model`` in phase.sections["topas_stacking"] and create the phase
    parameters its prms need (existing parameters keep their values unless
    ``overwrite_values``). Returns the section.
    """
    section = dict(phase.sections.get("topas_stacking") or {})
    section.update(
        {
            "enabled": bool(enabled),
            "model": model.to_dict(),
            "run_number": int(run_number),
        }
    )
    section.pop("number_of_sequences", None)
    section.pop("stacks_per_sequence", None)
    section.pop("seed", None)
    phase.sections["topas_stacking"] = section

    for name, spec in model_parameters(model).items():
        if name in phase.parameters and not overwrite_values:
            continue
        phase.parameters[name] = Parameter(
            value=float(spec["value"]),
            refine=bool(spec["refine"]),
            min=spec["min"],
            max=spec["max"],
        )
    for name, (value, refine, lo, hi) in PDF_TERMS.items():
        phase.parameters.setdefault(name, Parameter(value=value, refine=refine, min=lo, max=hi))
    # beq written as biso_<El> / biso by the builder: make sure they exist
    for site in model.sites:
        text = "".join(str(site.beq).split())
        if text.lower().startswith("biso") and text.replace("_", "").isalnum():
            phase.parameters.setdefault(text, Parameter(value=1.0, refine=True, min=0.0, max=20.0))
    return section


def import_topas_inp(phase: Phase, path: str, *, run_number: int = 0) -> TopasStackModel:
    """Read the stacking model of a TOPAS INP into ``phase``."""
    model = read_topas_stacking(path, run_number=run_number)
    problems = model.validate()
    if problems:
        raise ValueError("; ".join(problems))
    install_topas_model(phase, model, run_number=run_number, overwrite_values=True)
    return model


def phase_topas_model(phase: Phase) -> Optional[TopasStackModel]:
    raw = (phase.sections or {}).get("topas_stacking") or {}
    if not raw.get("model"):
        return None
    return TopasStackModel.from_dict(raw["model"])


def sync_values_from_phase(phase: Phase) -> Optional[TopasStackModel]:
    """Copy the current phase parameter values back into the stored prms."""
    model = phase_topas_model(phase)
    if model is None:
        return None
    for p in model.prms:
        if p.name in phase.parameters and not p.is_equation:
            par = phase.parameters[p.name]
            try:
                p.value = float(par.value)
            except (TypeError, ValueError):
                pass
            p.refine = bool(par.refine)
            p.minimum = par.min
            p.maximum = par.max
    section = dict(phase.sections.get("topas_stacking") or {})
    section["model"] = model.to_dict()
    phase.sections["topas_stacking"] = section
    return model
