"""Replace CIF: parameters of the old structure must not act on the new one."""
import pytest

from pdf_fitting.project.cif_replace import replace_phase_cif
from pdf_fitting.project.model import Dataset, Parameter, Phase, Project


def _project():
    ph = Phase(id="p", name="P", cif="old.cif", parameters={
        "scale": Parameter(1.0, refine=True),
        "a": Parameter(39.5), "beta": Parameter(87.7),
        "biso_C": Parameter(0.3), "biso_Pd": Parameter(0.3),
        "x_c11": Parameter(-0.024, refine=True),   # label also in the new CIF
        "occ_c11": Parameter(0.5),
        "biso_c11": Parameter(2.0),
        "x_pd1": Parameter(0.0),                    # label not in the new CIF
        "delta2_c-c": Parameter(7.3),
    })
    ds = Dataset(id="ds1", name="d", data_file="d.gr", phases=[ph])
    pr = Project(datasets=[ds])
    pr.constraints["ds1.p.x_c11"] = "ds1.p.x_pd1 + 0.1"
    pr.constraints["ds1.p.scale"] = "1.0"
    return pr, ds, ph


SITES = [{"label": "C11", "frac": (0.68892, 0.64341, 0.07185), "occ": 1.0},
         {"label": "N10", "frac": (0.65708, 0.64205, 0.09511), "occ": 1.0}]
CELL = {"a": 38.335, "b": 40.6077, "c": 23.0238, "alpha": 89.99, "beta": 78.9562, "gamma": 89.9995}


def test_new_cif_values_replace_old_site_parameters():
    pr, ds, ph = _project()
    s = replace_phase_cif(pr, ds, ph, "new.cif", sites=SITES, lattice=CELL, elements=["C", "N", "H"])
    assert ph.cif == "new.cif"
    assert ph.parameters["x_c11"].value == pytest.approx(0.68892)
    assert ph.parameters["x_c11"].refine is True          # refine flag kept
    assert ph.parameters["occ_c11"].value == pytest.approx(1.0)
    for gone in ("x_pd1", "biso_c11", "biso_Pd"):
        assert gone not in ph.parameters
    assert ph.parameters["biso_C"].value == pytest.approx(0.3)
    assert "biso_N" in ph.parameters and "biso_H" in ph.parameters
    assert ph.parameters["delta2_c-c"].value == pytest.approx(7.3)
    assert ph.parameters["beta"].value == pytest.approx(78.9562)
    assert "ds1.p.x_c11" not in pr.constraints              # used x_pd1
    assert pr.constraints["ds1.p.scale"] == "1.0"
    assert s.cell_changed and s.reset == 2


def test_keep_cell():
    pr, ds, ph = _project()
    replace_phase_cif(pr, ds, ph, "new.cif", sites=SITES, lattice=CELL, elements=["C"], keep_cell=True)
    assert ph.parameters["a"].value == pytest.approx(39.5)
