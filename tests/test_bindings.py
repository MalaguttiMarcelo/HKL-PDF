"""TOPAS-style cells: named parameters and "= expression" ties."""
import pytest

from pdf_fitting.fit_engine import apply_constraints
from pdf_fitting.project.bindings import Binder, remove_named
from pdf_fitting.project.model import Dataset, Parameter, Phase, Project


def _project():
    ph = Phase(id="bt", name="Bi2Te", cif="x.cif", parameters={
        "a": Parameter(4.48, refine=True),
        "occ_s2": Parameter(0.9, refine=True, min=0.5, max=1.0),
        "occ_s3": Parameter(0.1),
        "delta1_bi-bi": Parameter(2.8),
    })
    ds = Dataset(id="ds1", name="d", data_file="d.gr", parameters={"qdamp": Parameter(0.03)}, phases=[ph])
    pr = Project(datasets=[ds])
    return pr, Binder(pr, ds, ph), ph


def test_named_parameter_is_created_and_shared():
    pr, b, ph = _project()
    b.apply("a", ph.parameters["a"], "latt_a 4.71232")
    assert pr.named["latt_a"].value == pytest.approx(4.71232)
    assert pr.named["latt_a"].refine is True          # inherits the cell's refine flag
    assert pr.constraints["ds1.bt.a"] == "latt_a"
    assert b.display("a", ph.parameters["a"]) == "latt_a 4.71232"
    assert b.refine_state("a", ph.parameters["a"]) is True

    b.apply("occ_s2", ph.parameters["occ_s2"], "!latt_a")  # same name -> same parameter
    assert pr.constraints["ds1.bt.occ_s2"] == "latt_a"
    assert pr.named["latt_a"].refine is False


def test_expression_is_namespaced_and_displayed_locally():
    pr, b, ph = _project()
    b.apply("occ_s3", ph.parameters["occ_s3"], "= 1 - occ_s2")
    assert pr.constraints["ds1.bt.occ_s3"] == "1 - ds1.bt.occ_s2"
    assert b.display("occ_s3", ph.parameters["occ_s3"]) == "= 1 - occ_s2 : 0.1"
    assert b.refine_state("occ_s3", ph.parameters["occ_s3"]) is None
    # Re-typing the displayed text keeps the same tie.
    b.apply("occ_s3", ph.parameters["occ_s3"], "= 1 - occ_s2 : 0.1")
    assert pr.constraints["ds1.bt.occ_s3"] == "1 - ds1.bt.occ_s2"
    # Hyphenated names and dataset parameters resolve too.
    b.apply("occ_s3", ph.parameters["occ_s3"], "= delta1_bi-bi * qdamp")
    assert pr.constraints["ds1.bt.occ_s3"] == "ds1.bt.delta1_bi-bi * ds1.qdamp"


def test_number_removes_tie_and_unknown_names_are_rejected():
    pr, b, ph = _project()
    b.apply("occ_s3", ph.parameters["occ_s3"], "= 1 - occ_s2")
    b.apply("occ_s3", ph.parameters["occ_s3"], "0.25")
    assert "ds1.bt.occ_s3" not in pr.constraints
    assert ph.parameters["occ_s3"].value == 0.25
    with pytest.raises(ValueError):
        b.apply("occ_s3", ph.parameters["occ_s3"], "= 1 - occ_s99")


def test_engine_tables_and_json_round_trip():
    pr, b, ph = _project()
    b.apply("occ_s2", ph.parameters["occ_s2"], "x_anti 0.8")
    b.apply("occ_s3", ph.parameters["occ_s3"], "= 1 - x_anti")
    initial, refinable, bounds = pr.flat_tables()
    assert refinable["x_anti"] is True and bounds["x_anti"] == (0.5, 1.0)
    vals = apply_constraints(dict(initial), pr.constraints)
    assert vals["ds1.bt.occ_s2"] == pytest.approx(0.8)
    assert vals["ds1.bt.occ_s3"] == pytest.approx(0.2)

    back = Project.from_json(pr.to_json())
    assert back.named["x_anti"].value == pytest.approx(0.8)
    assert back.constraints == pr.constraints
    back.apply_values({"x_anti": 0.7})
    assert back.named["x_anti"].value == pytest.approx(0.7)

    remove_named(pr, "x_anti")
    assert "ds1.bt.occ_s2" not in pr.constraints
    assert ph.parameters["occ_s2"].value == pytest.approx(0.8)
