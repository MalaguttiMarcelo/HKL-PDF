"""
TOPAS generate_stack_sequences model and the TOPAS-supercell PDF engine.

The TOPAS conventions encoded here were measured with TOPAS 7
(save_sequences_as_strs output and an in-run stacked pattern that matched
explicit supercells in one cell c = Get(generated_c) to 5e-9):

    * height belongs to the 'from' transition, z_add of the edge adds to it
    * a_add / b_add are relative, ta / tb absolute
    * a sequence's thickness is the sum of its heights (+ internal z_add)
    * all sequences sit in one cell with c = mean thickness
"""

import os
import sys
import tempfile

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pdf_fitting.models.topas_stack import (  # noqa: E402
    TopasPrm,
    TopasSite,
    TopasStackModel,
    TopasTo,
    TopasTransition,
    evaluate_expression,
    read_topas_stacking,
    translate_expression,
)
from pdf_fitting.models.topas_supercell_pdf import (  # noqa: E402
    TopasSupercellPdf,
    generate_sequences,
    sequence_geometry,
)


def _model(nstr=1, nv=6):
    m = TopasStackModel()
    m.prms = [TopasPrm("dx", 0.13, "", True), TopasPrm("dy", -0.07, "", True),
              TopasPrm("hA", 3.4, "", True), TopasPrm("hB", 4.1, "", True), TopasPrm("p", 0.5)]
    m.transitions = [
        TopasTransition("A", "LA", "hA", [TopasTo("A", "p", "dx", "dy"),
                                          TopasTo("B", "1-p", "0.2", "0.05", z_add="0.3")]),
        TopasTransition("B", "LB", "hB", [TopasTo("A", "p", ta="0.35", tb="0.1"),
                                          TopasTo("B", "1-p", "-dx", "dy")]),
    ]
    m.sites = [
        TopasSite("C1", "C", "LA", "0", "0", "0.2/Get(generated_c)", "1", "biso_C"),
        TopasSite("O1", "O", "LA", "0.31", "0.62", "-0.5/Get(generated_c)", "1", "biso_O"),
        TopasSite("N1", "N", "LB", "0.5", "0.4", "0.1/Get(generated_c)", "0.7", "biso_N"),
        TopasSite("C2", "C", "LB", "0.8", "0.1", "-0.3/Get(generated_c)", "1", "biso_C"),
    ]
    m.cell = {"a": "3.1", "b": "3.7", "al": "97", "be": "78", "ga": "104"}
    m.number_of_sequences, m.stacks_per_sequence, m.seed = nstr, nv, 3
    return m


PARAMS = {"scale": 1.0, "biso_C": 0.8, "biso_O": 1.3, "biso_N": 0.5}


def test_expressions():
    assert translate_expression("0.0001 qq") == "0.0001*qq"
    assert evaluate_expression("2 x^2 + Sqrt(4)", {"x": 3}) == pytest.approx(20.0)
    assert evaluate_expression("c/Get(generated_c)", {"c": 2.0, "generated_c": 4.0}) == 0.5
    assert evaluate_expression("g(Run_Number)", {"__lists__": {"g": [0.5, 0.7]}, "Run_Number": 1}) == 0.7
    # TOPAS names are case-sensitive
    assert evaluate_expression("B_x + b_x", {"B_x": 1.0, "b_x": 10.0}) == 11.0


def test_generation_rules():
    m = _model(nstr=4, nv=8)
    vals = m.values()
    seqs = generate_sequences(m, vals)
    s, z, gc = sequence_geometry(m, seqs, vals)
    h = {0: 3.4, 1: 4.1}
    thick = []
    for q in range(4):
        st = seqs.states[q]
        zz = 0.0
        for k in range(1, 8):
            zz += h[st[k - 1]] + (0.3 if (st[k - 1], st[k]) == (0, 1) else 0.0)
            assert z[q, k] == pytest.approx(zz)
            if (st[k - 1], st[k]) == (1, 0):  # ta / tb absolute
                assert tuple(s[q, k]) == pytest.approx((0.35, 0.1))
        thick.append(zz + h[st[-1]])
    assert gc == pytest.approx(np.mean(thick))


def test_engine_matches_pdfcalculator_on_explicit_supercell():
    from pymatgen.core import Lattice, Structure
    from pdf_fitting.models.gr_model import PDFCalculator

    m = _model()
    eng = TopasSupercellPdf(m, r_max=12.0, verbose=False)
    r = np.arange(1.0, 12.0, 0.01)
    G1 = eng.evaluate(PARAMS, r)
    geo = eng.structure(PARAMS)
    a, b, gc, al, be, ga = geo["cell"]
    va, vb, chat = geo["va"], geo["vb"], geo["chat"]
    M = np.array([va, vb, chat * gc])
    species, coords = [], []
    for k in range(geo["s"].shape[1]):
        L = eng.state_layer[geo["sequences"].states[0, k]]
        for i in range(eng.type_start[L], eng.type_start[L] + eng.type_count[L]):
            f = geo["site_frac"][i]
            cart = (f[0] + geo["s"][0, k, 0]) * va + (f[1] + geo["s"][0, k, 1]) * vb \
                + (f[2] * gc + geo["z"][0, k]) * chat
            species.append({eng.sites[i].element: geo["occ"][i]})
            coords.append(np.linalg.solve(M.T, cart) % 1.0)
    st = Structure(Lattice.from_parameters(a, b, gc, al, be, ga), species, coords)
    cif = os.path.join(tempfile.mkdtemp(), "sc.cif")
    st.to(filename=cif)
    cfg = {"structure_file": cif, "r_min": 1.0, "r_max": 12.0, "qmax": 0.0, "use_float32": False,
           "initial": dict(PARAMS), "refinable": {}, "refinement": {"pdf_backend": "cpu"}}
    pc = PDFCalculator(cfg, cif, r)
    G2 = np.asarray(pc.evaluate(dict(PARAMS, a=a, b=b, c=gc, alpha=al, beta=be, gamma=ga))["G_r"], float)
    assert np.linalg.norm(G1 - G2) / np.linalg.norm(G2) < 1e-4


def test_whole_cell_builder_model_equals_crystal():
    """Builder whole-cell periodic stacking -> TOPAS model -> parent crystal G(r)."""
    from pymatgen.core import Lattice, Structure
    from pdf_fitting.models.gr_model import PDFCalculator
    from pdf_fitting.models.layer_stacking import LayerStackSpec, SequenceLayer, layer_basis
    from pdf_fitting.models.topas_stacking_export import topas_model_from_stack_spec

    lat = Lattice.from_parameters(3.3, 3.9, 6.1, 95.0, 77.0, 101.0)
    st = Structure(lat, ["C", "O", "N"], [[0.1, 0.2, 0.15], [0.6, 0.3, 0.4], [0.35, 0.8, 0.7]])
    matrix = np.asarray(lat.matrix)
    va, vb, n = layer_basis(matrix)
    al, be, ga = np.linalg.solve(np.column_stack((va, vb, n)), matrix[2])
    spec = LayerStackSpec(enabled=True, model="periodic_sequence", vector_mode="incremental",
                          spacing_mode="independent", nominal_spacing=float(abs(ga)), repeat_period=1.0,
                          repeat_shift_u=float(al), repeat_shift_v=float(be),
                          sequence=[SequenceLayer(label="cell", stack_coordinate=0.0)])
    m = topas_model_from_stack_spec(structure=st, stack_spec=spec, number_of_layers=7, number_of_sequences=1)
    assert m.cell == {"a": "a", "b": "b", "al": "alpha", "be": "beta", "ga": "gamma"}
    params = {"scale": 1.0, "biso_C": 0.7, "biso_O": 1.1, "biso_N": 0.9}
    eng = TopasSupercellPdf(m, r_max=12.0, verbose=False)
    r = np.arange(1.0, 12.0, 0.01)
    G1 = eng.evaluate(params, r)
    assert eng.last_info["generated_c"] == pytest.approx(7 * 6.1)
    cif = os.path.join(tempfile.mkdtemp(), "x.cif")
    st.to(filename=cif)
    cfg = {"structure_file": cif, "r_min": 1.0, "r_max": 12.0, "qmax": 0.0, "use_float32": False,
           "initial": dict(params), "refinable": {}, "refinement": {"pdf_backend": "cpu"}}
    pc = PDFCalculator(cfg, cif, r)
    G2 = np.asarray(pc.evaluate(dict(params, a=3.3, b=3.9, c=6.1, alpha=95.0, beta=77.0, gamma=101.0))["G_r"], float)
    assert np.linalg.norm(G1 - G2) / np.linalg.norm(G2) < 1e-4


def test_inp_round_trip(tmp_path):
    from pdf_fitting.models.topas_stacking_export import write_topas_inp

    m = _model(nstr=3, nv=10)
    m.cell = {"a": "a_x", "b": "b_x", "al": "97", "be": "78", "ga": "104"}
    m.prms += [TopasPrm("a_x", 3.1, "", True, 3.0, 3.2), TopasPrm("b_x", 3.7, "", True)]
    for s in m.sites:
        s.beq = "B1"
    m.prms.append(TopasPrm("B1", 0.9, "", True))
    paths = write_topas_inp(m, str(tmp_path / "rt.inp"))
    back = read_topas_stacking(paths[0])
    assert back.state_names == m.state_names
    assert len(back.sites) == len(m.sites)
    assert back.number_of_sequences == 3 and back.stacks_per_sequence == 10
    r = np.arange(1.0, 10.0, 0.01)
    g1 = TopasSupercellPdf(m, r_max=10, verbose=False).evaluate({"scale": 1.0}, r)
    g2 = TopasSupercellPdf(back, r_max=10, verbose=False).evaluate({"scale": 1.0}, r)
    np.testing.assert_allclose(g1, g2, atol=1e-9)


# A real four-state TOPAS stacking INP (not distributed). Set HKLPDF_TOPAS_D023
# to its path to run this test.
D023 = os.environ.get("HKLPDF_TOPAS_D023", "")


@pytest.mark.skipif(not os.path.isfile(D023), reason="set HKLPDF_TOPAS_D023 to a TOPAS INP")
def test_read_d023():
    m = read_topas_stacking(D023, run_number=1069)
    assert m.state_names == ["A", "A0", "B", "B0"]
    assert len(m.sites) == 880
    vals = m.values(run_number=1069)
    P = m.probability_matrix(vals)
    np.testing.assert_allclose(P.sum(axis=1), 1.0)
    assert vals["P_alt"] == 1.0 and vals["f_slip"] == pytest.approx(0.95)
    assert m.cell["be"] == "beta_PBB"


def test_cylinder_and_sphere_gamma():
    from pdf_fitting.models.topas_supercell_pdf import cylinder_gamma, sphere_gamma

    r = np.linspace(0.0, 60.0, 3001)
    D, H = 30.0, 12.0
    g = cylinder_gamma(r, D, 0.0, H, 0.0)
    assert g[0] == pytest.approx(1.0)
    # Porod: gamma'(0) = -S / (4 V) = -(1/D + 1/(2H))
    assert (g[1] - g[0]) / (r[1] - r[0]) == pytest.approx(-(1 / D + 1 / (2 * H)), rel=2e-3)
    assert np.all(g[r > np.hypot(D, H)] < 1e-12)
    ref = cylinder_gamma(r, D, 6.0, H, 3.0, n_mu=128)
    assert np.max(np.abs(cylinder_gamma(r, D, 6.0, H, 3.0) - ref)) < 2e-3
    s = sphere_gamma(r, 40.0)
    assert s[0] == pytest.approx(1.0) and s[r >= 40.0].max() == 0.0


def test_saxs_belly_replaces_baseline():
    from pdf_fitting.models.topas_supercell_pdf import sphere_gamma

    eng = TopasSupercellPdf(_model(nstr=2, nv=8), r_max=12, verbose=False)
    r = np.arange(1.0, 12.0, 0.01)
    off = eng.evaluate(PARAMS, r)
    # SAXS on without a size: the belly is the ordinary baseline
    same = eng.evaluate({**PARAMS, "saxs_scale": 1.0}, r, saxs={"enabled": True})
    np.testing.assert_allclose(same, off, atol=1e-10)
    p = {**PARAMS, "scale": 0.7, "saxs_scale": 1.6, "saxs_diameter": 25.0}
    on = eng.evaluate(p, r, saxs={"enabled": True})
    belly = eng.last_belly.copy()
    base_off = eng.evaluate({**p, "saxs_scale": 0.0}, r, saxs={"enabled": True})  # peaks only
    rho0 = eng.last_info["rho0"]
    expected = -0.7 * 1.6 * 4 * np.pi * rho0 * r * sphere_gamma(r, 25.0)
    np.testing.assert_allclose(on - base_off, expected, atol=1e-8)
    np.testing.assert_allclose(belly, expected, atol=1e-8)


def test_list_grid_scan_finds_the_true_point(tmp_path):
    from PySide6 import QtCore

    from pdf_fitting.gui.project_window.worker import ProjectWorker
    from pdf_fitting.project.model import Dataset, Parameter, Phase, Project
    from pdf_fitting.project.topas_stacking import install_topas_model

    QtCore.QCoreApplication.instance() or QtCore.QCoreApplication([])
    m = _model(nstr=4, nv=12)
    m.prms = [q for q in m.prms if q.name != "p"] + [TopasPrm("p", 0.0, "plist(Run_Number)")]
    m.lists = {"plist": [0.1, 0.6, 0.95]}
    assert m.grid_points() == 3 and m.list_driven_prms() == ["p"]
    r = np.arange(1.0, 10.0, 0.01)
    g = TopasSupercellPdf(m, r_max=10, verbose=False).evaluate(PARAMS, r, run_number=1)
    data = tmp_path / "synthetic.gr"
    np.savetxt(data, np.column_stack([r, g]))

    from pymatgen.core import Lattice, Structure

    cif = tmp_path / "placeholder.cif"
    Structure(Lattice.cubic(4.0), ["C", "O", "N"], [[0, 0, 0], [0.5, 0.5, 0], [0, 0.5, 0.5]]).to(filename=str(cif))
    ph = Phase(id="p1", name="stack", cif=str(cif))
    install_topas_model(ph, m, run_number=0)
    for k, v in PARAMS.items():
        ph.parameters[k] = Parameter(v, k == "scale", 0.0)
    ds = Dataset(id="ds1", name="syn", data_file=str(data), r_min=1.0, r_max=9.9,
                 parameters={"qdamp": Parameter(0.0), "qmax": Parameter(0.0)}, phases=[ph])
    proj = Project(name="scan", datasets=[ds])
    for p in ph.parameters.values():
        p.refine = False
    ph.parameters["scale"].refine = True

    rows, done = [], []
    w = ProjectWorker(proj, "topas_scan", scan={"phase": "p1", "points": [0, 1, 2], "refine": True})
    w.scan_point.connect(rows.append)
    w.finished.connect(done.append)
    w.failed.connect(lambda t: pytest.fail(t))
    w.run()
    assert [row["run_number"] for row in rows] == [0, 1, 2]
    assert rows[1]["grid"] == {"p": pytest.approx(0.6)}
    assert done[0]["best_run_number"] == 1
    assert done[0]["rwp"] < 1e-3 < min(rows[0]["rwp"], rows[2]["rwp"])


def test_sequence_prms_and_parameter_grid_scan(tmp_path):
    """A value grid over a sequence prm (no #list) finds the true value; the prm is never refined."""
    from PySide6 import QtCore

    from pdf_fitting.gui.project_window.topas_page import scan_points
    from pdf_fitting.gui.project_window.worker import ProjectWorker
    from pdf_fitting.project.model import Dataset, Parameter, Phase, Project
    from pdf_fitting.project.topas_stacking import install_topas_model

    QtCore.QCoreApplication.instance() or QtCore.QCoreApplication([])
    m = _model(nstr=4, nv=12)
    # through an equation prm too
    m.prms = [q for q in m.prms if q.name != "p"] + [TopasPrm("P_alt", 0.5), TopasPrm("p", 0.0, "P_alt")]
    assert m.sequence_prms() == ["P_alt"]
    r = np.arange(1.0, 10.0, 0.01)
    g = TopasSupercellPdf(m, r_max=10, verbose=False).evaluate(dict(PARAMS, P_alt=0.8), r)
    data = tmp_path / "synthetic.gr"
    np.savetxt(data, np.column_stack([r, g]))
    from pymatgen.core import Lattice, Structure

    cif = tmp_path / "placeholder.cif"
    Structure(Lattice.cubic(4.0), ["C"], [[0, 0, 0]]).to(filename=str(cif))
    ph = Phase(id="p1", name="stack", cif=str(cif))
    install_topas_model(ph, m, enabled=True)
    for k, v in PARAMS.items():
        ph.parameters[k] = Parameter(v, False, 0.0)
    ph.parameters["scale"] = Parameter(0.9, True, 0.0)
    ph.parameters["P_alt"] = Parameter(0.5, True, 0.0)
    ph.sections["topas_stacking"]["scan"] = {
        "enabled": True, "source": "params", "refine": True,
        "axes": [{"name": "P_alt", "use": True, "from": 0.2, "to": 0.9, "step": 0.3}]}
    pts = scan_points(ph.sections["topas_stacking"], m, ph.parameters)
    assert [pt["set"]["P_alt"] for pt in pts] == pytest.approx([0.2, 0.5, 0.8])
    for name in ("dx", "dy", "hA", "hB"):
        ph.parameters[name].refine = False
    ds = Dataset(id="ds1", name="syn", data_file=str(data), r_min=1.0, r_max=9.9,
                 parameters={"qdamp": Parameter(0.0), "qmax": Parameter(0.0)}, phases=[ph])
    proj = Project(name="scan", datasets=[ds])
    rows, done = [], []
    w = ProjectWorker(proj, "topas_scan", scan={"phase": "p1", "points": pts, "refine": True})
    w.scan_point.connect(rows.append)
    w.finished.connect(done.append)
    w.failed.connect(lambda t: pytest.fail(t))
    w.run()
    assert [row["grid"]["P_alt"] for row in rows] == pytest.approx([0.2, 0.5, 0.8])
    s = done[0]
    assert s["best_run_number"] == 2 and s["best_list_run"] is None
    assert s["params"]["ds1.p1.P_alt"] == pytest.approx(0.8)
    assert s["refinable"]["ds1.p1.P_alt"] is False
    assert s["params"]["ds1.p1.scale"] == pytest.approx(1.0, rel=1e-3)
