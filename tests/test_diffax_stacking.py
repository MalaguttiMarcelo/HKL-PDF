"""DIFFaX / TOPAS-style stacking definitions."""
import json

import numpy as np
import pytest

from pdf_fitting.models.diffax_stacking import (
    DiffaxModel,
    c_axis_coefficients,
    topas_d023_template,
    two_layer_random_template,
)
from pdf_fitting.models.layer_stacking import LayerStackSpec

CELL = (39.095583, 40.324983, 1.0, 94.967406, 76.094452, 90.957853)


def test_topas_template_is_valid_and_grid_matches_topas():
    m = topas_d023_template()
    assert m.validate() == []
    # TOPAS grid: P_alt 0.50..1.00 step 0.01 (51) x f_slip 0..1 step 0.05 (21).
    assert len(m.grid_points()) == 51 * 21
    assert len(m.grid_candidates()) == 51 * 21


def test_edge_states_reproduce_transition_probabilities():
    m = topas_d023_template()
    c = m.compile({"P_alt": 0.98, "f_slip": 0.85})
    T = np.asarray(c["markov_transition_matrix"])
    labels = [s["label"] for s in c["markov_states"]]
    assert len(labels) == 16 and np.allclose(T.sum(axis=1), 1.0)
    # From any state ending on A, the next transition A -> B (slip) has P_alt*f_slip.
    i = labels.index("B->A")
    j = labels.index("A->B")
    assert T[i, j] == pytest.approx(0.98 * 0.85)
    assert T[i, labels.index("A->A0")] == pytest.approx(0.02 * 0.15)
    # A state can only be followed by a transition that starts on its target.
    assert T[i, labels.index("B->A")] == 0.0


def test_c_axis_frame_converts_topas_vectors():
    m = topas_d023_template()
    ka, kb, kn = c_axis_coefficients(CELL)
    vec = m.state_vectors({"dx_AB": 0.04369, "dy_AB": -0.00173, "h_AB": 3.583354}, CELL)
    du, dv, h = vec[m.edge_uid(next(t for t in m.transitions if (t.source, t.target) == ("A", "B")))]
    assert du == pytest.approx(0.04369 + 3.583354 * ka)
    assert dv == pytest.approx(-0.00173 + 3.583354 * kb)
    assert h == pytest.approx(3.583354 * kn)
    # Values computed by hand for this project (TOPAS run 1025).
    assert (du, dv) == pytest.approx((0.06559, -0.00907), abs=2e-5)
    assert h == pytest.approx(3.4657, abs=1e-4)
    # S0: a_add = 0 still moves the layer along the tilted c axis.
    du0, dv0, _ = vec[m.edge_uid(next(t for t in m.transitions if (t.source, t.target) == ("A", "B0")))]
    assert (du0, dv0) == pytest.approx((0.02190, -0.00734), abs=2e-5)


def test_invalid_rows_and_unknown_probability_names_are_reported():
    m = two_layer_random_template()
    m.transitions[0].probability = "0.3"          # A -> A, A -> B = p_AB = 0.5
    assert any("add up to" in p for p in m.validate())
    m.transitions[0].probability = "q"
    assert any("not a grid variable" in p for p in m.validate())


def test_layer_stack_spec_round_trip_and_grid_matrix_is_kept():
    m = topas_d023_template()
    spec = LayerStackSpec(enabled=True, model="diffax", diffax=m.to_dict()).normalized()
    assert spec.model == "generic_markov"
    assert len(spec.markov_states) == 16
    assert spec.markov_states[0].uid.startswith("dfx")
    # Through the INI/JSON form.
    d = spec.to_dict()
    d["diffax"] = json.dumps(d["diffax"])
    back = LayerStackSpec.from_dict(d).normalized()
    assert [s.uid for s in back.markov_states] == [s.uid for s in spec.markov_states]
    # Dict form (builder: from_dict(to_dict())) must keep the definition too.
    again = LayerStackSpec.from_dict(spec.to_dict())
    assert len(again.diffax["layers"]) == 4
    assert len(LayerStackSpec.from_dict(again.to_dict()).normalized().markov_states) == 16
    # A grid candidate installs its own matrix; normalisation keeps it.
    other = np.asarray(m.compile({"P_alt": 0.6, "f_slip": 0.3})["markov_transition_matrix"])
    back.markov_transition_matrix = other.tolist()
    assert np.allclose(np.asarray(back.normalized().markov_transition_matrix), other)


def test_from_any_tolerates_empty_values():
    assert DiffaxModel.from_any("") is None
    assert DiffaxModel.from_any({}) is None
    assert DiffaxModel.from_any("not json") is None


def test_states_with_identical_vectors_share_one_coefficient_column():
    from pdf_fitting.models.compiled_stochastic_geometry import (
        _layer_descriptors_from_states,
        stochastic_state_vector_fold,
    )

    m = topas_d023_template()
    spec = LayerStackSpec(enabled=True, model="diffax", diffax=m.to_dict()).normalized()
    fold = stochastic_state_vector_fold(spec)
    assert fold is not None and len(set(fold.tolist())) == 4      # slip/S0 for A->, B->
    vec = m.state_vectors({"dx_AB": 0.04, "dy_AB": -0.002, "h_AB": 3.5,
                           "dx_BA": -0.03, "dy_BA": 0.001, "h_BA": 3.9}, CELL)
    V = np.array([vec[s.uid] for s in spec.markov_states])
    assert np.allclose(V, V[fold])                                 # exact: same vector per class
    states = np.array([0, 8, 2, 9, 1, 12, 3, 10, 0], dtype=np.int16)
    plain = _layer_descriptors_from_states(realization_index=0, states=states, number_of_states=16, labels=[])
    folded = _layer_descriptors_from_states(realization_index=0, states=states, number_of_states=16,
                                            labels=[], state_fold=fold)
    for a, b in zip(plain, folded):
        assert np.allclose(np.asarray(a.transition_coefficients) @ V, np.asarray(b.transition_coefficients) @ V)
    # Plain Markov models (no DIFFaX) are never folded.
    assert stochastic_state_vector_fold(LayerStackSpec(enabled=True)) is None
