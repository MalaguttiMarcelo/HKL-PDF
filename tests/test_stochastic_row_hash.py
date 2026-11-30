"""Hash-based row grouping must equal np.unique on the explicit descriptor."""
import numpy as np

from pdf_fitting.models.compiled_stochastic_pairs import _group_rows_by_hash, _row_hash128


def _reference(desc):
    packed = np.ascontiguousarray(desc).view(np.dtype((np.void, 8 * desc.shape[1]))).reshape(-1)
    _, first, inverse, counts = np.unique(packed, return_index=True, return_inverse=True, return_counts=True)
    return first, inverse.ravel(), counts


def test_hash_grouping_matches_unique():
    rng = np.random.default_rng(3)
    base = rng.integers(-5, 5, size=(400, 23))
    desc = base[rng.integers(0, 400, size=20000)]          # many duplicates
    h1, h2 = _row_hash128((desc[:, j] for j in range(desc.shape[1])), desc.shape[0])
    first, counts, inverse = _group_rows_by_hash(h1, h2, want_inverse=True)
    ref_first, ref_inverse, ref_counts = _reference(desc)

    assert sorted(first.tolist()) == sorted(ref_first.tolist())
    assert np.all(np.diff(first) > 0)                     # first-occurrence order
    # Same partition: each group's rows are identical, and counts agree.
    for g, f in enumerate(first):
        assert np.array_equal(desc[inverse == g], np.repeat(desc[f][None], counts[g], axis=0))
    ref_count_by_first = dict(zip(ref_first.tolist(), ref_counts.tolist()))
    assert [ref_count_by_first[f] for f in first.tolist()] == counts.tolist()
    # Weighted sums equal too.
    w = rng.random(desc.shape[0])
    assert np.allclose(
        np.bincount(inverse, weights=w),
        [np.bincount(ref_inverse, weights=w)[ref_inverse[f]] for f in first],
    )


def test_collapsing_in_chunks_equals_collapsing_once():
    """Chunk-wise collapse (large cutoffs) keeps the same descriptors and weights."""
    from pdf_fitting.models.compiled_stochastic_pairs import (
        StochasticPairRows,
        _collapse_stochastic_pair_rows,
        _concatenate_rows,
        _take_stochastic_pair_rows,
    )

    rng = np.random.default_rng(7)
    n = 6000
    pick = rng.integers(0, 300, size=n)
    base_frac = rng.integers(-3, 3, size=(300, 3)) * 0.125
    base_coef = rng.integers(-2, 3, size=(300, 16)).astype(np.int32)
    rows = StochasticPairRows(
        source_alpha=(pick % 5).astype(np.int32),
        source_beta=(pick % 7).astype(np.int32),
        delta_fractional=base_frac[pick],
        delta_a=np.zeros(n),
        delta_b=np.zeros(n),
        transition_coefficients=base_coef[pick],
        reference_cart=base_frac[pick] * 10.0,
        reference_distance=np.linalg.norm(base_frac[pick] * 10.0, axis=1),
        alpha_id=np.zeros(n, np.int16),
        beta_id=np.zeros(n, np.int16),
        realization_index=np.zeros(n, np.int32),
        row_weight=np.full(n, 0.1),
    )
    once = _collapse_stochastic_pair_rows(rows)
    parts = [
        _collapse_stochastic_pair_rows(
            _take_stochastic_pair_rows(rows, np.arange(s, min(s + 700, n)), rows.row_weight[s:s + 700])
        )
        for s in range(0, n, 700)
    ]
    chunked = _collapse_stochastic_pair_rows(_concatenate_rows(parts))

    def table(r):
        key = np.column_stack([r.source_alpha, r.source_beta, r.delta_fractional, r.transition_coefficients])
        order = np.lexsort(key.T[::-1])
        return key[order], r.row_weight[order]

    k1, w1 = table(once)
    k2, w2 = table(chunked)
    assert np.array_equal(k1, k2)
    assert np.allclose(w1, w2)
    assert np.isclose(w2.sum(), 0.1 * n)
