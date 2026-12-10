"""
Tests for arnoldi_solve.py

"""
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal, assert_raises
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, ArpackNoConvergence
import pytest

from quantecon.markov import arnoldi_solve, gth_solve


def random_stochastic_matrix(rng, n):
    P = rng.random((n, n))
    P /= P.sum(axis=1, keepdims=True)
    return P


def random_sparse_stochastic_matrix(rng, n, k):
    """
    Sparse stochastic matrix with k nonzeros per row, irreducible since
    each row i contains the entry (i, (i+1) % n).

    """
    rows = np.repeat(np.arange(n), k)
    cols = np.empty((n, k), dtype=int)
    for i in range(n):
        others = rng.choice(np.delete(np.arange(n), (i+1) % n), k-1,
                            replace=False)
        cols[i] = np.r_[(i+1) % n, others]
    vals = rng.random((n, k))
    vals /= vals.sum(axis=1, keepdims=True)
    return sparse.csr_array((vals.ravel(), (rows, cols.ravel())),
                            shape=(n, n))


def as_linear_operator(P):
    return LinearOperator(P.shape, matvec=lambda v: P @ v,
                          rmatvec=lambda x: P.T @ x, dtype=P.dtype)


# Ways of passing the same chain
input_kinds = {
    'dense': lambda P: P,
    'csr_matrix': sparse.csr_matrix,
    'csr_array': sparse.csr_array,
    'linear_operator': as_linear_operator,
}


@pytest.mark.parametrize('kind', input_kinds)
def test_irreducible_dense_chain(kind):
    rng = np.random.default_rng(0)
    P = random_stochastic_matrix(rng, 20)
    ref = gth_solve(P)
    x = arnoldi_solve(input_kinds[kind](P), np.full(20, 1/20))
    assert x.dtype == np.float64
    assert x.shape == (20,)
    assert_allclose(x.sum(), 1, atol=1e-15)
    assert_allclose(x, ref, atol=1e-10)
    # any starting vector gives the unique stationary distribution
    assert_allclose(arnoldi_solve(input_kinds[kind](P), np.eye(20)[0]),
                    ref, atol=1e-10)


def test_default_x0():
    rng = np.random.default_rng(1)
    P = random_stochastic_matrix(rng, 20)
    assert_allclose(arnoldi_solve(P), gth_solve(P), atol=1e-10)
    assert_allclose(arnoldi_solve(sparse.csr_array(P)), gth_solve(P),
                    atol=1e-10)


def test_ncv():
    rng = np.random.default_rng(3)
    P = random_stochastic_matrix(rng, 20)
    assert_allclose(arnoldi_solve(P, ncv=5), gth_solve(P), atol=1e-10)
    assert_raises(ValueError, arnoldi_solve, P, ncv=2)  # too small


def test_irreducible_sparse_chain():
    rng = np.random.default_rng(2)
    P = random_sparse_stochastic_matrix(rng, 200, 5)
    ref = gth_solve(P.toarray())
    x = arnoldi_solve(P)
    assert_allclose(x, ref, atol=1e-10)
    assert_allclose(arnoldi_solve(sparse.csr_matrix(P)), ref, atol=1e-10)
    assert_allclose(arnoldi_solve(P.T.T), ref, atol=1e-10)  # csc -> csr


def test_linear_operator_without_rmatvec():
    P = np.array([[0.9, 0.1, 0.0], [0.0, 0.8, 0.2], [0.5, 0.0, 0.5]])
    op = LinearOperator(P.shape, matvec=lambda v: P @ v, dtype=float)
    assert_raises(NotImplementedError, arnoldi_solve, op)


def test_symmetric_chain():
    # random walk on a 3-regular graph: stationary = uniform
    n = 12
    P = np.zeros((n, n))
    for i in range(n):
        P[i, (i+1) % n] += 1/3
        P[i, (i-1) % n] += 1/3
        P[i, (i+n//2) % n] += 1/3
    assert_allclose(arnoldi_solve(P), np.full(n, 1/n), atol=1e-10)


def test_reducible_chain():
    # two recurrent classes: the eigenvalue 1 is double. In exact
    # arithmetic the solver would return the long-run distribution from
    # x0, but when the Krylov space is nearly invariant, as for these
    # fast-mixing blocks, rounding mixes in eigenvectors with opposite
    # signs on the two classes (in about a quarter of the draws with the
    # real part normalized by the sum). The result must still be a
    # stationary distribution
    P = np.array([[0, 1, 0, 0],
                  [0.25, 0.75, 0, 0],
                  [0, 0, 0, 1],
                  [0, 0, 0.75, 0.25]])
    for Pc in (P, P.astype(np.float32), sparse.csr_array(P)):
        x = arnoldi_solve(Pc)
        assert (x >= 0).all()
        assert_allclose(x.sum(), 1)
        assert_allclose(x @ Pc, x, atol=1e-5)
    n = 50
    for seed in range(20):
        rng = np.random.default_rng(seed)
        P2 = np.zeros((2*n, 2*n))
        P2[:n, :n] = random_stochastic_matrix(rng, n)
        P2[n:, n:] = random_stochastic_matrix(rng, n)
        for Pc in (P2, sparse.csr_array(P2)):
            x = arnoldi_solve(Pc)
            assert (x >= 0).all()
            assert_allclose(x.sum(), 1)
            assert_allclose(x @ Pc, x, atol=1e-10)


def test_reducible_chain_with_transient_state():
    # recurrent classes {0, 1} and {2, 3}; state 4 is transient, so its
    # entry is zero in every stationary distribution, and must not come
    # out negative at rounding level
    P = np.array([[0, 1, 0, 0, 0],
                  [0.25, 0.75, 0, 0, 0],
                  [0, 0, 0, 1, 0],
                  [0, 0, 0.75, 0.25, 0],
                  [0.2, 0.2, 0.2, 0.2, 0.2]])
    for Pc in (P, P.astype(np.float32), sparse.csr_array(P)):
        x = arnoldi_solve(Pc)
        assert (x >= 0).all()
        assert_allclose(x.sum(), 1)
        assert_allclose(x @ Pc, x, atol=1e-5)
        assert_allclose(x[4], 0, atol=1e-6)


def test_periodic_chain():
    # cycle of length 5: eigenvalues are the fifth roots of unity
    P = np.roll(np.eye(5), 1, axis=1)
    assert_allclose(arnoldi_solve(P), np.full(5, 0.2), atol=1e-10)
    assert_allclose(arnoldi_solve(P, np.eye(5)[0]), np.full(5, 0.2),
                    atol=1e-10)


def test_nearly_decomposable_chain():
    # two blocks coupled with probability 1e-6: the spectral gap is
    # tiny, where power iteration would stall; the error is of the order
    # of the residual divided by the gap
    rng = np.random.default_rng(4)
    n = 20
    P = np.zeros((2*n, 2*n))
    P[:n, :n] = random_stochastic_matrix(rng, n)
    P[n:, n:] = random_stochastic_matrix(rng, n)
    eps_c = 1e-6
    P[0, 0] -= eps_c
    P[0, n] += eps_c
    P[n, n] -= eps_c
    P[n, 0] += eps_c
    assert_allclose(arnoldi_solve(P), gth_solve(P), atol=1e-8)


def test_float32():
    rng = np.random.default_rng(5)
    P = random_stochastic_matrix(rng, 20).astype(np.float32)
    P /= P.sum(axis=1, keepdims=True)
    x = arnoldi_solve(P)
    assert x.dtype == np.float32
    assert_allclose(x, gth_solve(P.astype(np.float64)), atol=1e-4)
    # float32 P with float64 x0: P decides
    assert arnoldi_solve(P, np.full(20, 1/20)).dtype == np.float32
    # float32 in the non-native byte order is float32 too: the eigenvalue
    # is 1 only to single precision
    Q = np.array([[0.75, 0.25, 0], [0.125, 0.625, 0.25], [0, 0.125, 0.875]],
                 dtype=np.float32)
    assert_allclose(arnoldi_solve(Q.astype(Q.dtype.newbyteorder())),
                    [1/7, 2/7, 4/7], atol=1e-6)


def test_other_dtypes():
    # any real matrix is used as given; the computation is in float64
    Q = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])  # deterministic 3-cycle
    x = arnoldi_solve(Q)
    assert x.dtype == np.float64
    assert_allclose(x, np.full(3, 1/3), atol=1e-10)
    P = np.array([[0.5, 0.5, 0], [0.25, 0.5, 0.25], [0, 0.5, 0.5]])
    ref = gth_solve(P)
    for dtype in (np.float16, np.longdouble):
        y = arnoldi_solve(P.astype(dtype))
        assert y.dtype == np.float64
        assert_allclose(y, ref, atol=1e-10)
    assert_allclose(arnoldi_solve(P, np.array([1, 0, 0], dtype=np.longdouble)),
                    ref, atol=1e-10)
    # float16 entries whose rows sum to 1 only in float16: the matrix is
    # used as given, and it is not stochastic in float64 (2 states in
    # closed form, 3 states through ARPACK)
    for rows in ([[0.3, 0.7], [0.3, 0.7]],
                 [[0.3, 0.7, 0], [0, 0.3, 0.7], [0.7, 0, 0.3]]):
        assert_raises(ValueError, arnoldi_solve,
                      np.array(rows, dtype=np.float16))


def test_small_chains():
    assert_array_equal(arnoldi_solve(np.ones((1, 1))), [1.])
    assert_array_equal(arnoldi_solve([[1.]], [3.]), [1.])
    assert_array_equal(arnoldi_solve(sparse.csr_array(np.ones((1, 1)))), [1.])
    # a single state is still checked for stochasticity
    assert_raises(ValueError, arnoldi_solve, [[0.9]])
    assert_raises(ValueError, arnoldi_solve,
                  as_linear_operator(np.full((1, 1), 0.9)))
    P = np.array([[0.3, 0.7], [0.6, 0.4]])
    ref = gth_solve(P)
    for kind in input_kinds:
        assert_allclose(arnoldi_solve(input_kinds[kind](P), [0.5, 0.5]),
                        ref, atol=1e-15)
    assert_allclose(arnoldi_solve(P), ref, atol=1e-15)
    # one absorbing state
    assert_allclose(arnoldi_solve([[0.5, 0.5], [0, 1]]), [0, 1], atol=1e-15)
    # float32 result for a float32 matrix
    assert arnoldi_solve(P.astype(np.float32)).dtype == np.float32
    # not stochastic
    assert_raises(ValueError, arnoldi_solve, 0.9 * P)


def test_errors():
    rng = np.random.default_rng(6)
    P = random_stochastic_matrix(rng, 10)
    # not stochastic: the largest eigenvalue is 0.9
    assert_raises(ValueError, arnoldi_solve, 0.9 * P)
    # starting vector
    assert_raises(ValueError, arnoldi_solve, P, np.ones(9))
    assert_raises(ValueError, arnoldi_solve, P, np.zeros(10))
    assert_raises(ValueError, arnoldi_solve, P, np.r_[-1., np.ones(9)])
    assert_raises(ValueError, arnoldi_solve, P, np.r_[np.nan, np.ones(9)])
    assert_raises(ValueError, arnoldi_solve, P, np.r_[np.inf, np.ones(9)])
    # empty, non-square, non-2d
    assert_raises(ValueError, arnoldi_solve, np.ones((0, 0)))
    assert_raises(ValueError, arnoldi_solve, sparse.csr_array((0, 0)))
    assert_raises(ValueError, arnoldi_solve, np.ones((2, 3)) / 3)
    assert_raises(ValueError, arnoldi_solve, np.array([0.4, 0.6]))
    assert_raises(ValueError, arnoldi_solve, sparse.csr_array(np.ones((2, 3))))
    # non-convergence: a nearly decomposable chain with one restart of
    # a three-dimensional Krylov space
    n = 20
    Pnd = np.zeros((2*n, 2*n))
    Pnd[:n, :n] = random_stochastic_matrix(rng, n)
    Pnd[n:, n:] = random_stochastic_matrix(rng, n)
    Pnd[0, 0] -= 1e-4
    Pnd[0, n] += 1e-4
    Pnd[n, n] -= 1e-4
    Pnd[n, 0] += 1e-4
    assert_raises(ArpackNoConvergence, arnoldi_solve, Pnd, max_iter=1,
                  ncv=3)


def test_x0_not_modified():
    P = np.array([[0.9, 0.1, 0.0], [0.0, 0.8, 0.2], [0.5, 0.0, 0.5]])
    x0 = np.array([3., 0., 0.])
    arnoldi_solve(P, x0)
    assert_array_equal(x0, [3., 0., 0.])


@pytest.mark.parametrize("as_matrix", [np.asarray, sparse.csr_matrix,
                                       sparse.csc_array, sparse.coo_array])
@pytest.mark.parametrize("data", [
    [[1., 0., 0.], [0., 0.9, 0.], [0., 0., 0.8]],
    [[1., 0., 0.], [0.6, 0.5, 0.], [0., 0., 0.8]],
    [[1.25, -0.25], [0.5, 0.5]],
    [[1., 0., 0.], [-0.25, 0.5, 0.75], [0., 0., 1.]],
    [[np.nan]], [[np.inf]], [[1 + 1j]],
])
def test_explicit_invalid_transition_entries(as_matrix, data):
    with pytest.raises(ValueError):
        arnoldi_solve(as_matrix(data), tol=1e-2)


@pytest.mark.parametrize("dtype", ["timedelta64[D]", "datetime64[D]",
                                  np.complex128, object])
def test_explicit_unsupported_dtype_raises_value_error(dtype):
    P = np.array([[1]], dtype=dtype)
    with pytest.raises(ValueError, match="transition matrix must be real numeric"):
        arnoldi_solve(P)


@pytest.mark.parametrize("as_matrix", [np.asarray, sparse.csr_array])
@pytest.mark.parametrize("dtype", [bool, np.int8, np.uint8, np.float32])
def test_explicit_real_numeric_dtype_is_accepted(as_matrix, dtype):
    P = as_matrix(np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=dtype))
    x = arnoldi_solve(P, x0=[1, 0, 0])
    assert x.dtype == (np.float32 if dtype is np.float32 else np.float64)
    assert_allclose(x, np.full(3, 1/3), atol=2e-7, rtol=0)


@pytest.mark.parametrize("as_matrix", [sparse.coo_array, sparse.csr_array,
                                       sparse.csc_matrix])
def test_sparse_duplicate_terms_are_coalesced_for_entry_sign(as_matrix):
    terms = [1.25, -0.75, 0.25, 0.25, 0.25, 0.5, 0.25, 0.25, 0.25, 0.5]
    row_or_col = [0, 0, 1, 2, 0, 1, 2, 0, 1, 2]
    P = sparse.coo_array((terms, (np.repeat([0, 1, 2], [4, 3, 3]), row_or_col)),
                         shape=(3, 3))
    if as_matrix is not sparse.coo_array:
        # SciPy's COO-to-compressed constructor coalesces, so construct
        # a compressed duplicate explicitly rather than testing that path.
        P = as_matrix((terms, row_or_col, [0, 4, 7, 10]), shape=(3, 3))
    values = P.data.copy()
    x = arnoldi_solve(P)
    assert_allclose(x, np.full(3, 1 / 3), atol=1e-12)
    assert_array_equal(P.data, values)


def test_sparse_large_validation_never_densifies(monkeypatch):
    n = 20000
    P = sparse.csr_array(([0.5] * n + [0.5] * n,
                         (np.tile(np.arange(n), 2),
                          np.r_[np.arange(n), (np.arange(n) + 1) % n])),
                         shape=(n, n))
    def forbid(*args, **kwargs):
        pytest.fail("sparse transition matrix was densified")
    monkeypatch.setattr(sparse.csr_array, 'toarray', forbid)
    monkeypatch.setattr(sparse.csc_array, 'toarray', forbid)
    # An independent block construction makes non-uniform eigenvalues
    # far from 1 for an inexpensive analytic uniform stationary test.
    P = (P + P.T) / 2
    rng = np.random.default_rng(999)
    permutation = rng.permutation(n)
    Q = sparse.csr_array((np.ones(n), (np.arange(n), permutation)), shape=(n, n))
    P = (P + (Q + Q.T) / 2) / 2
    assert_allclose(arnoldi_solve(P), np.full(n, 1/n), atol=2e-12)


def test_sparse_duplicate_net_negative_is_rejected():
    P = sparse.coo_array(([-0.5, 0.25, 1.25, 1., 1.],
                         ([0, 0, 0, 1, 2], [0, 0, 1, 1, 2])), shape=(3, 3))
    with pytest.raises(ValueError, match="nonnegative"):
        arnoldi_solve(P)


def test_sparse_duplicate_integer_row_sum_does_not_wrap():
    P = sparse.coo_array((np.array([127, 127, 3, 1, 1], dtype=np.int8),
                         ([0, 0, 0, 1, 2], [0, 0, 0, 1, 2])), shape=(3, 3))
    with pytest.raises(ValueError, match="rows must sum"):
        arnoldi_solve(P)


def test_large_matrix_free_does_not_require_forward_matvec():
    n = 20
    P = np.full((n, n), 1.0 / n)
    def forbidden(_):
        pytest.fail("matrix-free input was probed in the forward direction")
    op = LinearOperator((n, n), matvec=forbidden,
                        rmatvec=lambda z: P.T @ z, dtype=np.float64)
    assert_allclose(arnoldi_solve(op), np.full(n, 1.0 / n), atol=1e-14)


@pytest.mark.parametrize("P", [np.full((1, 1), np.nan),
                               np.array([[1.25, -0.25], [0.5, 0.5]])])
def test_tiny_matrix_free_handles_values_already_computed(P):
    with pytest.raises(ValueError):
        arnoldi_solve(as_linear_operator(P))
