"""
This file holds several functions that are used to solve matrix
equations.  Currently has functionality to solve:

* Lyapunov Equations
* Riccati Equations

TODO: 1. See issue 47 on github repository, should add support for
      Sylvester equations
      2. Fix warnings from checking conditioning of matrices
"""
from fractions import Fraction

import numpy as np
from numpy.linalg import solve
from scipy.linalg import solve_discrete_lyapunov as sp_solve_discrete_lyapunov
from scipy.linalg import solve_discrete_are as sp_solve_discrete_are


EPS = np.finfo(float).eps


def _lyapunov_active_indices(A, B):
    """Close the coordinate support of B under the action of A."""
    active = np.any(B != 0, axis=0) | np.any(B != 0, axis=1)
    if active.all() or not active.any():
        return np.flatnonzero(active)

    pending = list(np.flatnonzero(active))
    while pending:
        column = pending.pop()
        new = np.flatnonzero((A[:, column] != 0) & ~active)
        active[new] = True
        if active.all():
            break
        pending.extend(new)
    return np.flatnonzero(active)


def _exact_zero_product(A, B):
    """Check a computed zero product using exact input values."""
    if (A.dtype.kind not in "biufc" or B.dtype.kind not in "biufc"
            or not np.isfinite(A).all() or not np.isfinite(B).all()):
        return False

    # A nonzero term requires a nonzero column of A and a nonzero row
    # of B at the same inner index. Otherwise nothing can underflow.
    if not (A.any(axis=0) & B.any(axis=1)).any():
        return True

    def convert(value):
        return Fraction(*value.as_integer_ratio()) if hasattr(
            value, "as_integer_ratio"
        ) else Fraction(int(value))

    def exact(a):
        return np.frompyfunc(convert, 1, 1)(a)

    ar, br = exact(A.real), exact(B.real)
    if not (np.iscomplexobj(A) or np.iscomplexobj(B)):
        return not (ar @ br).any()
    ai, bi = exact(A.imag), exact(B.imag)
    return not (ar @ br - ai @ bi).any() and not (ar @ bi + ai @ br).any()


def solve_discrete_lyapunov(A, B, max_it=50, method="doubling"):
    r"""
    Computes the solution to the discrete lyapunov equation

    .. math::

        AXA' - X + B = 0

    :math:`X` is computed by using a doubling algorithm. In particular, we
    iterate to convergence on :math:`X_j` with the following recursions for
    :math:`j = 1, 2, \dots` starting from :math:`X_0 = B`, :math:`a_0 = A`:

    .. math::

        a_j = a_{j-1} a_{j-1}

    .. math::

        X_j = X_{j-1} + a_{j-1} X_{j-1} a_{j-1}'

    Parameters
    ----------
    A : array_like(float, ndim=2)
        An n x n matrix as described above. The doubling method uses the
        coordinates reached by the nonzero rows and columns of B under
        A. The eigenvalues on these coordinates are assumed to lie
        strictly inside the unit disk. An exactly annihilated right-hand
        side is also supported.
    B : array_like(float, ndim=2)
        An n x n matrix giving the right-hand side of the equation.
    max_it : scalar(int), optional(default=50)
        The maximum number of iterations
    method : string, optional(default="doubling")
        Describes the solution method to use.  If it is "doubling" then
        uses the doubling algorithm to solve, if it is "bartels-stewart"
        then it uses scipy's implementation of the Bartels-Stewart
        approach.

    Returns
    -------
    gamma1 : array_like(float, ndim=2)
        Represents the value :math:`X`

    Notes
    -----
    For the doubling method, a reachable unstable mode can cause
    non-finite iterates or exhaustion of the iteration limit. In either
    case the method raises ValueError.

    """
    if method == "doubling":
        A, B = map(np.atleast_2d, (A, B))
        if (A.ndim != 2 or B.ndim != 2 or A.shape != B.shape
                or A.shape[0] != A.shape[1]):
            raise ValueError(
                "A and B must be square matrices of the same size"
            )

        # Do not let integer arithmetic wrap before the norm check.
        if A.dtype.kind in "biu" or B.dtype.kind in "biu":
            dtype = np.result_type(A.dtype, B.dtype, np.float64)
            A, B = A.astype(dtype, copy=False), B.astype(dtype, copy=False)
        active = _lyapunov_active_indices(A, B)
        if active.size == 0:
            if max_it < 2:
                raise ValueError(
                    "Exceeded maximum iterations 2, check input matrices"
                )
            return np.zeros(B.shape, dtype=np.result_type(A, B))

        # E is the coordinate inclusion for active. Then A E = E A_I
        # and B = E B_I E*, so both every summand and the tail embed.
        reduced = active.size < A.shape[0]
        if reduced:
            idx = np.ix_(active, active)
            alpha0 = A[idx]
            gamma0 = B[idx]
        else:
            alpha0, gamma0 = A, B
        n_its = 1

        while True:
            left = alpha0 @ gamma0
            gamma1 = gamma0 + (left @ alpha0.conjugate().T)
            n_its += 1

            if n_its > max_it:
                msg = "Exceeded maximum iterations {}, check input matrices"
                raise ValueError(msg.format(n_its))

            if not np.isfinite(gamma1).all():
                raise ValueError(
                    "Non-finite values in Lyapunov doubling; "
                    "check input matrices"
                )

            # A @ B = 0 exactly implies that all later terms vanish.
            # Use exact input values for this exceptional first step:
            # a floating zero alone may be the result of underflow.
            if n_its == 2 and not left.any() and _exact_zero_product(
                alpha0, gamma0
            ):
                break

            alpha0 = alpha0 @ alpha0

            # The unaccounted tail is T(gamma1) + T**2(gamma1) + ...,
            # where T(G) = alpha0 @ G @ alpha0*. In the entrywise max norm
            # ||T|| <= ||alpha0||_inf**2. This bound gives a relative tail
            # below 1e-15, without assuming monotone increments.
            if np.abs(alpha0).sum(axis=1).max() <= 3e-8:
                break
            gamma0 = gamma1

        if reduced:
            result = np.zeros(B.shape, dtype=gamma1.dtype)
            result[idx] = gamma1
            gamma1 = result

    elif method == "bartels-stewart":
        gamma1 = sp_solve_discrete_lyapunov(A, B)

    else:
        msg = "Check your method input. Should be doubling or bartels-stewart"
        raise ValueError(msg)

    return gamma1


def solve_discrete_riccati(A, B, Q, R, N=None, tolerance=1e-10, max_iter=500,
                           method="doubling"):
    """
    Solves the discrete-time algebraic Riccati equation

    .. math::

        X = A'XA - (N + B'XA)'(B'XB + R)^{-1}(N + B'XA) + Q

    Computation is via a modified structured doubling algorithm, an
    explanation of which can be found in the reference below, if
    `method="doubling"` (default), and via a QZ decomposition method by
    calling `scipy.linalg.solve_discrete_are` if `method="qz"`.

    Parameters
    ----------
    A : array_like(float, ndim=2)
        k x k array.
    B : array_like(float, ndim=2)
        k x n array
    Q : array_like(float, ndim=2)
        k x k, should be symmetric and non-negative definite
    R : array_like(float, ndim=2)
        n x n, should be symmetric and positive definite
    N : array_like(float, ndim=2)
        n x k array
    tolerance : scalar(float), optional(default=1e-10)
        The tolerance level for convergence
    max_iter : scalar(int), optional(default=500)
        The maximum number of iterations allowed
    method : string, optional(default="doubling")
        Describes the solution method to use.  If it is "doubling" then
        uses the doubling algorithm to solve, if it is "qz" then it uses
        `scipy.linalg.solve_discrete_are` (in which case `tolerance` and
        `max_iter` are irrelevant).

    Returns
    -------
    X : array_like(float, ndim=2)
        The fixed point of the Riccati equation; a k x k array
        representing the approximate solution

    References
    ----------
    Chiang, Chun-Yueh, Hung-Yuan Fan, and Wen-Wei Lin. "STRUCTURED DOUBLING
    ALGORITHM FOR DISCRETE-TIME ALGEBRAIC RICCATI EQUATIONS WITH SINGULAR
    CONTROL WEIGHTING MATRICES." Taiwanese Journal of Mathematics 14, no. 3A
    (2010): pp-935.

    """
    methods = ['doubling', 'qz']
    if method not in methods:
        msg = "Check your method input. Should be {} or {}".format(*methods)
        raise ValueError(msg)

    # == Make sure that all array_likes are np arrays, two-dimensional == #
    A, B, Q, R = np.atleast_2d(A, B, Q, R)
    n, k = R.shape[0], Q.shape[0]
    I = np.identity(k)
    if N is None:
        N = np.zeros((n, k))
    else:
        N = np.atleast_2d(N)

    if method == 'qz':
        X = sp_solve_discrete_are(A, B, Q, R, e=I, s=N.T)
        return X

    # if method == 'doubling'

    # == Set up == #
    error = tolerance + 1
    fail_msg = "Convergence failed after {} iterations."

    # == Choose optimal value of gamma in R_hat = R + gamma B'B == #
    current_min = np.inf
    candidates = (0.01, 0.1, 0.25, 0.5, 1.0, 2.0, 10.0, 100.0, 10e5)
    BB = B.T @ B
    BTA = B.T @ A
    for gamma in candidates:
        Z = R + gamma * BB
        cn = np.linalg.cond(Z)
        if cn * EPS < 1:
            Q_tilde = - Q + (N.T @ solve(Z, N + gamma * BTA)) + gamma * I
            G0 = B @ solve(Z, B.T)
            A0 = (I - gamma * G0) @ A - (B @ solve(Z, N))
            H0 = gamma * (A.T @ A0) - Q_tilde
            f1 = np.linalg.cond(Z, np.inf)
            f2 = gamma * f1
            f3 = np.linalg.cond(I + (G0 @ H0))
            f_gamma = max(f1, f2, f3)
            if f_gamma < current_min:
                best_gamma = gamma
                current_min = f_gamma

    # == If no candidate successful then fail == #
    if current_min == np.inf:
        msg = "Unable to initialize routine due to ill conditioned arguments"
        raise ValueError(msg)

    gamma = best_gamma
    R_hat = R + gamma * BB

    # == Initial conditions == #
    Q_tilde = - Q + (N.T @ solve(R_hat, N + gamma * BTA)) + gamma * I
    G0 = B @ solve(R_hat, B.T)
    A0 = (I - gamma * G0) @ A - (B @ solve(R_hat, N))
    H0 = gamma * (A.T @ A0) - Q_tilde
    i = 1

    # == Main loop == #
    while error > tolerance:

        if i > max_iter:
            raise ValueError(fail_msg.format(i))

        else:
            A1 = A0 @ solve(I + (G0 @ H0), A0)
            G1 = G0 + ((A0 @ G0) @ solve(I + (H0 @ G0), A0.T))
            H1 = H0 + (A0.T @ solve(I + (H0 @ G0), (H0 @ A0)))

            error = np.max(np.abs(H1 - H0))
            A0 = A1
            G0 = G1
            H0 = H1
            i += 1

    return H1 + gamma * I  # Return X


def solve_discrete_riccati_system(Π, As, Bs, Cs, Qs, Rs, Ns, beta,
                                  tolerance=1e-10, max_iter=1000):
    r"""
    Solves the stacked system of algebraic matrix Riccati equations
    in the Markov Jump linear quadratic control problems, by iterating
    Ps matrices until convergence.

    The system consists of the m equations

    .. math::

        P_i = R_i + \beta A_i' \bar{P}_i A_i
              - (\beta B_i' \bar{P}_i A_i + N_i)'
                (Q_i + \beta B_i' \bar{P}_i B_i)^{-1}
                (\beta B_i' \bar{P}_i A_i + N_i)

    for :math:`i = 1, \ldots, m`, where
    :math:`\bar{P}_i = \sum_{j=1}^m \Pi_{ij} P_j`. The expectation over
    next period's Markov state enters inside the inverse because the
    control is chosen before that state is realized.

    Parameters
    ----------
    Π : array_like(float, ndim=2)
        The Markov chain transition matrix with dimension m x m.
    As : array_like(float)
        Consists of m state transition matrices A(s) with dimension
        n x n for each Markov state s
    Bs : array_like(float)
        Consists of m state transition matrices B(s) with dimension
        n x k for each Markov state s
    Cs : array_like(float)
        Consists of m state transition matrices C(s) with dimension
        n x j for each Markov state s
    Qs : array_like(float)
        Consists of m symmetric and non-negative definite payoff
        matrices Q(s) with dimension k x k that corresponds with
        the control variable u for each Markov state s
    Rs : array_like(float)
        Consists of m symmetric and non-negative definite payoff
        matrices R(s) with dimension n x n that corresponds with
        the state variable x for each Markov state s
    Ns : array_like(float)
        Consists of m cross product term matrices N(s) with dimension
        k x n for each Markov state,
    beta : scalar(float)
        beta is the discount parameter
    tolerance : scalar(float), optional(default=1e-10)
        The tolerance level for convergence
    max_iter : scalar(int), optional(default=1000)
        The maximum number of iterations allowed

    Returns
    -------
    Ps : array_like(float, ndim=3)
        The fixed point of the stacked system of algebraic matrix
        Riccati equations, consists of m n x n P(s) matrices

    """
    m = Qs.shape[0]
    n = Rs.shape[1]
    # Create the Ps matrices, initialize as identity matrix
    Ps = np.array([np.eye(n) for i in range(m)])
    Ps1 = np.copy(Ps)

    # == Set up for iteration on Riccati equations system == #
    error = tolerance + 1
    if beta >= 1.0:
        fail_msg = (
            "Convergence failed after {} iterations. When beta>=1, a "
            "stationary solution may not exist if the system cannot be "
            "stabilized without discounting. Check the model specification."
        )
    else:
        fail_msg = "Convergence failed after {} iterations."

    # == Main loop == #
    iteration = 0
    while error > tolerance:

        if iteration > max_iter:
            raise ValueError(fail_msg.format(max_iter))

        else:
            error = 0
            for i in range(m):
                # Expectation over next states goes inside the inverse
                P_bar = np.tensordot(Π[i], Ps, axes=1)
                # The left factor is formed directly: as the transpose of
                # the right factor, it would let rounding asymmetry in Ps
                # grow from one sweep to the next
                Ps1[i][:, :] = (
                    Rs[i] + beta * As[i].T @ P_bar @ As[i]
                    - (beta * As[i].T @ P_bar @ Bs[i] + Ns[i].T)
                    @ solve(Qs[i] + beta * Bs[i].T @ P_bar @ Bs[i],
                            beta * Bs[i].T @ P_bar @ As[i] + Ns[i]))
                error += np.max(np.abs(Ps1[i] - Ps[i]))

            Ps[:, :, :] = Ps1[:, :, :]
            iteration += 1

    return Ps
