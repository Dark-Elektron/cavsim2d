"""Radial functions as NGSolve CoefficientFunctions.

Bessel functions are not NGSolve primitives. The frequency-domain solver needs
them in two places: the transverse profiles of the pipe modes, ``J_m(k_c r)`` on
``[0, b]``, and the beam's reference field, ``K_m(kappa r)`` and ``I_m(kappa r)`` on
the walls, in the materials and on the ports. Each function is written as a
Chebyshev series on its interval and summed in NGSolve
arithmetic. The series is fitted to scipy's values and its degree is raised until
the trailing coefficients are below round-off, so the CoefficientFunction is
accurate to about ``1e-14`` relative to the function's size on the interval, at
any argument. (The ascending series of :mod:`cavsim2d.solvers.NGSolve.ports` loses
its digits to cancellation past ``k_c r ~ 12``.)

Two variables are used. A function that is regular on ``[0, b]`` (a pipe mode, an
image field) is expanded in ``t = (2 r - a - b)/(b - a)``. One that is singular at
``r = 0`` but needed only at ``r >= a > 0`` (the field of the beam on the walls,
``~ r^-m``) is expanded in ``ln r``, where it is analytic in a strip about the
real axis and the series converges geometrically however small ``a/b`` is.
"""
import numpy as np
from numpy.polynomial import chebyshev as cheb

from ngsolve import CoefficientFunction, IfPos, acos, cos, log, y  # type: ignore

#: Relative size of the trailing Chebyshev coefficients at which a fit is accepted.
#: scipy's Bessel functions are accurate to a few 1e-15 relative, which puts a
#: floor of ~1e-14 under the coefficients; a fit whose tail stops falling when the
#: degree doubles has reached that floor and is accepted too.
CHEB_TOL = 1e-13

#: Largest degree tried before a fit is declared unresolved.
CHEB_MAX_DEGREE = 1024


def chebyshev_coefficients(fun, lo, hi, variable='linear', tol=CHEB_TOL,
                           max_degree=CHEB_MAX_DEGREE):
    """Chebyshev coefficients of *fun* (vectorised, of ``r``) on ``[lo, hi]``.

    *variable* is ``'linear'`` (in ``r``) or ``'log'`` (in ``ln r``, for ``lo > 0``).
    The degree doubles from 16 until the last four coefficients are below
    ``tol * max|c|``; the series is then cut where its tail falls below that.
    Raises if *max_degree* is reached, rather than return a fit that is not one.
    """
    lo, hi = float(lo), float(hi)
    if not hi > lo:
        raise ValueError(f"empty interval [{lo}, {hi}]")
    if variable == 'log':
        if lo <= 0:
            raise ValueError("a logarithmic expansion needs lo > 0")
        a, b = np.log(lo), np.log(hi)

        def g(t):
            return fun(np.exp(0.5 * (b - a) * t + 0.5 * (a + b)))
    elif variable == 'linear':
        a, b = lo, hi

        def g(t):
            return fun(0.5 * (b - a) * t + 0.5 * (a + b))
    else:
        raise ValueError(f"variable must be 'linear' or 'log', got {variable!r}")

    deg = 16
    last_tail = np.inf
    while True:
        c = cheb.chebinterpolate(g, deg)
        scale = max(np.max(np.abs(c)), 1e-300)
        tail = np.max(np.abs(c[-4:])) / scale
        floor = tail < 1e-11 and tail > 0.1 * last_tail
        if tail <= tol or floor or not np.any(c):
            cut = max(tol, tail) * scale
            keep = np.nonzero(np.abs(c) > cut)[0]
            n = int(keep[-1]) + 1 if len(keep) else 1
            return c[:n], (a, b)
        if deg >= max_degree:
            raise RuntimeError(
                f"Chebyshev fit on [{lo:g}, {hi:g}] ({variable}) did not resolve with "
                f"{deg} terms (tail {tail:.1e}); the function varies too fast on this "
                "interval.")
        last_tail = tail
        deg *= 2


def _chebyshev_cf(coeffs, t):
    """``sum_k c_k T_k(t)`` for a CoefficientFunction *t* in ``[-1, 1]``.

    Written as ``sum_k c_k cos(k theta)`` with ``theta = acos(t)``: every term
    refers to ``theta`` alone. Clenshaw's recurrence refers to its two previous
    terms, and an uncompiled CoefficientFunction evaluates such a graph as a tree,
    which costs Fibonacci(degree) operations per point (a degree-46 series did not
    finish evaluating at one point in two minutes).
    """
    theta = acos(t)
    out = CoefficientFunction(float(coeffs[0]))
    for k, c in enumerate(coeffs[1:], start=1):
        if c != 0.0:
            out = out + float(c) * cos(k * theta)
    return out


class RadialFunction:
    """A real function of ``r`` on ``[lo, hi]``: callable in numpy, and as an NGSolve
    CoefficientFunction of the mesh coordinate ``y`` (the radius)."""

    def __init__(self, fun, lo, hi, variable='linear', tol=CHEB_TOL):
        self.fun = fun
        self.lo, self.hi = float(lo), float(hi)
        self.variable = variable
        self.coeffs, (self._a, self._b) = chebyshev_coefficients(
            fun, lo, hi, variable, tol=tol)

    def __call__(self, r):
        return self.fun(np.asarray(r, dtype=float))

    def _t(self, r):
        a, b = self._a, self._b
        s = log(r) if self.variable == 'log' else r
        t = (2.0 * s - (a + b)) / (b - a)
        # Quadrature points of curved elements can sit a hair outside the fitted
        # interval; the series is clamped there rather than extrapolated.
        return IfPos(t - 1.0, 1.0, IfPos(-1.0 - t, -1.0, t))

    def cf(self, r=None):
        """The function as a CoefficientFunction of *r* (default ``y``)."""
        r = y if r is None else r
        return _chebyshev_cf(self.coeffs, self._t(r))

    def eval_series(self, r):
        """The fitted series at *r* (numpy), for checking it against :attr:`fun`."""
        r = np.asarray(r, dtype=float)
        s = np.log(r) if self.variable == 'log' else r
        t = np.clip((2.0 * s - (self._a + self._b)) / (self._b - self._a), -1.0, 1.0)
        return cheb.chebval(t, self.coeffs)

    @property
    def degree(self):
        return len(self.coeffs) - 1
