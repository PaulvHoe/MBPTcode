"""Orders in the coupling read from least-squares coefficients instead of log-log slopes.

An order check asks for the lowest power p of the coupling lambda at which a quantity f(lambda) is nonzero, that is f
vanishing through lambda^(p - 1). The Hedin tests read p from slopes such as log2(|f(lambda)| / |f(lambda / 2)|) over
three couplings. A slope mixes neighbouring orders, and a norm or a maximum over elements can switch between elements
of different orders as lambda changes (a box artifact at lambda^2 in one element under a lambda^3 term in another).
fit_orders fits f = sum_k c_k lambda^k element by element over about seven couplings and reads p from the coefficients
c_k instead.

The fit. With t = lambda / lambda_max (lambda_max the largest coupling) and L the main model's lowest order, it solves
f(lambda) / t^L = sum_k a_k t^(k - L) by least squares and returns c_k = a_k / lambda_max^k. Dividing by t^L puts the
couplings on a common footing: when f goes as lambda^p, f / t^L goes as t^(p - L), so with L = p - 1 the smallest
coupling weighs lambda_min / lambda_max of the largest instead of (lambda_min / lambda_max)^p. It fits these models to
the same values:

- the main model, the orders L to L + terms - 1,
- the extended model, one order more, which shows the main model's truncation,
- the subsets, the main model without the largest coupling and without the smallest,
- the floor model (when L > 0): the orders below L among 0 and 1, with the main model's lowest orders up to the same
  number of orders as the main model, fitted to the same values and on the same two subsets. It asks whether a
  coupling-independent c_0 or a c_1 describes the values better than the main model's top orders do.

The orders from 2 to L - 1 are in no model. A term there makes the main model misfit, so it shows as 'unresolved', or
as 'lower L' when the main model's c_L takes it up. A fit from lower down (smaller L) locates it.

The verdict. The share of order k is ||c_k|| lambda_min^k / sum_j ||c_j|| lambda_min^j, the part of f that order k
makes at the smallest coupling lambda_min, with the norms taken over the elements and the sum over the model's orders
j (per element the same with absolute values). The spread of c_k is its largest relative change ||c'_k - c_k|| /
||c_k|| over the other models, c'_k being the other model's coefficient (zero where that model lacks the order): the
extended model and the subsets for the main model, the subsets for the floor model. The standard error of c_k comes
from its own model's residual: per element sigma^2 = |r|^2 / (n - m), with r the residual over the n couplings and m
the model's number of orders, times the diagonal of (A^T A)^-1 of the model's design matrix A, and its norm over the
elements. An order is significant when ||c_k|| exceeds `bar` standard errors, the two-sided Student-t quantile at
FALSE_ALARM for the model's n - m degrees of freedom, never below SIGMAS (31.6 for seven couplings and five orders).
With two degrees of freedom the variance itself is poorly known, and a bar of 5 standard errors lets pure noise through
as an order about 4 % of the time per order (2026-12-08: white noise at 12 % of the smallest value read 'lower' in 42
of 300 draws). The residual holds the truncation of the series as well as noise, so a series that converges slowly
over the couplings gives large errors, and its low orders come out not significant rather than wrong.

OrderFit.verdict(p) reads the order p of a check, p among the main model's orders:
- 'lower k': an order k below p makes more than share_tol of f at the smallest coupling, is significant and is
  stable (spread below STABLE_TOL, a test that does not rest on the residual's variance). For the floor model's c_0
  and c_1 the floor model must also fit the values better than the main model (a smaller sum of squared residuals,
  with the same number of orders),
- 'unresolved': such an order is not significant or not stable, or c_p is not significant or moves by spread_tol or
  more,
- 'higher k': every order up to p makes less than share_tol, and the leading order is k > p,
- 'order': none of these, f goes as lambda^p.
The leading order is the lowest order of the main model whose share exceeds share_tol. Per element
(leading_per_element, which summary() prints and verdict() does not use), an order counts only where its coefficient
exceeds `bar` times that element's standard error.

slopes() gives the tests' own slopes of a norm over the same values, for comparison, on couplings that fall by a
constant ratio (halving in the tests). Checked on synthetic series by
tests/test_coupling_orders.py.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import t as student_t

#: seven couplings that hold the tests' three (0.1, 0.05 and 0.025, and the dimer tests' 0.1 and 0.05)
COUPLINGS = (0.15, 0.125, 0.1, 0.075, 0.05, 0.035, 0.025)
#: an order is present when its share of f at the smallest coupling exceeds this
SHARE_TOL = 1e-2
#: the leading coefficient is resolved when no other model moves it by more than this, relative
SPREAD_TOL = 0.05
#: an element whose size at the smallest coupling is below this fraction of the largest element's gets no order
ELEMENT_TOL = 1e-8
#: an order is significant when its coefficient exceeds `bar` standard errors, and the bar never goes below this
SIGMAS = 5.0
#: the chance per order that noise alone passes the bar: the bar is the two-sided Student-t quantile at this
#: probability for the model's degrees of freedom (31.6 standard errors for two, 8.6 for four)
FALSE_ALARM = 1e-3
#: a lower order counts as present only when, besides significant, no other model moves it by this much or more
STABLE_TOL = 0.5
#: the main model's number of orders: five resolve lambda^3 / (1 - lambda / R) as order 3 over COUPLINGS down to a
#: radius R = 0.6 (tests/test_coupling_orders.py), with two degrees of freedom left for the errors
TERMS = 5


def evaluate(f, couplings=COUPLINGS):
    """f(lambda) at each coupling, stacked as (n_couplings, *shape)."""
    return np.stack([np.asarray(f(lam)) for lam in couplings])


def _solve(t, g, orders, lowest):
    """Least squares of g / t^lowest on the columns t^(k - lowest), k in orders. g is (n_couplings, n_elements).
    Returns the coefficients a (len(orders), n_elements), the largest residual relative to the largest
    |g / t^lowest|, the residual's variance per element (|r|^2 / (n - m), nan for n = m), the sum of squared
    residuals and diag (A^T A)^-1."""
    A = np.stack([t ** (k - lowest) for k in orders], axis=1)
    rhs = g / t[:, None] ** lowest
    a = np.linalg.lstsq(A, rhs, rcond=None)[0]
    r = A @ a - rhs
    scale = np.abs(rhs).max()
    dof = len(t) - len(orders)
    rss = (np.abs(r) ** 2).sum(axis=0)
    var = rss / dof if dof > 0 else np.full(rhs.shape[1], np.nan)
    return (a, (float(np.abs(r).max() / scale) if scale > 0 else 0.0), var, float(rss.sum()),
            np.diag(np.linalg.pinv(A.T @ A)))


def _spread(coeffs, variants):
    """{k: the largest relative change of coeffs[k] over the variants (dicts of the same form)}."""
    out = {}
    for k, c in coeffs.items():
        size = np.linalg.norm(c)
        changes = [np.linalg.norm(v.get(k, 0.0 * c) - c) / size for v in variants] if size > 0 else []
        out[k] = float(max(changes)) if changes else (0.0 if size > 0 else np.inf)
    return out


@dataclass
class OrderFit:
    """The fits of one quantity. coefficients, floor and each entry of variants and floor_variants map an order k to
    c_k, an array of the quantity's shape. stderr and floor_stderr map k to the standard error of c_k per element.
    rss and floor_rss are the two models' sums of squared residuals (of f / t^L, over couplings and elements), and dof
    their degrees of freedom n - m (both models hold the same number of orders)."""
    couplings: np.ndarray
    values: np.ndarray
    orders: tuple
    coefficients: dict
    residual: float
    stderr: dict
    variants: dict = field(default_factory=dict)
    rss: float = np.nan
    floor_orders: tuple = ()
    floor: dict = field(default_factory=dict)
    floor_stderr: dict = field(default_factory=dict)
    floor_variants: dict = field(default_factory=dict)
    floor_rss: float = np.nan
    dof: int = 0

    @property
    def bar(self):
        """The significance bar in standard errors: the two-sided Student-t quantile at FALSE_ALARM for dof degrees
        of freedom, never below SIGMAS (SIGMAS without degrees of freedom)."""
        return max(SIGMAS, float(student_t.ppf(1 - FALSE_ALARM / 2, self.dof))) if self.dof > 0 else SIGMAS

    def _weights(self, coeffs, per_element=False):
        lam = self.couplings.min()
        if per_element:
            return {k: np.abs(c) * lam ** k for k, c in coeffs.items()}
        return {k: float(np.linalg.norm(c)) * lam ** k for k, c in coeffs.items()}

    @property
    def norms(self):
        """{k: ||c_k||} of the main model."""
        return {k: float(np.linalg.norm(c)) for k, c in self.coefficients.items()}

    @property
    def errors(self):
        """{k: the norm over the elements of c_k's standard error} of the main model."""
        return {k: float(np.linalg.norm(e)) for k, e in self.stderr.items()}

    @property
    def shares(self):
        """{k: share of order k at the smallest coupling} of the main model."""
        w = self._weights(self.coefficients)
        total = sum(w.values())
        return {k: (v / total if total > 0 else 0.0) for k, v in w.items()}

    def _floor_low(self):
        return {k: c for k, c in self.floor.items() if k not in self.coefficients}

    @property
    def floor_shares(self):
        """{k: share of the floor model's c_k at the smallest coupling, against the floor model's own sum} for its
        orders below the main model's (empty without a floor model)."""
        total = sum(self._weights(self.floor).values())
        return {k: (v / total if total > 0 else 0.0) for k, v in self._weights(self._floor_low()).items()}

    @property
    def floor_significant(self):
        """{k: whether the floor model's c_k exceeds `bar` of its own standard errors} for its orders below the main
        model's."""
        out, bar = {}, self.bar
        for k, c in self._floor_low().items():
            err = float(np.linalg.norm(self.floor_stderr[k]))
            out[k] = bool(np.linalg.norm(c) > bar * err) if np.isfinite(err) else False
        return out

    @property
    def floor_spread(self):
        """{k: the largest relative change of the floor model's c_k over its subsets} for its orders below the main
        model's."""
        return {k: v for k, v in _spread(self.floor, self.floor_variants.values()).items() if k not in self.coefficients}

    @property
    def floor_better(self):
        """Whether the floor model leaves a smaller sum of squared residuals than the main model."""
        return bool(self.floor_rss < self.rss)

    @property
    def spread(self):
        """{k: the largest relative change of c_k over the other models} for the main model's orders."""
        return _spread(self.coefficients, self.variants.values())

    def significant(self, k):
        """Whether the main model's c_k exceeds `bar` standard errors (with no error estimate, whether it is
        nonzero)."""
        err = self.errors[k]
        return bool(self.norms[k] > self.bar * err) if np.isfinite(err) else self.norms[k] > 0

    def leading(self, share_tol=SHARE_TOL):
        """The lowest order of the main model whose share exceeds share_tol (None for a zero quantity)."""
        present = [k for k, s in self.shares.items() if s > share_tol]
        return min(present) if present else None

    def leading_per_element(self, share_tol=SHARE_TOL, element_tol=ELEMENT_TOL):
        """The leading order of each element, an int array of the quantity's shape: the lowest order whose share of
        the element at the smallest coupling exceeds share_tol and whose coefficient exceeds `bar` times the element's
        standard error. -1 where no order qualifies, or where the element's size at the smallest coupling
        (sum_k |c_k| lambda_min^k) is below element_tol of the largest element's."""
        w = self._weights(self.coefficients, per_element=True)
        total = sum(w.values())
        out = np.full(total.shape, -1, dtype=int)
        big = total > element_tol * total.max() if total.max() > 0 else np.zeros(total.shape, bool)
        bar = self.bar
        for k in sorted(w, reverse=True):
            err = np.nan_to_num(self.stderr[k], nan=np.inf)
            out[big & (w[k] > share_tol * total) & (np.abs(self.coefficients[k]) > bar * err)] = k
        return out

    def verdict(self, p, share_tol=SHARE_TOL, spread_tol=SPREAD_TOL):
        """'order', 'lower k', 'higher k' or 'unresolved' for the order p, one of the main model's orders (the
        module's docstring)."""
        if p not in self.coefficients:
            raise ValueError(f'p = {p} is not among the main model\'s orders {self.orders}')
        if not any(self.norms.values()):
            return 'unresolved'
        shares, spread = self.shares, self.spread
        low = [k for k in self.orders if k < p and shares[k] > share_tol]
        real = [k for k in low if self.significant(k) and spread[k] < STABLE_TOL]
        low_floor = [k for k, s in self.floor_shares.items() if s > share_tol] if self.floor_better else []
        significant, stable = self.floor_significant, self.floor_spread
        real += [k for k in low_floor if significant[k] and stable[k] < STABLE_TOL]
        if real:
            return f'lower {min(real)}'
        if low or low_floor:
            return 'unresolved'
        lead = self.leading(share_tol)
        if lead is not None and lead > p:
            return f'higher {lead}'
        if not self.significant(p) or spread[p] >= spread_tol:
            return 'unresolved'
        return 'order'

    def has_order(self, p, share_tol=SHARE_TOL, spread_tol=SPREAD_TOL):
        """verdict(p) == 'order'."""
        return self.verdict(p, share_tol, spread_tol) == 'order'

    def summary(self, share_tol=SHARE_TOL):
        """One line: ||c_k|| with its share, spread and size in standard errors per order, the floor model's low
        orders, the leading orders, the residual and the significance bar."""
        if not any(self.norms.values()):
            return 'zero at every coupling'
        cells = [f'c{k} {self.norms[k]:.3e} ({self.shares[k]:.1e}, spread {self.spread[k]:.0e}, '
                 f'{self.norms[k] / self.errors[k] if self.errors[k] > 0 else np.inf:.0e} sigma)' for k in self.orders]
        sig, stable = self.floor_significant, self.floor_spread
        floor = ', '.join(f'c{k} {s:.0e} ({"significant" if sig[k] else "not significant"}, spread {stable[k]:.0e})'
                          for k, s in self.floor_shares.items())
        if floor:
            ratio = self.floor_rss / self.rss if self.rss > 0 else np.inf
            floor += (f', {"fits better" if self.floor_better else "fits worse"} than the main model (its sum of '
                      f'squared residuals {ratio:.1e} times the main model\'s)')
        per = self.leading_per_element(share_tol)
        found = sorted(set(per[per >= 0].ravel().tolist()))
        return (', '.join(cells) + (f'; floor {floor}' if floor else '') + f'; leading {self.leading(share_tol)}'
                + f' (per element {found}); residual {self.residual:.0e}; bar {self.bar:.1f} sigma')


def fit_orders(f, couplings=COUPLINGS, lowest=0, terms=TERMS):
    """The coefficient fits of f, a callable f(lambda) returning an array or the values already stacked as
    (n_couplings, *shape), over the couplings (finite, positive, distinct). The main model holds the orders lowest to
    lowest + terms - 1 and needs at least terms + 1 couplings. Returns an OrderFit."""
    lam = np.asarray(couplings, dtype=float)
    if lam.ndim != 1 or not np.all(np.isfinite(lam)) or np.any(lam <= 0) or len(set(lam.tolist())) != len(lam):
        raise ValueError('fit_orders needs distinct, finite, positive couplings')
    if len(lam) < terms + 1:
        raise ValueError(f'fit_orders needs at least terms + 1 = {terms + 1} couplings, got {len(lam)}')
    values = evaluate(f, lam) if callable(f) else np.asarray(f)
    if values.shape[0] != len(lam):
        raise ValueError(f'{values.shape[0]} values for {len(lam)} couplings')
    if not np.all(np.isfinite(values)):
        raise ValueError('fit_orders needs finite values')
    shape = values.shape[1:]
    g = values.reshape(len(lam), -1)
    top = lam.max()
    t = lam / top
    subsets = [np.arange(len(lam)) != int(np.argmax(lam)), np.arange(len(lam)) != int(np.argmin(lam))]

    def model(orders, keep=slice(None)):
        a, resid, var, rss, diag = _solve(t[keep], g[keep], orders, lowest)
        coeffs = {k: (a[i] / top ** k).reshape(shape) for i, k in enumerate(orders)}
        errs = {k: (np.sqrt(var * diag[i]) / top ** k).reshape(shape) for i, k in enumerate(orders)}
        return coeffs, resid, errs, rss

    orders = tuple(range(lowest, lowest + terms))
    coefficients, residual, stderr, rss = model(orders)
    variants = {'extended': model(orders + (orders[-1] + 1,))[0]} if terms + 2 <= len(lam) else {}
    for name, keep in zip(('without the largest', 'without the smallest'), subsets):
        variants[name] = model(orders, keep)[0]
    fit = OrderFit(lam, values, orders, coefficients, residual, stderr, variants, rss, dof=len(lam) - terms)
    low = tuple(k for k in (0, 1) if k < lowest)
    if low:
        fit.floor_orders = low + orders[:terms - len(low)]
        fit.floor, _, errs, fit.floor_rss = model(fit.floor_orders)
        fit.floor_stderr = {k: errs[k] for k in low}
        fit.floor_variants = {name: model(fit.floor_orders, keep)[0]
                              for name, keep in zip(('without the largest', 'without the smallest'), subsets)}
    return fit


def slopes(values, couplings, at=(0.1, 0.05, 0.025), norm=np.linalg.norm):
    """The tests' slopes of norm(f) over the couplings `at` (each among couplings to a relative 1e-12, values stacked
    as fit_orders takes them): s_i = log(norm f(at_i) / norm f(at_(i+1))) / log(at_i / at_(i+1)). For three couplings
    that fall by one ratio r = at_0 / at_1 = at_1 / at_2 the extrapolated slope (r s_2 - s_1) / (r - 1) is appended,
    which removes a next order linear in lambda and is the tests' 2 s_2 - s_1 for halving couplings (three couplings
    with two ratios raise ValueError). Returns the list of s_i, with the extrapolated slope appended."""
    lam = np.asarray(couplings, dtype=float)

    def index(a):
        hit = np.flatnonzero(np.isclose(lam, a, rtol=1e-12, atol=0.0))
        if len(hit) != 1:
            raise ValueError(f'the coupling {a} is not among {tuple(lam.tolist())}')
        return int(hit[0])

    v = [norm(np.asarray(values)[index(a)]) for a in at]
    s = [float(np.log(v[i] / v[i + 1]) / np.log(at[i] / at[i + 1])) for i in range(len(at) - 1)]
    if len(s) != 2:
        return s
    r = at[0] / at[1]
    if not np.isclose(at[1] / at[2], r, rtol=1e-9, atol=0.0):
        raise ValueError(f'the couplings {tuple(at)} fall by two ratios, so no slope is extrapolated')
    return s + [(r * s[1] - s[0]) / (r - 1)]
