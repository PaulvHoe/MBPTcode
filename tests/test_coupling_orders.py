"""tests/coupling_orders.py on synthetic series with known coefficients.

fit_orders fits f(lambda) = sum_k c_k lambda^k element by element over seven couplings (COUPLINGS, 0.15 down to
0.025) and reads the leading order from the coefficients c_k (the module's docstring). The checks:

1. A complex polynomial of four elements inside the main model (orders 2 to 6): an element at lambda^2, one at
   lambda^3, one with a small lambda^2 part (2e-3 + 1e-3 i) under a lambda^3 part, and a zero element. Every c_k comes
   back within EXACT_TOL of the largest coefficient (measured 1.8e-11), the floor model (c_0 and c_1 with the orders 2
   to 4) fits the values worse than the main model, the leading orders per element are 2, 3, 2 and none, and the
   leading order of the norm is 2.
2. The same polynomial with relative noise 1e-10 on every value: c_2 and c_3 within NOISE_TOL relative (measured
   5.2e-8 over five draws).
3. A series beyond the model, lambda^3 / (1 - lambda / R), whose c_k is R^-(k - 3) from k = 3: at R = 2 and R = 1,
   c_3 within SERIES_TOL (measured 1.3e-5 and 2.6e-4) and the verdict 'order' for p = 3, and at R = 0.6 (lambda_max
   / R = 0.25) still 'order' with c_3 within FAR_TOL (measured 2.8e-3). At R = 0.3 (lambda_max / R = 0.5) the main
   model cannot separate the orders (c_3 off by 12 %, its spread above SPREAD_TOL) and the verdict is 'unresolved':
   the series is refused, not misread. lambda^4 read for p = 3 gives 'higher 4'.
4. A small lambda^2 part under a lambda^3 one, two elements 1e-3 lambda^2 and lambda^3 (1 + lambda / 2): the tests'
   extrapolated slope of the norm (and of the largest element) is 3.00, within SLOPE_TOL of 3, while the fit finds
   c_2 = 1e-3 within EXACT_TOL relative, the leading orders 2 and 3 per element, the verdict 'lower 2' for p = 3 and
   'order' for p = 2. This is how the charge leak's box term at lambda^2 hid under the cycle's lambda^3 (2026-12-07).
5. Noise against a real lower order, 100 draws each. On 0.05 lambda^3 (1 + 2 lambda), white noise of 1e-7 (12 % of
   the value at the smallest coupling) never gives 'lower' (measured: 'unresolved' every time, where a bar of 5
   standard errors instead of the Student-t bar gave 'lower' in 14), and a real part 1e-3 lambda^2 under noise of
   1e-10 gives 'lower 2' every time. A lambda^2 part with a 5 % share of f at the smallest coupling, under lambda^3
   (1 + lambda), gives 'lower 2' every time under relative noise 1e-6, and under relative noise 1e-4 never 'order'
   (measured: 'lower 2' in 40, 'unresolved' in 60).
6. The floor model. a lambda + lambda^3 read for p = 3 from lambda^2 gives 'order' at a = 1e-6 (the lambda term makes
   0.16 % of f at the smallest coupling) and 'lower 1' at a = 1e-5 (1.6 %) and 1e-3. a + lambda^2 read for p = 2 from
   lambda gives 'order' at a = 1e-7 and 'lower 0' at a = 1e-5 (1.6 %) and 1e-3.
7. A term two orders below p, a lambda^(p - 2) + lambda^p (1 + lambda) for p = 3 to 6 and a = 1e-5, 1e-3 and 0.1 (the
   term makes 1.6 % of f at the smallest coupling for a = 1e-5). Read from p - 1, where the order p - 2 is in no model
   for p > 3, it is never 'order' (measured: 'lower 1' for p = 3 through the floor model, 'unresolved' for p = 4 to
   6). Read from p - 2 it gives 'lower p - 2' in all 12 cases.
8. The interface: f is called once per coupling and in their order, the stacked values give the same fit, a zero
   quantity has no leading order (verdict 'unresolved', summary 'zero at every coupling'), and couplings that are not
   positive, repeated, not finite or too few for the model, values that do not match the couplings or are not finite,
   and a verdict for an order outside the main model raise ValueError. The significance bar is 31.6 standard errors
   for seven couplings (two degrees of freedom) and 8.61 for nine (four).

Run: python tests/test_coupling_orders.py (under a second on one thread), or under pytest.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from coupling_orders import COUPLINGS, SPREAD_TOL, fit_orders, slopes

#: exact data inside the model: coefficients relative to the largest, and the floor shares (rounding)
EXACT_TOL = 1e-9
#: relative noise 1e-10 on the values: c_2 and c_3 relative (measured 5.2e-8)
NOISE_TOL = 1e-6
#: c_3 of the series beyond the model at R = 2 and R = 1, relative (measured 1.3e-5 and 2.6e-4)
SERIES_TOL = 1e-3
#: c_3 of the series at R = 0.6, relative (measured 2.8e-3)
FAR_TOL = 1e-2
#: the tests' extrapolated slope of a lambda^3-dominated norm (measured 3.00)
SLOPE_TOL = 0.05
#: the smallest coupling
LAM_MIN = min(COUPLINGS)
#: b lambda^2 makes 5 % of b lambda^2 + lambda^3 (1 + lambda) at the smallest coupling
NEAR_B = 0.05 / 0.95 * LAM_MIN * (1 + LAM_MIN)

POLY = {2: np.array([0.7, 0.0, 2e-3 + 1e-3j, 0.0]), 3: np.array([-1.3, 1.1j, 0.4, 0.0]),
        4: np.array([0.4, -0.5, 0.0, 0.0]), 5: np.array([0.0, 0.3, 1.0, 0.0])}


def poly(lam):
    return sum(c * lam ** k for k, c in POLY.items())


def check(ok, label, detail=''):
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f'   ({detail})' if detail else ''))
    return bool(ok)


def check_exact_polynomial():
    fit = fit_orders(poly, lowest=2)
    biggest = max(np.abs(c).max() for c in POLY.values())
    err = max(np.abs(fit.coefficients[k] - POLY.get(k, 0.0)).max() for k in fit.orders) / biggest
    per = fit.leading_per_element().tolist()
    return check(err < EXACT_TOL and not fit.floor_better and per == [2, 3, 2, -1] and fit.leading() == 2,
                 'a polynomial inside the model: its coefficients, no floor, the leading orders 2, 3, 2 and none',
                 f'coefficients {err:.1e}, floor model residual {fit.floor_rss:.1e} against {fit.rss:.1e}, '
                 f'per element {per}, of the norm {fit.leading()}')


def check_noise():
    worst = 0.0
    for seed in range(5):
        rng = np.random.default_rng(seed)
        noisy = np.stack([poly(lam) * (1 + 1e-10 * rng.standard_normal(4)) for lam in COUPLINGS])
        fit = fit_orders(noisy, lowest=2)
        worst = max(worst, max(np.abs(fit.coefficients[k] - POLY[k]).max() / np.abs(POLY[k]).max() for k in (2, 3)))
    return check(worst < NOISE_TOL, 'relative noise 1e-10 on the values: c_2 and c_3', f'{worst:.1e} relative')


def check_series():
    ok = True
    for R in (2.0, 1.0, 0.6, 0.3):
        fit = fit_orders(lambda lam: np.array([lam ** 3 / (1 - lam / R)]), lowest=2)
        err = abs(fit.coefficients[3][0] - 1.0)
        detail = f'c_3 {err:.1e} off, spread of c_3 {fit.spread[3]:.0e}, verdict {fit.verdict(3)!r}'
        if R >= 0.6:
            tol = SERIES_TOL if R >= 1.0 else FAR_TOL
            ok &= check(err < tol and fit.verdict(3) == 'order', f'lambda^3 / (1 - lambda / {R}): order 3 and c_3',
                        detail)
        else:
            ok &= check(fit.verdict(3) == 'unresolved' and fit.spread[3] > SPREAD_TOL,
                        f'lambda^3 / (1 - lambda / {R}): unresolved, c_3 not resolved', detail)
    higher = fit_orders(lambda lam: np.array([lam ** 4]), lowest=2).verdict(3)
    ok &= check(higher == 'higher 4', 'lambda^4 read for p = 3: higher', repr(higher))
    return ok


def check_slopes_misread():
    values = np.stack([np.array([1e-3 * lam ** 2, lam ** 3 * (1 + 0.5 * lam)]) for lam in COUPLINGS])
    by_norm = slopes(values, COUPLINGS)[-1]
    by_max = slopes(values, COUPLINGS, norm=lambda x: np.abs(x).max())[-1]
    fit = fit_orders(values, lowest=1)
    c2 = abs(fit.coefficients[2][0] / 1e-3 - 1)
    per = fit.leading_per_element().tolist()
    return check(abs(by_norm - 3) < SLOPE_TOL and abs(by_max - 3) < SLOPE_TOL and c2 < EXACT_TOL and per == [2, 3]
                 and fit.verdict(2) == 'order' and fit.verdict(3) == 'lower 2',
                 '1e-3 lambda^2 under lambda^3: the slopes read 3, the fit finds the lambda^2 part',
                 f'extrapolated slopes {by_norm:.2f} (norm) and {by_max:.2f} (largest element), c_2 {c2:.0e} off, '
                 f'per element {per}, shares {", ".join(f"c{k} {s:.1e}" for k, s in fit.shares.items())}')


def check_noise_floor():
    def draws(make, lowest=2, p=3):
        out = [fit_orders(make(np.random.default_rng(seed)), lowest=lowest).verdict(p) for seed in range(100)]
        return {x: out.count(x) for x in sorted(set(out))}

    def absolute(c2, noise):
        return lambda rng: np.stack([np.array([c2 * lam ** 2 + 0.05 * lam ** 3 * (1 + 2 * lam)])
                                     + noise * rng.standard_normal(1) for lam in COUPLINGS])

    def relative(eps):
        return lambda rng: np.stack([np.array([NEAR_B * lam ** 2 + lam ** 3 * (1 + lam)])
                                     for lam in COUPLINGS]) * (1 + eps * rng.standard_normal((len(COUPLINGS), 1)))
    white, real = draws(absolute(0.0, 1e-7)), draws(absolute(1e-3, 1e-10))
    near_small, near_large = draws(relative(1e-6)), draws(relative(1e-4))
    ok = check(not any(k.startswith('lower') for k in white) and real == {'lower 2': 100},
               'white noise never reads as a lower order, a real lambda^2 part under small noise always does',
               f'noise 1e-7: {white}, 1e-3 lambda^2 under noise 1e-10: {real}')
    ok &= check(near_small == {'lower 2': 100} and 'order' not in near_large,
                'a 5 % lambda^2 share: found under relative noise 1e-6, never read as order 3 under 1e-4',
                f'1e-6: {near_small}, 1e-4: {near_large}')
    return ok


def check_floor_model():
    ok = True
    for a, want in ((1e-6, 'order'), (1e-5, 'lower 1'), (1e-3, 'lower 1')):
        fit = fit_orders(lambda lam: np.array([a * lam + lam ** 3]), lowest=2)
        share = a * LAM_MIN / (a * LAM_MIN + LAM_MIN ** 3)
        ok &= check(fit.verdict(3) == want, f'{a:.0e} lambda + lambda^3 read for p = 3: {want}',
                    f'share of the lambda term {share:.2%}, verdict {fit.verdict(3)!r}, floor model '
                    f'{"better" if fit.floor_better else "worse"}')
    for a, want in ((1e-7, 'order'), (1e-5, 'lower 0'), (1e-3, 'lower 0')):
        fit = fit_orders(lambda lam: np.array([a + lam ** 2]), lowest=1)
        share = a / (a + LAM_MIN ** 2)
        ok &= check(fit.verdict(2) == want, f'{a:.0e} + lambda^2 read for p = 2: {want}',
                    f'share of the constant {share:.2%}, verdict {fit.verdict(2)!r}')
    return ok


def check_gap_order():
    above, below = {}, {}
    for p in (3, 4, 5, 6):
        for a in (1e-5, 1e-3, 1e-1):
            values = np.stack([np.array([a * lam ** (p - 2) + lam ** p * (1 + lam)]) for lam in COUPLINGS])
            above[p, a] = fit_orders(values, lowest=p - 1).verdict(p)
            below[p, a] = fit_orders(values, lowest=p - 2).verdict(p)
    named = {p: sorted({v for (q, _), v in above.items() if q == p}) for p in (3, 4, 5, 6)}
    ok = check('order' not in above.values(),
               'a lambda^(p - 2) term under the fit from p - 1: refused, never order',
               ', '.join(f'p = {p}: {v}' for p, v in named.items()))
    wrong = {k: v for k, v in below.items() if v != f'lower {k[0] - 2}'}
    ok &= check(not wrong, 'the same under the fit from p - 2: lower p - 2', f'misread {wrong}' if wrong else '12 of 12')
    return ok


def refuses(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


def check_interface():
    calls = []

    def f(lam):
        calls.append(lam)
        return poly(lam)
    by_call = fit_orders(f, lowest=2)
    by_values = fit_orders(np.stack([poly(lam) for lam in COUPLINGS]), lowest=2)
    same = max(np.abs(by_call.coefficients[k] - by_values.coefficients[k]).max() for k in by_call.orders)
    zero = fit_orders(lambda lam: np.zeros(3), lowest=2)
    nine = (0.15, 0.125, 0.1, 0.075, 0.05, 0.035, 0.025, 0.02, 0.015)
    bars = (by_values.bar, fit_orders(poly, nine, lowest=2).bar)
    refusals = [refuses(lambda: fit_orders(poly, (0.1, 0.05, 0.0, 0.025, 0.2, 0.3, 0.4))),
                refuses(lambda: fit_orders(poly, (0.1, 0.05, 0.05, 0.025, 0.2, 0.3, 0.4))),
                refuses(lambda: fit_orders(poly, (0.1, 0.05, 0.025, 0.2, 0.3), terms=5)),
                refuses(lambda: fit_orders(np.zeros((6, 2)), COUPLINGS)),
                refuses(lambda: fit_orders(poly, (0.15, 0.125, np.nan, 0.075, 0.05, 0.035, 0.025))),
                refuses(lambda: fit_orders(poly, (0.15, 0.125, np.inf, 0.075, 0.05, 0.035, 0.025))),
                refuses(lambda: fit_orders(np.full((len(COUPLINGS), 2), np.nan), COUPLINGS)),
                refuses(lambda: by_values.verdict(1)), refuses(lambda: by_values.verdict(7))]
    return check(calls == list(COUPLINGS) and same == 0.0 and zero.leading() is None and zero.verdict(2) == 'unresolved'
                 and zero.summary() == 'zero at every coupling' and all(refusals)
                 and abs(bars[0] - 31.6) < 0.05 and abs(bars[1] - 8.61) < 0.05,
                 'one call per coupling in order, values or callable alike, a zero quantity, the refusals, the bar',
                 f'calls {len(calls)}, values against callable {same:.0e}, refusals {refusals}, bar {bars[0]:.2f} '
                 f'for seven couplings and {bars[1]:.2f} for nine')


def run():
    print('-- 1. a polynomial inside the model')
    ok = check_exact_polynomial()
    print('\n-- 2. noise on the values')
    ok &= check_noise()
    print('\n-- 3. series beyond the model')
    ok &= check_series()
    print('\n-- 4. what the slopes miss')
    ok &= check_slopes_misread()
    print('\n-- 5. noise against a real lower order')
    ok &= check_noise_floor()
    print('\n-- 6. the floor model')
    ok &= check_floor_model()
    print('\n-- 7. a term two orders below p')
    ok &= check_gap_order()
    print('\n-- 8. the interface')
    ok &= check_interface()
    print('\nALL PASSED' if ok else '\nFAILURES DETECTED')
    return ok


def test_coupling_orders():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
