"""The set-valued AAA rational fit (Base.utils.grids.analytic_continuation.AAAFit, fast).

AAAFit continues the columns F_k(z) of a set of functions sampled at points Z_i by one barycentric rational function
per column, r_k = N_k / Q, whose denominator Q, and so whose poles, the columns share. The checks:

1. Shared poles: five columns c_sk [1 / (z - w_s) - 1 / (z + w_s)] over six pole pairs w_s (0.31 to 1.7) with random
   positive c_sk, sampled at z = i Omega_m, Omega_m = 2 m pi / 50 for m = -24 .. 24. The fit's poles lie within
   POLE_TOL of the twelve +-w_s (measured 3.4e-12), its residues at them within RESIDUE_TOL of c_sk relative to the
   largest (2.0e-11), its values at points off the samples (on the imaginary axis and off it) within VALUE_TOL
   relative (4.3e-12), and it passes through every support point exactly.
2. One column: 1 / (z - 2) + 1 / (z + 3) - 1/2 at eight points of the imaginary axis gives back its poles 2 and -3
   within POLE_TOL and its residues 1 and 1, a one-dimensional F giving one-dimensional values and residues.
3. max_terms caps the support points, and the refusals: fewer than two samples, a repeated sample point, samples or
   values that are not finite, values whose first axis is not the samples', and a max_terms that is not a positive
   integer.

Run: python tests/test_aaa_fit.py (under a second), or under pytest.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np

from src.Base.utils.grids.analytic_continuation import AAAFit

#: the fit's poles against the exact ones, in the units of the poles (rounding: measured 3.4e-12)
POLE_TOL = 1e-10
#: the residues against the exact ones, relative to the largest (measured 2.0e-11)
RESIDUE_TOL = 1e-9
#: the fit's values off the samples, relative to the largest value (measured 4.3e-12)
VALUE_TOL = 1e-10


def check(ok, label, detail=''):
    print(f"  [{'ok' if ok else 'FAIL'}] {label}" + (f'   ({detail})' if detail else ''))
    return bool(ok)


def shared_pole_data():
    """Six pole pairs shared by five columns with positive weights, and the sample points."""
    w = np.array([0.31, 0.45, 0.52, 0.8, 1.1, 1.7])
    c = np.random.default_rng(1).random((6, 5)) ** 2
    Z = 1j * 2 * np.pi / 50 * np.arange(-24, 25)

    def f(z):
        z = np.asarray(z, dtype=complex)[:, None]
        return sum(c[s][None, :] * (1 / (z - w[s]) - 1 / (z + w[s])) for s in range(6))
    return w, c, Z, f


def check_shared_poles():
    ok = True
    w, c, Z, f = shared_pole_data()
    fit = AAAFit(Z, f(Z))
    p = fit.poles()
    exact = np.concatenate([w, -w])
    pole_err = max(np.abs(p - x).min() for x in exact)
    spurious = [x for x in p if np.abs(exact - x).min() > POLE_TOL]
    ok &= check(pole_err < POLE_TOL and not spurious, 'the five columns\' fit has the twelve shared poles and no other',
                f'{len(p)} poles, largest error {pole_err:.1e}, support {len(fit.z)}')
    res = fit.residues(w)
    res_err = np.abs(res - c).max() / c.max()
    ok &= check(res_err < RESIDUE_TOL, 'its residues at +w_s are the columns\' weights', f'{res_err:.1e} relative')
    off = np.concatenate([1j * np.linspace(0.05, 3.0, 17), np.array([0.2 + 0.1j, 1.3 - 0.4j, -0.7 + 0.05j])])
    val_err = np.abs(fit(off) - f(off)).max() / np.abs(f(off)).max()
    ok &= check(val_err < VALUE_TOL, 'its values off the samples are the functions\'', f'{val_err:.1e} relative')
    at_support = np.array_equal(fit(fit.z), fit.f)
    ok &= check(at_support, 'it passes through every support point exactly', 'bitwise')
    return ok


def check_one_column():
    ok = True
    Z = np.array([0.1j, 0.5j, 1.0j, 2.0j, 3.0j, 5.0j, 8.0j, 12.0j])

    def f(z):
        return 1.0 / (z - 2.0) + 1.0 / (z + 3.0) - 0.5
    fit = AAAFit(Z, f(Z))
    p = np.sort_complex(fit.poles())
    res = fit.residues(p)
    pole_err = np.abs(p - np.array([-3.0, 2.0])).max() if len(p) == 2 else np.inf
    res_err = np.abs(res - 1.0).max() if len(p) == 2 else np.inf
    ok &= check(pole_err < POLE_TOL and res_err < RESIDUE_TOL, 'one column: the poles 2 and -3 with residues 1',
                f'{len(p)} poles, pole error {pole_err:.1e}, residue error {res_err:.1e}')
    q = np.array([0.3j, 4.0j, 1.0 + 0.5j])
    shapes = fit(q).shape == (3,) and res.shape == (2,)
    ok &= check(shapes and np.abs(fit(q) - f(q)).max() < VALUE_TOL, 'a one-dimensional F gives one-dimensional values '
                'and residues, equal to the function\'s', f'{np.abs(fit(q) - f(q)).max():.1e}')
    return ok


def check_terms_and_refusals():
    ok = True
    w, c, Z, f = shared_pole_data()
    capped = AAAFit(Z, f(Z), max_terms=5)
    ok &= check(len(capped.z) == 5, 'max_terms = 5 stops the fit at five support points', f'{len(capped.z)}')
    cases = {'one sample': (Z[:1], f(Z[:1])), 'a repeated point': (np.r_[Z[:3], Z[:1]], f(np.r_[Z[:3], Z[:1]])),
             'a value that is not finite': (Z, np.where(np.arange(len(Z))[:, None] == 3, np.nan, f(Z))),
             'a sample that is not finite': (np.r_[Z[:-1], np.inf], f(Z)),
             'values of another length': (Z, f(Z)[:-1]), 'samples of two dimensions': (Z[:, None], f(Z))}
    for what, (z, F) in cases.items():
        try:
            AAAFit(z, F)
            ok &= check(False, f'refused: {what}', 'not refused')
        except ValueError as e:
            ok &= check(True, f'refused: {what}', str(e)[:70])
    for bad in (0, True, 1.5, -2):
        try:
            AAAFit(Z, f(Z), max_terms=bad)
            ok &= check(False, f'refused: max_terms = {bad!r}', 'not refused')
        except ValueError:
            ok &= check(True, f'refused: max_terms = {bad!r}')
    return ok


def run():
    print('-- 1. shared poles')
    ok = check_shared_poles()
    print('\n-- 2. one column')
    ok &= check_one_column()
    print('\n-- 3. max_terms and the refusals')
    ok &= check_terms_and_refusals()
    print('\nALL PASSED' if ok else '\nFAILURES DETECTED')
    return ok


def test_aaa_fit():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
