"""BSE(2) excitation energies (van Hoegaerden and Foerster): the second-order
kernel of `second_order_kernel` on the bare first-order BSE, and the dBSE(2)
dynamical correction.

    A = A(1) + sym A(2)(0),   B = B(1) + sym B(2),   sym M = (M + M^T) / 2.

A(1) and B(1) are the TDHF blocks with bare v at the energies eps, as in the
paper's second cycle; first_order='screened' puts W0 in their direct term, the
double-counting 'exch' variant of the SI. eps are the quasiparticle energies of
the sequence's previous cycle: Sigma_TDHF@L_TDHF for BSE(2)@HF, G0F2 for
BSE(1)@GF2 and Sigma_BSE@L_BSE for BSE(2)@GW, the orbitals staying RHF; naming
the sequence runs it first (`second_order_qp.qp_sequence`, AMS's cycles and
root rule). W0 is the static RPA at those same energies, with Tamm-Dancoff
screening when tda is set, as the paper's TDA runs screen in every cycle;
qp_tda sets the sequence's Tamm-Dancoff switch apart from this last cycle's,
so that tda=True with qp_tda=False keeps the TDA in the final BSE(2) and its W0
only, on the energies of the full sequence. rings=False drops the kernel's two
ring terms 2(ab|kc)(kc|ij) (second_order_kernel.RING_TERMS), the second-order
piece of the RPA screening of the direct term: first_order='screened' with
rings=False keeps W0 in A(1) and B(1) and removes the double counting that
the paper's appendix finds between A(1) and A(2), and its counterpart between
B(1) and B(2).

dBSE(2) takes one renormalized Newton step from each static root (Omega, X, Y),
normalized as X^T X - Y^T Y = 1:

    dOmega    = X^T [A(2)(+Omega) - A(2)(0)] X + Y^T [A(2)(-Omega) - A(2)(0)] Y
    slope     = X^T A(2)'(+Omega) X - Y^T A(2)'(-Omega) Y,    zeta = 1 / (1 - slope)
    Omega_dyn = Omega + zeta dOmega

with Y = 0 under the TDA. B(2) does not depend on omega, so it adds nothing.
These are the signs of the paper's corrected Eqs. 29 and 33 and of the Fortran
Dynamicperturbation. The paper's runs corrected the lowest 30 roots.

l1='L1' drops the paper's approximation (ii), L^(1) -> L_0^(2): the kernel is
`first_cycle_kernel.FirstCycleKernel`, the derivative of Sigma_c^(1) with the
first cycle's response L^(1) kept (TDHF for kernel 'v', the static BSE with W0
for the screened rules), mirror-averaged and then symmetrized like the paper's
kernel. Its B(2) depends on omega, so dBSE(2) gains the terms
X^T [B(+Omega) - B(0)] Y + Y^T [B(-Omega) - B(0)] X and their slopes
X^T B'(+Omega) Y - Y^T B'(-Omega) X. Both parts are the one form
z^T M(w) z = X^T A(w) X + Y^T A(-w) Y + X^T B(w) Y + Y^T B(-w) X: dOmega is
z^T M(Omega) z less the static form (from the static A(2) and B(2)) and the
slope is its derivative at Omega, by central differences (step DYN_STEP).
The kernel gives the form from its general seed (FirstCycleKernel.form), two
seed evaluations per frequency and vertex slot, so a root costs six seed
evaluations (twelve for '2sosex', which share their slot-independent part),
each a few hundred times cheaper than the whole kernel at paper sizes. L^(1)
is the first cycle's response, so it takes the sequence's Tamm-Dancoff
switch (qp_tda, else tda), its W0 included: with tda=True, qp_tda=False and a
screened rule, L^(1)'s bosons and its own kernel v - W0 are the full
sequence's, with W0 screened in full RPA, while the vertex kernel's W0 stays
this last cycle's (TDA-screened, as in A(2) and B(2) of the paper's kernel).
"""
import numpy as np
from pyscf import scf

from src.Base.numerical_flags import collecting, flag, gathered
from src.Base.pyscf.pyscf_interface import get_density_fitting_coefficients
from src.SingleReference.BSE.second_order_qp import qp_sequence
from src.SingleReference.LinearResponse.first_cycle_kernel import RESPONSES, FirstCycleKernel
from src.SingleReference.LinearResponse.casida import CasidaSolver
from src.SingleReference.LinearResponse.linear_response import LinearResponseSolver
from src.SingleReference.LinearResponse.second_order_kernel import (
    CHANNELS, SecondOrderKernel, static_screening_aux)

#: How A(1) and B(1) treat the direct term: bare v (the paper) or W0 (the SI's 'exch').
FIRST_ORDER = ('bare', 'screened')
#: The central-difference step of dBSE(2)'s slopes with l1='L1' (Ha).
DYN_STEP = 1e-4


def _sym(M):
    return 0.5 * (M + M.T)


def second_order_bse(mf, eps=None, kernel='2sosex', spin='singlet', tda=False,
                     channels=CHANNELS, first_order='bare', W_aux=None,
                     dynamical_roots=30, qp_tda=None, rings=True, l1='L0'):
    """Static BSE(2) roots and their dBSE(2) correction for a closed-shell RHF.

    mf: the converged RHF; its orbitals are kept. eps: the energies on the
    diagonal and in the denominators (Ha, all orbitals), the mean field's when
    None, or the name of a quasiparticle sequence of `second_order_qp.
    QP_SEQUENCES` ('Sigma_TDHF@L_TDHF', 'Sigma_BSE@L_BSE', 'G0F2', 'G0W0'),
    run first and its last cycle's energies used.
    kernel: the W-slot rule of SecondOrderKernel ('v' for BSE(2)@HF and
    BSE(1)@GF2, '2sosex' for BSE(2)@GW, 'average'). spin: 'singlet' or
    'triplet'. tda: drop B, and screen W0 in the Tamm-Dancoff approximation.
    channels: the kernel sums kept, 'pp' and 'hh' both off being the paper's
    'pp off'. first_order: one of FIRST_ORDER. W_aux: the static W0 in the
    whitened auxiliary basis, built at eps when None and the kernel or
    first_order needs it. dynamical_roots: how many of the lowest roots get the
    dBSE(2) step. qp_tda: the Tamm-Dancoff switch of the sequence eps names
    (every response of its cycles); None takes tda, as the paper's runs did
    (tda=True: the TDA in every cycle). tda=True with qp_tda=False: the
    sequence full, the TDA in this last cycle only (B dropped, W0 screened in
    the TDA). Refused when eps names no sequence. rings: False drops the two
    ring terms of A(2) and B(2) (module docstring); with first_order='screened'
    the screened first order without the double counting. l1: 'L0' the
    paper's approximation (ii), L^(1) -> L_0^(2); 'L1' keeps the first cycle's
    response in the kernel (module docstring; all channels and rings only).

    Returns a dict: 'omega' (static roots, Ha), 'X', 'Y' (columns are roots),
    'dynamical' (per corrected root: 'omega' = Omega_dyn, 'delta' = dOmega,
    'slope', 'zeta', 'y_norm2' = |Y|^2), the inputs 'eps', 'W_aux', 'qp',
    the sequence's record (`qp_sequence`) when eps names one, else None, 'l1',
    and 'numerical_flags', the named flags raised on the way.
    """
    flags = []
    with collecting(flags):
        out = _second_order_bse(mf, eps, kernel, spin, tda, channels, first_order,
                                W_aux, dynamical_roots, qp_tda, rings, l1)
    out['numerical_flags'] = gathered(flags)
    return out


def _second_order_bse(mf, eps, kernel, spin, tda, channels, first_order, W_aux,
                      dynamical_roots, qp_tda, rings, l1='L0'):
    if isinstance(mf, scf.uhf.UHF):
        raise NotImplementedError('BSE(2) is implemented for closed-shell RHF references only')
    if first_order not in FIRST_ORDER:
        raise ValueError(f'first_order {first_order!r} is not one of {FIRST_ORDER}')
    if qp_tda is not None and not isinstance(eps, str):
        raise ValueError('qp_tda applies only when eps names a quasiparticle sequence')
    if l1 not in RESPONSES:
        raise ValueError(f'l1 {l1!r} is not one of {RESPONSES}')
    if l1 == 'L1' and (set(channels) != set(CHANNELS) or not rings):
        raise ValueError("l1='L1' keeps every channel and the ring terms")
    nocc = int(np.count_nonzero(mf.mo_occ > 0))
    coeff_df = np.asarray(get_density_fitting_coefficients(mf.mol, mf))
    qp = None
    if isinstance(eps, str):
        qp = qp_sequence(mf, eps, tda=tda if qp_tda is None else qp_tda, coeff_df=coeff_df)
        eps = qp['eps']
    eps = np.asarray(mf.mo_energy if eps is None else eps, dtype=float)
    if W_aux is None and (kernel != 'v' or first_order == 'screened'):
        W_aux = static_screening_aux(eps, coeff_df, nocc, tda=tda)

    A1, B1 = LinearResponseSolver(eps, coeff_df=coeff_df).build_casida_matrices(
        nocc, lBSE=True, W_aux=W_aux if first_order == 'screened' else None,
        triplet=spin == 'triplet')
    if l1 == 'L1':
        l1_tda = tda if qp_tda is None else qp_tda
        W_L = None
        if kernel != 'v' and l1_tda != tda:                 # L^(1)'s own W0, screened as the sequence's cycles
            W_L = static_screening_aux(eps, coeff_df, nocc, tda=l1_tda)
        second = FirstCycleKernel(eps, coeff_df, nocc, spin=spin, rule=kernel,
                                  W_aux=None if kernel == 'v' else W_aux, tda=l1_tda, W_L_aux=W_L)
        A2, B2 = (np.real(M) for M in second.blocks(0.0))
    else:
        second = SecondOrderKernel(eps, coeff_df, nocc, spin=spin, rule=kernel,
                                   W_aux=None if kernel == 'v' else W_aux, channels=channels,
                                   rings=rings)
        A2 = second.A()
        B2 = None if tda else second.B()
    A = A1 + _sym(A2)
    if tda:
        omega, X, Y = CasidaSolver(A, np.zeros_like(A)).solve(tda=True)
    else:
        omega, X, Y = CasidaSolver(A, B1 + _sym(B2)).solve()
    omega, X, Y = np.asarray(omega), np.asarray(X), np.asarray(Y)
    if l1 == 'L1':
        dynamical = dynamical_correction_l1(second, omega, X, Y, dynamical_roots, tda, (A2, B2))
    else:
        dynamical = dynamical_correction(second, omega, X, Y, dynamical_roots, tda)
    return {'omega': omega, 'X': X, 'Y': Y, 'eps': eps, 'W_aux': W_aux, 'qp': qp,
            'l1': l1, 'dynamical': dynamical}


def dynamical_correction(second, omega, X, Y, count, tda=False):
    """dBSE(2) for the lowest `count` roots (module docstring): a dict of
    per-root arrays 'omega', 'delta', 'slope', 'zeta', 'y_norm2'.

    second: the SecondOrderKernel the static problem was built from, so that
    A(2)(0) is the static reference. A root with zeta <= 0 (the Fortran's
    BREAKDOWN) raises the named flag 'second_order_bse_zeta_nonpositive',
    which numbers the roots by their place in omega, from 1 (a caller that
    passes a subset of the roots maps them back).
    """
    n = min(int(count), omega.size)
    out = {key: np.zeros(n) for key in ('omega', 'delta', 'slope', 'zeta', 'y_norm2')}
    for m in range(n):
        w, x = omega[m], X[:, m]
        delta = second.form(x, w) - second.form(x)
        slope = second.form(x, w, power=2)
        if not tda:
            y = Y[:, m]
            delta += second.form(y, -w) - second.form(y)
            slope -= second.form(y, -w, power=2)
            out['y_norm2'][m] = y @ y
        zeta = 1.0 / (1.0 - slope)
        out['delta'][m], out['slope'][m], out['zeta'][m] = delta, slope, zeta
        out['omega'][m] = w + zeta * delta
    bad = np.flatnonzero(out['zeta'] <= 0.0)
    if bad.size:
        flag('second_order_bse_zeta_nonpositive',
             f'the dBSE(2) renormalization zeta = 1/(1 - slope) is not positive for roots '
             f'{(bad + 1).tolist()}: the first-order step is meaningless there (a kernel pole '
             'lies close to the static root)', RuntimeWarning)
    return out


def dynamical_correction_l1(second, omega, X, Y, count, tda, static):
    """dBSE(2) with l1='L1' (module docstring): as dynamical_correction, with the
    omega-dependent B(2) of the first-cycle kernel. second: the FirstCycleKernel;
    static: its (A(0), B(0)), the static form's matrices. Each root takes the
    form z^T M(w) z from the kernel's general seed (FirstCycleKernel.form) at
    Omega and Omega +- DYN_STEP, with Y = 0 under the TDA. The flag numbers the
    roots as dynamical_correction's does, by their place in omega."""
    n = min(int(count), omega.size)
    out = {key: np.zeros(n) for key in ('omega', 'delta', 'slope', 'zeta', 'y_norm2')}
    A0, B0 = static
    for m in range(n):
        w, x = omega[m], X[:, m]
        y = np.zeros_like(x) if tda else Y[:, m]
        static_form = x @ A0 @ x
        if not tda:
            static_form += y @ A0 @ y + x @ B0 @ y + y @ B0 @ x
            out['y_norm2'][m] = y @ y
        delta = np.real(second.form(w, x, y)) - static_form
        slope = np.real(second.form(w + DYN_STEP, x, y) - second.form(w - DYN_STEP, x, y)) / (2 * DYN_STEP)
        zeta = 1.0 / (1.0 - slope)
        out['delta'][m], out['slope'][m], out['zeta'][m] = delta, slope, zeta
        out['omega'][m] = w + zeta * delta
    bad = np.flatnonzero(out['zeta'] <= 0.0)
    if bad.size:
        flag('second_order_bse_zeta_nonpositive',
             f'the dBSE(2) renormalization zeta = 1/(1 - slope) is not positive for roots '
             f'{(bad + 1).tolist()}: the first-order step is meaningless there (a kernel pole '
             'lies close to the static root)', RuntimeWarning)
    return out
