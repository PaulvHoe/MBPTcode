"""Closed forms of the Hedin cycles, milestone 3, step 7: the diagram sets of the schemes, evaluated order by order at
T = 0, against the exact self-energy and against the closed forms of milestones 1, 2 and 2b (TEST_PLAN sections 5.3
and 6, the step-6 note's section 1), through v^4, and the static diagrams of cycle 3 through v^5. The slow test
test_hedin_closed_forms_orders_v5.py runs checks 1 to 4 at v^5.

Symbols. lambda is the coupling of the Moller-Plesset partition H(lambda) = F + lambda (H - F), F the Fock operator, so
that the start line f stays the HF line at every lambda and the lambda^k coefficient of a self-energy is the sum of its
diagrams at v^k on f, v the interaction. Sigma^(n) is the self-energy of cycle n of a scheme and Sigma^(0) the start's.
E_k is the sum of a diagram set at v^k (the exact set of `closed_forms.diagrams.exact.sigma_diagrams`, a scheme's
Sigma^(n) - Sigma^(0) from `closed_forms.diagrams.symbolic.diagram_sets`), each diagram evaluated once by the time
orderings at T = 0 (`closed_forms.diagrams.orderings`). Sigma_pq(z) is a self-energy between the HF orbitals p and q
at the complex frequency z, an absolute energy, here z = mu + OFFSETS with mu the middle of the HF gap. A diagram is
static when both of its slots sit on one interaction line, and dynamic otherwise. The references' lambda^k
coefficients come from a circle of couplings lambda_j = r exp(2 pi i j / M), j = 0 .. M - 1, by the discrete Fourier
transform c_k = (1 / (M r^k)) sum_j Sigma(lambda_j) exp(-2 pi i j k / M): r = 0.3 and M = 32 for the exact oracle (as
milestone 2's check), r = 0.6 and M = 48 for the closed forms, whose rounding the factor r^-k amplifies.

The molecules: H2/STO-3G and linear H4/STO-3G, atoms 1.4 bohr apart, as in the other closed-forms tests, and H2/6-31G
at 1.4 bohr, whose static part at cycle 2 has off-diagonal elements, as H4's has. Each takes the factors B of its
exact integrals (every eigenvalue of the (pq|rs) matrix above EIG_FLOOR times the largest), so that the sets, the
oracle and the closed forms see the same Hamiltonian. Every check gives the largest difference over the orbitals, the
points and the molecules, relative to the largest |reference| at that order, or absolute where both vanish:

1. The exact set from (HF) at v^2 .. v^4 (2, 14 and 122 diagrams) against the exact self-energy of
   `CodeGeneration.diagrammatic.exact_oracle` (determinant space, in spin orbitals, whose alpha block is the spatial
   Sigma): its dynamic diagrams against the oracle's dynamic part by the contour of couplings, its static diagrams
   against the coefficients of Sigma_inf(lambda) = lambda sum_rs <pr||qs> (gamma(lambda) - gamma_HF)_rs, with gamma
   the exact one-particle density matrix and gamma_HF the HF one (TEST_PLAN section 6).
2. Cycle 1 at v^2 .. v^4 (2, 4 and 8 diagrams, none static) against milestone 1's Sigma^(1) - Sigma^(0) in its
   upfolded form (`SGILCycle2.sigma1`).
3. SG-I/L's cycle 2 at v^2 .. v^4 (2, 14 and 52 diagrams) against milestone 2 (`SGILCycle2`): the dynamic diagrams
   against its Sigma^(2)_c, the static ones against Sigma_HF[G^(1)] - Sigma_HF[G^(0)] with G^(1)'s density as it
   stands. The backend's Sigma_H and Sigma_x take the Hermitian part of a line's density (`Line.density`). With that
   part the static part equals the symmetrized static diagrams (S + S^T) / 2, while the static diagrams as they stand
   miss it from v^4 on by more than HERMITIAN_SPLIT on H4 and H2/6-31G (the step-6 note's finding 1, on which the
   order checks against the backend rest).
4. SG-Gamma/W's cycle 2 at v^2 .. v^4 (2, 14 and 62 diagrams) against milestone 2b's route A (`SGGWCycle2`): the
   dynamic diagrams against its Sigma^(2)_c, and its static diagrams the same as SG-I/L's.
5. The static diagrams of cycle 3 at v^3 .. v^5 (4, 28 and 112 diagrams for SG-I/L, 4, 28 and 132 for SG-Gamma/W)
   against Sigma_HF[G^(2)] - Sigma_HF[G^(0)] = lambda sum_rs [s (pq|rs) - (pr|sq)] D_rs, with D the change of the
   density from G^(0) to G^(2) as it stands, s the spin factor and (pq|rs) the integrals. G^(2) = [z - eps - S(z)]^-1
   is the line of cycle 2, with eps the HF levels and S = Sigma^(2) - Sigma^(0) of milestones 2 and 2b, whose static
   part takes G^(1)'s density as it stands. The factor lambda makes v^5 need S through v^4 only, so v^5 is checked
   here. With S_k the lambda^k coefficient of S from the closed forms' circle and g = 1 / (z - eps), those of G^(2)
   are G_2 = g S_2 g, G_3 = g S_3 g and G_4 = g S_4 g + g S_2 g S_2 g, and those of D at T = 0 are
   D_k = (1 / pi) Re int_0^inf G_k(mu + i w) dw. From v^5 on the sets of cycle 3 hold static diagrams without their
   reversal (every line turned round, which transposes Sigma_pq), 38 in each scheme, and the static diagrams as they
   stand miss the Hermitian density by more than HERMITIAN_SPLIT on H4 and H2/6-31G. The backend takes the Hermitian
   density, so only this check sees the orientation of cycle 3's static diagrams.

The sets' sizes are checked by test_hedin_closed_forms_diagrams.py and test_hedin_closed_forms_catalogue.py and only
printed here. The backend against the sets is test_hedin_closed_forms_backend_orders.py.

Measured on one thread, the largest over the three molecules, at v^2 .. v^4 here (19 s with the imports, 0.15 GB)
and at v^5 in the slow file (62 s, 0.13 GB, most of it the 1334 diagrams' time orderings), check 5 at v^5 here too,
with the bars:

| check | v^2 | v^3 | v^4 | v^5 | bars at v^2 .. v^4, v^5 |
|---|---|---|---|---|---|
| 1. exact set, static part, against Sigma_inf | 1.4e-13 abs | 9.8e-12 | 5.6e-12 | 1.7e-11 | EXACT_TOL 2e-10, 1e-9 |
| 1. exact set, dynamic part, against the oracle | 2.6e-13 | 3.0e-12 | 6.1e-12 | 7.1e-11 | EXACT_TOL 2e-10, 1e-9 |
| 2. cycle 1 against Sigma^(1) - Sigma^(0) | 5.1e-15 | 5.5e-15 | 1.1e-14 | 4.1e-14 | CYCLE1_TOL 1e-12 |
| 3. SG-I/L, static, density as it stands | 3.9e-17 abs | 1.6e-14 | 2.9e-13 | 2.4e-12 | STATIC_TOL 1e-11, 5e-11 |
| 3. SG-I/L, symmetrized static, Hermitian | 3.9e-17 abs | 1.5e-14 | 2.9e-13 | 2.4e-12 | STATIC_TOL 1e-11, 5e-11 |
| 3. SG-I/L, dynamic part, against Sigma^(2)_c | 2.8e-14 | 5.6e-14 | 2.7e-13 | 1.5e-12 | IL_TOL 1e-11, 5e-11 |
| 4. SG-Gamma/W, dynamic part, against Sigma^(2)_c | 1.5e-12 | 3.9e-12 | 1.5e-11 | 9.8e-11 | GW_TOL 1e-9 |
| 5. SG-I/L cycle 3, static, density as it stands | | 5.1e-14 | 1.3e-13 | 9.5e-13 | IL_TOL 1e-11, 5e-11 |
| 5. SG-Gamma/W cycle 3, static, density as it stands | | 2.1e-12 | 6.1e-12 | 1.9e-11 | GW_TOL 1e-9 |

The dynamic parts' rows are rounding, which moved with the changes of SG-I/L's and SG-Gamma/W's modules after step 7
(SG-Gamma/W's row was 7.2e-13, 2.7e-12, 1.7e-11 and 4.2e-11 at 8f9f33a, and 1.3e-10 at v^5 on ADA at two threads in job
1004873). SG-Gamma/W's static diagrams at cycle 2 are SG-I/L's (4, 8 and 24 at v^3, v^4 and v^5). The static diagrams as
they stand miss the Hermitian density by 0.07 on H4 and 0.44 on H2/6-31G at v^4, and by 0.34 and 0.49 at v^5 (above
HERMITIAN_SPLIT), and by 0 on H2/STO-3G, whose static part is diagonal by symmetry. H4 here has its atoms 1.4 bohr
apart, where the step-6 note's section 1 took them 1 Angstrom apart (0.12 at v^4 there). Cycle 3's static diagrams miss
it at v^5 by 0.08 (SG-I/L) and 0.13 (SG-Gamma/W) on H4 and by 0.34 and 0.53 on H2/6-31G. Check 5 fails on any one of
them dropped, on any one other static diagram of the exact set added, and on the reversal of any one of the 38 in its
place, but for the 21 that have their reversal's value on every system with real orbitals, since a Hartree potential is
symmetric (19 are one, and 2 are the exchange potential of a line with one inserted).
"""
import sys
import time

import numpy as np
from pyscf import ao2mo, gto, scf

from test_hedin_cycles_matsubara import check
from src.CodeGeneration.diagrammatic import exact_oracle
from src.SingleReference.HedinCycles.closed_forms.diagrams import orderings
from src.SingleReference.HedinCycles.closed_forms.diagrams.evaluator import Structure
from src.SingleReference.HedinCycles.closed_forms.diagrams.exact import sigma_diagrams
from src.SingleReference.HedinCycles.closed_forms.diagrams.graph import order
from src.SingleReference.HedinCycles.closed_forms.diagrams.symbolic import diagram_sets
from src.SingleReference.HedinCycles.closed_forms.sg_gw_cycle2 import SGGWCycle2
from src.SingleReference.HedinCycles.closed_forms.sg_il_cycle2 import SGILCycle2
from src.SingleReference.HedinCycles.closed_forms.start import Start

#: the orders of checks 1 to 4 here (test_hedin_closed_forms_orders_v5.py runs them at v^5)
ORDERS = (2, 3, 4)
#: the orders of check 5, cycle 3's static diagrams, whose reference at v^k needs Sigma^(2) through v^(k-1)
CYCLE3_ORDERS = (3, 4, 5)
#: the oracle's circle of couplings, radius and points (as milestone 2's check)
RADIUS, CIRCLE = 0.3, 32
#: the closed forms' circle: a larger radius, since their rounding is amplified by radius^-k
RADIUS_CF, CIRCLE_CF = 0.6, 48
#: the Gauss-Legendre nodes x of G^(2)'s density in check 5, on w = gap (1 + x) / (1 - x) (at rounding from 32 on)
DENSITY_NODES = 40
#: the eigenvalues of the (pq|rs) matrix kept as factors, relative to the largest
EIG_FLOOR = 1e-14
#: the points z - mu
OFFSETS = np.array([0.4j, -0.5 + 0.3j, 0.6 + 0.2j])
#: the bars of the checks per order, relative to the largest reference at the order (module docstring's table). The
#: circles amplify rounding by radius^-k (the oracle's by 412 at v^5), which sets the larger bars at v^5. Milestone 2's
#: Sigma^(2)_c shares one denominator per partial fraction (since a597c20) and stays near rounding, route A of
#: milestone 2b carries the rounding of its pole list.
EXACT_TOL = {2: 2e-10, 3: 2e-10, 4: 2e-10, 5: 1e-9}
CYCLE1_TOL = {2: 1e-12, 3: 1e-12, 4: 1e-12, 5: 1e-12}
STATIC_TOL = {2: 1e-11, 3: 1e-11, 4: 1e-11, 5: 5e-11}
IL_TOL = {2: 1e-11, 3: 1e-11, 4: 1e-11, 5: 5e-11}
GW_TOL = {2: 1e-9, 3: 1e-9, 4: 1e-9, 5: 1e-9}
#: the static diagrams as they stand miss the Hermitian density by more than this on H4 and H2/6-31G (cycle 2 from v^4
#: on, cycle 3 from v^5 on), eight orders above STATIC_TOL
HERMITIAN_SPLIT = 1e-2
SPLIT_MOLECULES = ('H4/STO-3G', 'H2/6-31G')
#: where both sides of a comparison stay below this, the difference is absolute
VANISHING = 1e-12
#: the molecules, in bohr
MOLECULES = {'H2/STO-3G': ('H 0 0 0; H 0 0 1.4', 'sto-3g'),
             'H4/STO-3G': ('H 0 0 0; H 0 0 1.4; H 0 0 2.8; H 0 0 4.2', 'sto-3g'),
             'H2/6-31G': ('H 0 0 0; H 0 0 1.4', '6-31g')}


def rhf(atom, basis):
    """pyscf's RHF of a geometry in bohr, converged tightly (f_ov at rounding, as the oracle needs it)."""
    mf = scf.RHF(gto.M(atom=atom, basis=basis, unit='Bohr', verbose=0))
    mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-10
    return mf.run()


def start_of(mf, name):
    """The (HF) Start of an RHF run, with the factors of its exact integrals."""
    C, e = mf.mo_coeff, mf.mo_energy
    n = C.shape[1]
    eri = ao2mo.restore(1, ao2mo.full(mf.mol, C), n)
    w, V = np.linalg.eigh(eri.reshape(n * n, n * n))
    keep = w > EIG_FLOOR * w.max()
    B = (V[:, keep] * np.sqrt(w[keep])).T.reshape(-1, n, n)
    nocc = mf.mol.nelectron // 2
    return Start('HF', e, (e[nocc - 1] + e[nocc]) / 2, nocc, B, B, 2, name)


def is_static(d):
    """Whether both slots of a diagram sit on one interaction line."""
    S = Structure(d)
    return S.v1 == S.v2


def diagram_lists(orders, cycle3=()):
    """{(set, cycle, k): [(diagram, coefficient)]}: the exact set from (HF) (cycle 0) and SG-I/L's and SG-Gamma/W's
    Sigma^(n) - Sigma^(0) for n = 1, 2, at the orders, and the static diagrams of n = 3 at the orders cycle3."""
    out = {('exact', 0, k): list(sigma_diagrams(k, 'HF').terms.items()) for k in orders}
    for scheme in ('sg_il', 'sg_gw'):
        for n, S in enumerate(diagram_sets(scheme, 'HF', 2, max(orders)), 1):
            for d, c in S.terms.items():
                if order(d) in orders:
                    out.setdefault((scheme, n, order(d)), []).append((d, c))
        if cycle3:
            for d, c in diagram_sets(scheme, 'HF', 3, max(cycle3))[2].terms.items():
                if order(d) in cycle3 and is_static(d):
                    out.setdefault((scheme, 3, order(d)), []).append((d, c))
    return out


def coefficient(values, k, radius):
    """c_k from the values on a circle of couplings (module docstring)."""
    return (np.fft.fft(np.array(values), axis=0) / len(values))[k] / radius ** k


def relative(a, b):
    """max |a - b| relative to max |b|, or absolute (a string with abs) where both vanish."""
    scale = np.abs(b).max()
    if scale < VANISHING and np.abs(a).max() < VANISHING:
        return np.abs(a - b).max(), True
    return np.abs(a - b).max() / scale, False


def sym(a):
    """The symmetric part (a + a^T) / 2."""
    return 0.5 * (a + np.swapaxes(a, -1, -2))


def cycle3_static(start, static, sigma_c, orders):
    """{k: the lambda^k coefficient of Sigma_HF[G^(2)] - Sigma_HF[G^(0)]} for k in the orders, from 3 to 5, by check 5
    of the module docstring. static and sigma_c are the static part and the PoleSum Sigma^(2)_c of Sigma^(2) - Sigma^(0)
    at each coupling of the closed forms' circle."""
    x, weights = np.polynomial.legendre.leggauss(DENSITY_NODES)
    z = start.mu + 1j * start.gap * (1 + x) / (1 - x)
    weights = weights * 2 * start.gap / (1 - x) ** 2
    on_circle = [s_inf + s(z) for s_inf, s in zip(static, sigma_c)]
    S = {k: coefficient(on_circle, k, RADIUS_CF) for k in (2, 3, 4)}
    left = (1 / (z[:, None] - start.e))[:, :, None]                 # g S is left * S and S g is S * right
    right = np.swapaxes(left, 1, 2)
    G = {k: left * S[k] * right for k in S}
    G[4] = G[4] + left * (S[2] @ (left * S[2])) * right
    eri, out = start.eri(hf=True), {}
    for k in orders:
        D = np.tensordot(weights, G[k - 1], axes=1).real / np.pi
        out[k] = start.spin * np.einsum('pqrs,rs->pq', eri, D) - np.einsum('prsq,rs->pq', eri, D)
    return out


class Molecule:
    """One molecule: its Start, points, every diagram's value, and the references' coefficients at the orders (cycle 3's
    static part at the orders cycle3)."""

    def __init__(self, name, lists, orders, cycle3=()):
        t0 = time.time()
        atom, basis = MOLECULES[name]
        mf = rhf(atom, basis)
        self.name, self.start = name, start_of(mf, name)
        st, self.orders = self.start, orders
        self.z = st.mu + OFFSETS
        self.values = {}
        for members in lists.values():
            for d, _ in members:
                if d not in self.values:
                    self.values[d] = (is_static(d), orderings.sigma(d, st, self.z))
        t1 = time.time()
        # the oracle, in spin orbitals: occupied alpha, occupied beta, virtual alpha, virtual beta
        eps, h1, g, nocc_so = exact_oracle.spinorb_system(mf.mol, mf)
        ex = exact_oracle.ExactSelfEnergy(eps, h1, g, nocc_so)
        no, n = st.nocc, st.N
        alpha = np.concatenate([np.arange(no), 2 * no + np.arange(n - no)])
        lams = RADIUS * np.exp(2j * np.pi * np.arange(CIRCLE) / CIRCLE)
        gamma_hf = np.diag((np.arange(len(eps)) < nocc_so).astype(float))
        s_inf = [lam * np.einsum('prqs,rs->pq', g, ex.gamma(lam) - gamma_hf) for lam in lams]
        self.oracle_static = {k: coefficient(s_inf, k, RADIUS)[np.ix_(alpha, alpha)] for k in orders}
        self.oracle_dynamic = {k: np.zeros((len(self.z), n, n), dtype=complex) for k in orders}
        for w, om in enumerate(self.z):
            ref = ex.m_coefficients_contour(om, list(orders), radius=RADIUS, n_points=CIRCLE)
            for k in orders:
                self.oracle_dynamic[k][w] = ref[k][np.ix_(alpha, alpha)]
        t2 = time.time()
        # the closed forms on their circle
        lams = RADIUS_CF * np.exp(2j * np.pi * np.arange(CIRCLE_CF) / CIRCLE_CF)
        il = [SGILCycle2(st, coupling=lam) for lam in lams]
        sigma_c = {'sg_il': [c.sigma_c() for c in il], 'sg_gw': [SGGWCycle2.from_cycle(c).sigma_c() for c in il]}
        on_circle = {'sigma1': [np.array([c.sigma1()(om) for om in self.z]) for c in il],
                     'il': [np.array([s(om) for om in self.z]) for s in sigma_c['sg_il']],
                     'gw': [np.array([s(om) for om in self.z]) for s in sigma_c['sg_gw']],
                     'as_it_stands': [c.sigma_hf_change(False) for c in il],
                     'hermitian': [c.sigma_hf_change(True) for c in il]}
        self.closed = {(key, k): coefficient(vals, k, RADIUS_CF) for key, vals in on_circle.items() for k in orders}
        self.cycle3 = {scheme: cycle3_static(st, on_circle['as_it_stands'], sums, cycle3)
                       for scheme, sums in sigma_c.items()}
        print(f'   {name}: N = {n}, {len(self.values)} diagrams in {t1 - t0:.1f} s, oracle {t2 - t1:.1f} s, '
              f'closed forms {time.time() - t2:.1f} s')

    def part(self, members, which):
        """The sum of a list's static or dynamic diagrams at the points (len(z), N, N)."""
        out = np.zeros((len(self.z), self.start.N, self.start.N), dtype=complex)
        for d, c in members:
            static, val = self.values[d]
            if static == (which == 'static'):
                out += c * val
        return out

    def broadcast(self, a):
        return np.broadcast_to(a, (len(self.z),) + a.shape)


def sizes(lists, orders):
    return {key: [len(lists.get((key[0], key[1], k), [])) for k in orders]
            for key in (('exact', 0), ('sg_il', 1), ('sg_il', 2), ('sg_gw', 2))}


def worst_over(mols, orders, measure):
    """{k: (largest value, absolute)} of measure(mol, k) over the molecules."""
    out = {}
    for k in orders:
        values = [measure(m, k) for m in mols]
        out[k] = max(values, key=lambda v: (not v[1], v[0]))
    return out


def report(label, worst, bars):
    """One check over the orders: worst {k: (value, absolute)} against bars {k: bar}."""
    ok = all(v < bars[k] for k, (v, _) in worst.items())
    text = ', '.join(f'v^{k} {v:.1e}' + (' abs' if a else '') + f' (bar {bars[k]:.0e})' for k, (v, a) in worst.items())
    return check(ok, label, text)


def check_exact(mols, lists, orders):
    """1.: the exact set against the oracle."""
    ok = report('1. the exact set from (HF), static part, against Sigma_inf of the oracle',
                worst_over(mols, orders, lambda m, k: relative(m.part(lists[('exact', 0, k)], 'static'),
                                                               m.broadcast(m.oracle_static[k]))), EXACT_TOL)
    ok &= report('1. the exact set from (HF), dynamic part, against the oracle',
                 worst_over(mols, orders, lambda m, k: relative(m.part(lists[('exact', 0, k)], 'dynamic'),
                                                                m.oracle_dynamic[k])), EXACT_TOL)
    return ok


def check_cycle1(mols, lists, orders):
    """2.: cycle 1 against milestone 1's Sigma^(1) - Sigma^(0)."""
    ok = report('2. cycle 1 against milestone 1\'s Sigma^(1) - Sigma^(0)',
                worst_over(mols, orders, lambda m, k: relative(m.part(lists[('sg_il', 1, k)], 'dynamic'),
                                                               m.closed[('sigma1', k)])), CYCLE1_TOL)
    static = max(np.abs(m.part(lists[('sg_il', 1, k)], 'static')).max() for m in mols for k in orders)
    ok &= check(static == 0, '2. cycle 1 holds no static diagram', f'largest static value {static:.1e}')
    return ok


def check_sg_il(mols, lists, orders):
    """3.: SG-I/L's cycle 2 against milestone 2, and the Hermitian density."""
    ok = report('3. SG-I/L cycle 2, static part, against Sigma_HF[G^(1)] - Sigma_HF[G^(0)] (density as it stands)',
                worst_over(mols, orders, lambda m, k: relative(m.part(lists[('sg_il', 2, k)], 'static'),
                                                               m.broadcast(m.closed[('as_it_stands', k)]))),
                STATIC_TOL)
    ok &= report('3. SG-I/L cycle 2, symmetrized static part, against the Hermitian density',
                 worst_over(mols, orders, lambda m, k: relative(sym(m.part(lists[('sg_il', 2, k)], 'static')),
                                                                m.broadcast(m.closed[('hermitian', k)]))),
                 STATIC_TOL)
    ok &= report('3. SG-I/L cycle 2, dynamic part, against milestone 2\'s Sigma^(2)_c',
                 worst_over(mols, orders, lambda m, k: relative(m.part(lists[('sg_il', 2, k)], 'dynamic'),
                                                                m.closed[('il', k)])), IL_TOL)
    for k in (k for k in orders if k >= 4):
        split = {m.name: relative(m.part(lists[('sg_il', 2, k)], 'static'),
                                  m.broadcast(m.closed[('hermitian', k)]))[0] for m in mols}
        ok &= check(all(split[name] > HERMITIAN_SPLIT for name in SPLIT_MOLECULES if name in split),
                    f'3. at v^{k} the static diagrams as they stand miss the Hermitian density on H4 and H2/6-31G',
                    ', '.join(f'{name} {v:.2f}' for name, v in split.items()) + f', above {HERMITIAN_SPLIT}')
    return ok


def check_sg_gw(mols, lists, orders):
    """4.: SG-Gamma/W's cycle 2 against milestone 2b's route A."""
    ok = report('4. SG-Gamma/W cycle 2, dynamic part, against milestone 2b\'s Sigma^(2)_c (route A)',
                worst_over(mols, orders, lambda m, k: relative(m.part(lists[('sg_gw', 2, k)], 'dynamic'),
                                                               m.closed[('gw', k)])), GW_TOL)

    def static(members):
        return {(d, c) for d, c in members if is_static(d)}
    gw = {k: static(lists[('sg_gw', 2, k)]) for k in orders}
    il = {k: static(lists[('sg_il', 2, k)]) for k in orders}
    ok &= check(gw == il, '4. SG-Gamma/W\'s static diagrams at cycle 2 are SG-I/L\'s, with the same coefficients',
                ', '.join(f'v^{k} {len(gw[k])} and {len(il[k])}' for k in orders))
    return ok


def check_cycle3(mols, lists, orders):
    """5.: the static diagrams of the SG schemes' cycle 3 against G^(2)'s density, and the Hermitian density."""
    def deviation(m, scheme, k, part=lambda a: a):
        return relative(m.part(lists[(scheme, 3, k)], 'static'), m.broadcast(part(m.cycle3[scheme][k])))
    ok = True
    for scheme, label, bars in (('sg_il', 'SG-I/L', IL_TOL), ('sg_gw', 'SG-Gamma/W', GW_TOL)):
        members = ', '.join(str(len(lists[(scheme, 3, k)])) for k in orders)
        ok &= report(f'5. {label} cycle 3, static part ({members} diagrams), against Sigma_HF[G^(2)] - Sigma_HF[G^(0)] '
                     '(density as it stands)', worst_over(mols, orders, lambda m, k: deviation(m, scheme, k)), bars)
        for k in (k for k in orders if k >= 5):
            split = {m.name: deviation(m, scheme, k, sym)[0] for m in mols}
            ok &= check(all(split[name] > HERMITIAN_SPLIT for name in SPLIT_MOLECULES),
                        f'5. {label} cycle 3, at v^{k} the static diagrams as they stand miss the Hermitian density '
                        'on H4 and H2/6-31G',
                        ', '.join(f'{name} {v:.2f}' for name, v in split.items()) + f', above {HERMITIAN_SPLIT}')
    return ok


def run(orders=ORDERS, cycle3=CYCLE3_ORDERS):
    t0 = time.time()
    lists = diagram_lists(orders, cycle3)
    print(f'   the sets at v^{min(orders)} .. v^{max(orders)} in {time.time() - t0:.1f} s, '
          f'sizes {sizes(lists, orders)}')
    mols = [Molecule(name, lists, orders, cycle3) for name in MOLECULES]
    ok = True
    for f in (check_exact, check_cycle1, check_sg_il, check_sg_gw):
        ok &= f(mols, lists, orders)
    if cycle3:
        ok &= check_cycle3(mols, lists, cycle3)
    print(f'{time.time() - t0:.1f} s')
    print('ALL PASSED' if ok else 'FAILURES DETECTED')
    return ok


def test_hedin_closed_forms_orders():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
