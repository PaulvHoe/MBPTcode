"""Closed forms of the Hedin cycles, milestone 3, step 7: the diagram sets of the schemes, evaluated order by order at
T = 0, against the exact self-energy and against the closed forms of milestones 1, 2 and 2b (TEST_PLAN sections 5.3
and 6, the step-6 note's section 1), through v^4. v^5 is the slow test test_hedin_closed_forms_orders_v5.py, which
runs these checks at that order.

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

The sets' sizes are checked by test_hedin_closed_forms_diagrams.py and test_hedin_closed_forms_catalogue.py and only
printed here. The backend against the sets is test_hedin_closed_forms_backend_orders.py.

Measured on one thread, the largest over the three molecules, at v^2 .. v^4 here (14 s with the imports, 0.14 GB)
and at v^5 in the slow file (62 s, 0.13 GB, most of it the 1334 diagrams' time orderings), with the bars:

| check | v^2 | v^3 | v^4 | v^5 | bars at v^2 .. v^4, v^5 |
|---|---|---|---|---|---|
| 1. exact set, static part, against Sigma_inf | 1.4e-13 abs | 9.8e-12 | 5.6e-12 | 1.7e-11 | EXACT_TOL 2e-10, 1e-9 |
| 1. exact set, dynamic part, against the oracle | 2.6e-13 | 3.0e-12 | 6.1e-12 | 7.1e-11 | EXACT_TOL 2e-10, 1e-9 |
| 2. cycle 1 against Sigma^(1) - Sigma^(0) | 5.1e-15 | 5.5e-15 | 1.1e-14 | 4.1e-14 | CYCLE1_TOL 1e-12 |
| 3. SG-I/L, static, density as it stands | 3.9e-17 abs | 1.6e-14 | 2.9e-13 | 2.4e-12 | STATIC_TOL 1e-11, 5e-11 |
| 3. SG-I/L, symmetrized static, Hermitian | 3.9e-17 abs | 1.5e-14 | 2.9e-13 | 2.4e-12 | STATIC_TOL 1e-11, 5e-11 |
| 3. SG-I/L, dynamic part, against Sigma^(2)_c | 2.8e-14 | 5.6e-14 | 2.7e-13 | 1.5e-12 | IL_TOL 1e-11, 5e-11 |
| 4. SG-Gamma/W, dynamic part, against Sigma^(2)_c | 1.5e-12 | 3.9e-12 | 1.5e-11 | 9.8e-11 | GW_TOL 1e-9 |

The dynamic parts' rows are rounding, which moved with the changes of SG-I/L's and SG-Gamma/W's modules after step 7
(SG-Gamma/W's row was 7.2e-13, 2.7e-12, 1.7e-11 and 4.2e-11 at 8f9f33a, and 1.3e-10 at v^5 on ADA at two threads in job
1004873). SG-Gamma/W's static diagrams at cycle 2 are SG-I/L's (4, 8 and 24 at v^3, v^4 and v^5). The static diagrams as
they stand miss the Hermitian density by 0.07 on H4 and 0.44 on H2/6-31G at v^4, and by 0.34 and 0.49 at v^5 (above
HERMITIAN_SPLIT), and by 0 on H2/STO-3G, whose static part is diagonal by symmetry. H4 here has its atoms 1.4 bohr
apart, where the step-6 note's section 1 took them 1 Angstrom apart (0.12 at v^4 there).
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

#: the orders checked here (test_hedin_closed_forms_orders_v5.py runs the checks at v^5)
ORDERS = (2, 3, 4)
#: the oracle's circle of couplings, radius and points (as milestone 2's check)
RADIUS, CIRCLE = 0.3, 32
#: the closed forms' circle: a larger radius, since their rounding is amplified by radius^-k
RADIUS_CF, CIRCLE_CF = 0.6, 48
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
#: the static diagrams as they stand miss the Hermitian density from v^4 on by more than this on H4 and H2/6-31G,
#: eight orders above STATIC_TOL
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


def diagram_lists(orders):
    """{(set, cycle, k): [(diagram, coefficient)]}: the exact set from (HF) (cycle 0) and SG-I/L's and SG-Gamma/W's
    Sigma^(n) - Sigma^(0) for n = 1, 2."""
    out = {('exact', 0, k): list(sigma_diagrams(k, 'HF').terms.items()) for k in orders}
    for scheme in ('sg_il', 'sg_gw'):
        for n, S in enumerate(diagram_sets(scheme, 'HF', 2, max(orders)), 1):
            for d, c in S.terms.items():
                if order(d) in orders:
                    out.setdefault((scheme, n, order(d)), []).append((d, c))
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


class Molecule:
    """One molecule: its Start, points, every diagram's value, and the references' coefficients at the orders."""

    def __init__(self, name, lists, orders):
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
                    S = Structure(d)
                    self.values[d] = (S.v1 == S.v2, orderings.sigma(d, st, self.z))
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
        gw = [SGGWCycle2.from_cycle(c) for c in il]
        on_circle = {'sigma1': [np.array([c.sigma1()(om) for om in self.z]) for c in il],
                     'il': [np.array([s(om) for om in self.z]) for s in (c.sigma_c() for c in il)],
                     'gw': [np.array([s(om) for om in self.z]) for s in (c.sigma_c() for c in gw)],
                     'as_it_stands': [c.sigma_hf_change(False) for c in il],
                     'hermitian': [c.sigma_hf_change(True) for c in il]}
        self.closed = {(key, k): coefficient(vals, k, RADIUS_CF) for key, vals in on_circle.items() for k in orders}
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
    def sym(a):
        return 0.5 * (a + np.swapaxes(a, -1, -2))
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
        return {(d, c) for d, c in members if Structure(d).v1 == Structure(d).v2}
    gw = {k: static(lists[('sg_gw', 2, k)]) for k in orders}
    il = {k: static(lists[('sg_il', 2, k)]) for k in orders}
    ok &= check(gw == il, '4. SG-Gamma/W\'s static diagrams at cycle 2 are SG-I/L\'s, with the same coefficients',
                ', '.join(f'v^{k} {len(gw[k])} and {len(il[k])}' for k in orders))
    return ok


def run(orders=ORDERS):
    t0 = time.time()
    lists = diagram_lists(orders)
    print(f'   the sets at v^{min(orders)} .. v^{max(orders)} in {time.time() - t0:.1f} s, '
          f'sizes {sizes(lists, orders)}')
    mols = [Molecule(name, lists, orders) for name in MOLECULES]
    ok = True
    for f in (check_exact, check_cycle1, check_sg_il, check_sg_gw):
        ok &= f(mols, lists, orders)
    print(f'{time.time() - t0:.1f} s')
    print('ALL PASSED' if ok else 'FAILURES DETECTED')
    return ok


def test_hedin_closed_forms_orders():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
