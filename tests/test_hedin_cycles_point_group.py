"""The point group's blocks in the Hedin cycles' Matsubara backend (cost lever 4, 2026-12-18, fast): systems with irreps
(systems.from_pyscf on a molecule that pyscf ran with symmetry), their factors one pair irrep at a time
(pure_coulomb_factors), the start line by irrep (starts.eigh_by_irrep), the factor cut by irrep (backend.leading_factors),
the static kernel's exact blocks over the start orbitals' pair irreps (backend.Context.pair_blocks) and the vertex
solve block by block (tangents.PAIR_BLOCKS). Ne/6-31G runs in pyscf's SO3 (its ids modulo 10 give D2h), H2O at an
exactly symmetric geometry in C2v and N2 in Dooh (D2h), at beta = 30 / gap and the counts 100,6,24,6 unless a check
says otherwise.

1. Systems: pure_coulomb_factors against coulomb_factors on the same integrals (Ne/6-31G, H2O/6-31G and N2/6-31G from
   pyscf): as many factors, their squared norms (the eigenvalues) to FACTOR_TOL, each factor on one pair irrep, the
   part between pair irreps that they leave out below FACTOR_TOL, and from_pyscf's factors those, bitwise. Ne's (SO3)
   and N2's (Dooh) irreps are pyscf's D2h labels (symmetry_subgroup='D2h') level by level, as equal sets within each
   degenerate level of the two runs' orbitals in the order of their levels. irreps=False, and a molecule run without
   symmetry, give a system without irreps on coulomb_factors' factors. Integrals that couple two pair irreps by
   rounding, at SIH4_COUPLING of the largest, give the irreps and the factors of integrals without the coupling, and
   ten times HEDIN_IRREP_TOL raises 'hedin_irreps_broken'. The refusals: a System whose h couples two
   irreps, or one of whose factors spans two pair irreps, spin_orbital's irreps at SPIN_IRREP_BIT, and from_pyscf on
   orbitals that are not orthonormal where pyscf ran with symmetry (a mean field's orbitals times 1 + 1e-4). Orbitals
   labelled wrongly (two of Ne's p orbitals' ids swapped in pyscf's tag) raise 'hedin_irreps_broken' and give a system
   without irreps.
2. The start line by irrep: on Ne and H2O its levels match one eigh of the same Fock matrix to LEVEL_TOL, its orbitals
   are exact zeros outside their irrep, the projector on each degenerate set (levels within 1e-8 Ha) matches one
   eigh's to PROJECTOR_TOL, and its Fock matrix's part between irreps is rounding. Above HEDIN_IRREP_TOL (eigh_by_irrep
   made to report a larger part) the start takes one eigh with 'hedin_irreps_broken' and runs without irreps. On
   CH4/6-31G at the IP panel's 4-decimal geometry, which pyscf labels in Cs only, levels of the two irreps lie within
   1e-5 Ha (5e-6 Ha, lever 4's review, B.2), and the start's K stays exactly block diagonal. The largest amplitude of one
   eigh's orbitals outside their main irrep is printed: K would carry elements of about that size between the blocks.
3. The kernel's blocks: Ne's pair blocks hold the pairs of each pair irrep, K (singlet and triplet) is exactly zero
   between them, also with factor_cut 1e-2 (which keeps as many factors as the cut without irreps), and a system
   without irreps has none.
4. The blocked solve: cycles 1 and 2 of SG-I/L and SG-Gamma/W on Ne, SG-I/L on H2O/STO-3G and on N2/STO-3G with
   ncore = 2 (an active space in Dooh's ids) with PAIR_BLOCKS on against off (the dense solve on the same system and
   start line): Sigma^(1) bitwise and Sigma^(2) to BLOCK_TOL, the solves counted in pair_blocks_info. SG-Gamma/W on
   He/cc-pVDZ (SO3) also with the closed boson sums at m_boson 56.
5. Spin orbitals: H2O/STO-3G in spin orbitals, whose labels carry the spin bit, with twelve pair blocks (the four pair
   irreps of the same-spin pairs, and those of the opposite-spin pairs in each order, (a up, b down) and (a down,
   b up)), K exactly zero between them, and SG-I/L's cycles 1 and 2 with the blocks against without to BLOCK_TOL.
6. Workers and diagnostics: SG-Gamma/W on Ne with n_workers = 2 bitwise n_workers = 1, with the same solve counts, at
   one BLAS thread (skipped where this process may run on one CPU), and cycle_diagnostics at n = 0 reports
   pair_blocks, pair_work_ratio and irreps_dropped with irreps and today's keys without them.
7. A broken partition: Ne's context with one pair moved to another block, so that K has elements between them, and
   Ne's context with one pair left out of every block each raise 'hedin_pair_blocks_broken', solve densely, and give
   the dense run bitwise.

Run: python tests/test_hedin_cycles_point_group.py (about 36 s on one BLAS thread, two forked workers for a few
seconds), or under pytest.
"""
import contextlib
import copy
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
from pyscf import ao2mo, gto, lib, scf

from test_hedin_cycles_matsubara import check
from test_hedin_cycles_speedups import cpus
from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import HEDIN_IRREP_TOL
from src.Base.numerics.numerics import Numerics
from src.Base.utils.parallel.threads import blas_single_threaded
from src.SingleReference.HedinCycles import run_cycles
from src.SingleReference.HedinCycles.matsubara import starts, systems, tangents
from src.SingleReference.HedinCycles.matsubara.backend import Kernel, MatsubaraBackend, leading_factors
from src.SingleReference.HedinCycles.matsubara.systems import (SPIN_IRREP_BIT, System, coulomb_factors, factor_irreps,
                                                               from_pyscf, pair_irreps, pure_coulomb_factors,
                                                               spin_orbital)
from src.SingleReference.HedinCycles.schemes import start_level

#: the factors by pair irrep against coulomb_factors' on the same integrals: their eigenvalues relative to the largest
#: (measured 2.5e-16 to 1.4e-15 on Ne, H2O and N2 in 6-31G), and the integrals' part between pair irreps that they leave
#: out (0.0, 7.7e-17 and 1.7e-14)
FACTOR_TOL = 1e-12
#: pyscf's rounding between pair irreps on SiH4/aug-cc-pVTZ, relative to the largest integral (ADA job 1007729)
SIH4_COUPLING = 3.1e-9
#: the start line by irrep against one eigh of the same Fock matrix, in Ha (measured 2.0e-15 on Ne/6-31G and 1.8e-15 on
#: H2O/6-31G)
LEVEL_TOL = 1e-13
#: the projectors on the degenerate sets of the two start lines (measured 5.6e-16 on Ne and 2.0e-14 on H2O)
PROJECTOR_TOL = 1e-12
#: Sigma^(2) with the blocked solve against the dense solve, relative to its largest element (measured 5.6e-19 to 3.2e-17
#: in checks 4 and 5, and 2.1e-16 for SG-Gamma/W on Ne/6-31G)
BLOCK_TOL = 1e-13
COUNTS = dict(n_fermion=100, n_vertex=6, m_boson=24, m_vertex=6)
#: geometries in Angstrom: H2O exactly C2v, N2 at its equilibrium, and CH4 as the IP panel's reference has it (four
#: decimals, Td only to about 1e-4 Angstrom)
MOLECULES = {'Ne': ('Ne 0 0 0', '6-31g'), 'He': ('He 0 0 0', 'cc-pvdz'),
             'H2O': ('O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692', '6-31g'),
             'H2O-sto': ('O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692', 'sto-3g'),
             'N2': ('N 0 0 0; N 0 0 1.0977', '6-31g'), 'N2-sto': ('N 0 0 0; N 0 0 1.0977', 'sto-3g'),
             'H2-sto': ('H 0 0 0; H 0 0 0.74', 'sto-3g'), 'LiH-sto': ('Li 0 0 0; H 0 0 1.5957', 'sto-3g'),
             'CH4': ('C 0 0 0; H 1.0879 0 0; H -0.3626 1.0257 0; H -0.3626 -0.5128 -0.8883; '
                     'H -0.3626 -0.5128 0.8883', '6-31g')}
_CACHE, _SYSTEMS = {}, {}


def mean_field(label, symmetry=True):
    """pyscf's RHF of one of MOLECULES, with or without symmetry."""
    if (label, symmetry) not in _CACHE:
        atom, basis = MOLECULES[label]
        mol = gto.M(atom=atom, basis=basis, symmetry=symmetry, verbose=0)
        _CACHE[label, symmetry] = scf.RHF(mol).run(conv_tol=1e-12)
    return _CACHE[label, symmetry]


def system_of(label, symmetry=True, spin_adapted=True, ncore=0):
    """from_pyscf's system of mean_field(label, symmetry), made once. Two calls of from_pyscf need not give the same
    bits: with frozen orbitals it asks pyscf for a Fock build, whose threads add their parts in whatever order they end,
    so h can differ in its last digit (GitHub's runs on two threads, 2026-12-22). Runs that a check compares therefore
    share one system."""
    key = label, symmetry, spin_adapted, ncore
    if key not in _SYSTEMS:
        _SYSTEMS[key] = from_pyscf(mean_field(label, symmetry), label, spin_adapted=spin_adapted, ncore=ncore)
    return _SYSTEMS[key]


def backend(label, symmetry=True, spin_adapted=True, n_workers=1, ncore=0, system=None, **hedin):
    """The backend on the HF start at beta = 30 / gap (pyscf's gap of the label's mean field) and COUNTS, on `system`
    where one is given (spin_adapted and ncore then unused), else on the one system_of keeps for that mean field."""
    mf = mean_field(label, symmetry)
    nocc = mf.mol.nelectron // 2
    beta = 30.0 / (mf.mo_energy[nocc] - mf.mo_energy[nocc - 1])
    if system is None:
        system = system_of(label, symmetry, spin_adapted, ncore)
    return MatsubaraBackend(system, 'HF', Numerics(hedin=dict(dict(COUNTS, beta=beta), **hedin)), n_workers=n_workers)


@contextlib.contextmanager
def pair_blocks(on):
    """tangents.PAIR_BLOCKS set to `on` inside the block, restored after it."""
    saved = tangents.PAIR_BLOCKS
    tangents.PAIR_BLOCKS = on
    try:
        yield
    finally:
        tangents.PAIR_BLOCKS = saved


def flags_of(flags):
    return [f['flag'] for f in flags]


def rel(a, b):
    return float(np.abs(np.asarray(a) - np.asarray(b)).max() / np.abs(np.asarray(b)).max())


def same(h1, h2, cycles):
    """Whether two runs' self-energies are bitwise equal at every cycle."""
    return all(np.array_equal(h1.sigmas[c].at_grid(), h2.sigmas[c].at_grid()) for c in range(cycles + 1))


def refused(make, words):
    """Whether make() raises a ValueError whose message holds `words`."""
    try:
        make()
    except ValueError as exc:
        return words in str(exc)
    return False


def eigenvalues(B):
    """The factors' squared norms in ascending order: the eigenvalues of the integrals' (ij),(kl) matrix."""
    return np.sort((np.asarray(B).reshape(len(B), -1) ** 2).sum(axis=1))


def kernel_matrix(alg, triplet=False):
    return Kernel(alg, start_level(alg, 'HF'), alg.line0).static_matrix(triplet)


def labels_by_level(e1, labels1, e2, labels2, tol=1e-6):
    """Whether two runs' orbital labels agree level by level: each run's orbitals in ascending order of their levels
    e1 and e2 (in Ha), and the labels of each degenerate level of the first run (levels within tol) the same set in
    both."""
    o1, o2 = np.argsort(e1, kind='stable'), np.argsort(e2, kind='stable')
    l1, l2 = np.asarray(labels1)[o1], np.asarray(labels2)[o2]
    cuts = np.flatnonzero(np.diff(np.asarray(e1)[o1]) > tol) + 1
    return len(l1) == len(l2) and all(np.array_equal(np.sort(a), np.sort(b))
                                      for a, b in zip(np.split(l1, cuts), np.split(l2, cuts)))


# ---------------------------------------------------------------------------- 1. systems
def check_systems():
    ok = True
    for label in ('Ne', 'H2O', 'N2'):
        mf = mean_field(label)
        C = np.asarray(mf.mo_coeff)
        eri = ao2mo.restore(1, ao2mo.full(mf.mol, C), C.shape[1])
        system = from_pyscf(mf, label, spin_adapted=True)
        pure, dropped = pure_coulomb_factors(eri, system.irreps)
        plain = coulomb_factors(eri)
        dev = (float(np.abs(eigenvalues(pure) - eigenvalues(plain)).max() / eigenvalues(plain).max())
               if len(pure) == len(plain) else np.inf)
        ok &= check(len(pure) == len(plain) and dev <= FACTOR_TOL and dropped <= FACTOR_TOL
                    and factor_irreps(pure, system.irreps) is not None and np.array_equal(system.B, pure),
                    f'{label} ({mf.mol.groupname}): the factors by pair irrep are coulomb_factors\' own, each on one '
                    f'pair irrep, and from_pyscf\'s', f'{len(pure)} factors, eigenvalues {dev:.1e}, dropped '
                    f'{dropped:.1e}, irreps {np.bincount(system.irreps).tolist()}')
        if label == 'Ne':
            off = from_pyscf(mf, label, spin_adapted=True, irreps=False)
            c1 = from_pyscf(mean_field(label, symmetry=False), label, spin_adapted=True)
            ok &= check(off.irreps is None and c1.irreps is None and np.array_equal(off.B, plain),
                        'irreps=False and a molecule without symmetry give a system without irreps, on '
                        'coulomb_factors\' factors')
    by_level = []
    for label in ('Ne', 'N2'):
        mf = mean_field(label)
        atom, basis = MOLECULES[label]
        d2h = scf.RHF(gto.M(atom=atom, basis=basis, symmetry=True, symmetry_subgroup='D2h', verbose=0))
        d2h.run(conv_tol=1e-12)
        system = from_pyscf(mf, label, spin_adapted=True)
        by_level.append(labels_by_level(mf.mo_energy, system.irreps, d2h.mo_energy, d2h.get_orbsym(d2h.mo_coeff)))
    ne = from_pyscf(mean_field('Ne'), 'Ne', spin_adapted=True)
    ok &= check(all(by_level), 'Ne\'s (SO3) and N2\'s (Dooh) irreps, their ids modulo 10, are pyscf\'s D2h labels '
                'level by level', f'Ne {ne.irreps.tolist()}, Ne and N2 {by_level}')
    pair = pair_irreps(ne.irreps)
    a, b = np.argwhere(pair != 0)[0]
    h_bad = ne.h.copy()
    h_bad[a, b] = h_bad[b, a] = 10 * HEDIN_IRREP_TOL * np.abs(ne.h).max()
    P = int(np.flatnonzero(factor_irreps(ne.B, ne.irreps) != pair[a, b])[0])
    B_bad = ne.B.copy()
    B_bad[P, a, b] = B_bad[P, b, a] = 1e-6
    bad_mf = copy.copy(mean_field('H2O'))
    bad_mf.mo_coeff = np.asarray(bad_mf.mo_coeff) * (1 + 1e-4)
    ok &= check(refused(lambda: System(h_bad, ne.B, ne.nelec, spin=2, irreps=ne.irreps), 'couples orbitals of')
                and refused(lambda: System(ne.h, B_bad, ne.nelec, spin=2, irreps=ne.irreps), 'two pair irreps')
                and refused(lambda: spin_orbital(ne.h, ne.B, 2 * ne.nocc, irreps=ne.irreps + SPIN_IRREP_BIT),
                            'integers from 0')
                and refused(lambda: from_pyscf(bad_mf, 'H2O', spin_adapted=True), 'not orthonormal'),
                'refused: h coupling two irreps, a factor on two pair irreps, irreps at the spin bit, orbitals that '
                'are not orthonormal')
    # two-electron integrals that couple two pair irreps, (ab|cc) with a and b of two irreps
    real = systems.pure_coulomb_factors

    def coupled(size):
        """Ne's system and flags, from integrals with one such element at `size` times the largest."""
        def call(eri, irreps):
            eri = eri.copy()
            for i, j in ((a, b), (b, a)):
                eri[i, j, 0, 0] = eri[0, 0, i, j] = size * np.abs(eri).max()
            return real(eri, irreps)
        found = []
        systems.pure_coulomb_factors = call
        try:
            with collecting(found):
                system = from_pyscf(mean_field('Ne'), 'Ne', spin_adapted=True)
        finally:
            systems.pure_coulomb_factors = real
        return system, flags_of(found)
    (kept, none), (lost, raised) = coupled(SIH4_COUPLING), coupled(10 * HEDIN_IRREP_TOL)
    ok &= check(np.array_equal(kept.irreps, ne.irreps) and np.array_equal(kept.B, ne.B) and not none
                and lost.irreps is None and 'hedin_irreps_broken' in raised,
                f'integrals that couple irreps by rounding ({SIH4_COUPLING:.1e} of the largest) give the factors without '
                f'the coupling, and ten times HEDIN_IRREP_TOL a system without irreps and the flag')
    mf = mean_field('Ne')
    ids = np.array(mf.mo_coeff.orbsym)
    p = np.flatnonzero(ids != ids[0])[:2]
    ids[p] = ids[p[::-1]]
    wrong = copy.copy(mf)
    wrong.mo_coeff = lib.tag_array(np.asarray(mf.mo_coeff), orbsym=ids)
    flags = []
    with collecting(flags):
        broken = from_pyscf(wrong, 'Ne', spin_adapted=True)
    return ok & check(broken.irreps is None and 'hedin_irreps_broken' in flags_of(flags),
                      'orbitals labelled wrongly raise \'hedin_irreps_broken\' and give a system without irreps',
                      f'{flags[0]["message"][:110] if flags else "no flag"}')


# ---------------------------------------------------------------------------- 2. the start line by irrep
def degenerate_projectors(e, C1, C2):
    """The largest difference of the projectors of C1 and C2 on each set of levels e within 1e-8 Ha."""
    worst, i = 0.0, 0
    while i < len(e):
        j = i
        while j + 1 < len(e) and e[j + 1] - e[j] < 1e-8:
            j += 1
        P1, P2 = C1[:, i:j + 1] @ C1[:, i:j + 1].T, C2[:, i:j + 1] @ C2[:, i:j + 1].T
        worst, i = max(worst, float(np.abs(P1 - P2).max())), j + 1
    return worst


def check_start_line():
    ok = True
    for label in ('Ne', 'H2O'):
        alg = backend(label)
        st, irreps = alg.start, alg.system.irreps
        e1, C1 = np.linalg.eigh(st.F)
        outside = np.abs(st.C[irreps[:, None] != st.irreps[None, :]]).max()
        ok &= check(np.abs(st.e - e1).max() <= LEVEL_TOL and outside == 0.0
                    and degenerate_projectors(e1, st.C, C1) <= PROJECTOR_TOL and st.irreps_dropped <= FACTOR_TOL,
                    f'{label}: the start by irrep has one eigh\'s levels and degenerate spaces, with orbitals in one '
                    f'irrep each', f'levels {np.abs(st.e - e1).max():.1e} Ha, projectors '
                    f'{degenerate_projectors(e1, st.C, C1):.1e}, dropped {st.irreps_dropped:.1e}')
    saved = starts.eigh_by_irrep
    starts.eigh_by_irrep = lambda F, irreps: saved(F, irreps)[:3] + (10 * HEDIN_IRREP_TOL,)
    try:
        alg = backend('Ne')
    finally:
        starts.eigh_by_irrep = saved
    ok &= check(alg.start.irreps is None and alg.ctx.pair_blocks is None
                and 'hedin_irreps_broken' in flags_of(alg.numerical_flags)
                and np.array_equal(alg.start.e, np.linalg.eigh(alg.start.F)[0]),
                'a Fock matrix that couples irreps above HEDIN_IRREP_TOL: one eigh, no blocks, and the flag')
    mf = mean_field('CH4')
    system = from_pyscf(mf, 'CH4', spin_adapted=True, ncore=1)
    alg = MatsubaraBackend(system, 'HF', Numerics(hedin=dict(beta=10.0, n_fermion=20, n_vertex=2, m_boson=4,
                                                             m_vertex=2)))
    st = alg.start
    spacing = min(abs(st.e[i] - st.e[j]) for i in range(len(st.e)) for j in range(i)
                  if st.irreps[i] != st.irreps[j])
    pair = pair_irreps(st.irreps).ravel()
    cross = pair[:, None] != pair[None, :]
    e1, C1 = np.linalg.eigh(st.F)
    main = np.array([system.irreps[np.argmax(np.abs(C1[:, j]))] for j in range(len(e1))])
    mixing = float(np.abs(C1[system.irreps[:, None] != main[None, :]]).max())
    return ok & check(mf.mol.groupname == 'Cs' and spacing < 1e-5 and not np.any(kernel_matrix(alg)[cross]),
                      'CH4 at the panel\'s geometry (Cs, levels of two irreps close): K stays exactly block diagonal',
                      f'closest levels of two irreps {spacing:.1e} Ha, one eigh\'s orbitals reach {mixing:.1e} '
                      f'outside their irrep')


# ---------------------------------------------------------------------------- 3. the kernel's blocks
def check_kernel_blocks():
    alg = backend('Ne')
    ctx = alg.ctx
    pair = pair_irreps(ctx.irreps).ravel()
    expected = [np.flatnonzero(pair == g) for g in np.unique(pair)]
    blocks_ok = len(ctx.pair_blocks) == len(expected) and all(np.array_equal(a, b) for a, b in
                                                              zip(ctx.pair_blocks, expected))
    cross = pair[:, None] != pair[None, :]
    exact = not np.any(kernel_matrix(alg)[cross]) and not np.any(kernel_matrix(alg, True)[cross])
    ok = check(blocks_ok and exact, 'Ne: the pair blocks are the pair irreps\', and K (singlet and triplet) is exactly '
               'zero between them', f'blocks {[len(p) for p in ctx.pair_blocks]}')
    cut = backend('Ne', factor_cut=1e-2)
    C = cut.start.C
    B = np.einsum('ip,Pij,jq->Ppq', C, cut.system.B, C)
    kept_plain = leading_factors(B, 1e-2).shape[0]
    ok &= check(cut.ctx.naux == kept_plain < B.shape[0] and not np.any(kernel_matrix(cut)[cross])
                and factor_irreps(cut.ctx.B, cut.ctx.irreps) is not None,
                'with factor_cut 1e-2 the cut by irrep keeps as many factors, each on one pair irrep, and K stays '
                'exactly block diagonal', f'{cut.ctx.naux} of {B.shape[0]} factors')
    plain = backend('Ne', symmetry=False)
    return ok & check(plain.ctx.irreps is None and plain.ctx.pair_blocks is None,
                      'a system without irreps has no pair blocks')


# ---------------------------------------------------------------------------- 4. the blocked solve
def blocked_and_dense(label, scheme, symmetry=True, spin_adapted=True, ncore=0, **hedin):
    """Cycles 1 and 2 with the blocked solve and with the dense one: (history, pair_blocks_info) each. Both runs take
    one system, built once: with ncore > 0 from_pyscf takes the frozen core's Coulomb and exchange potential from
    pyscf's in-core build (CVHFnrs8_incore_drv), which hands its integral pairs to the threads dynamically, so that two
    builds on more than one thread can differ in the last bit (test_soft_mode_collisions.one_thread, ADA jobs 1000447
    and 1000496), and the runs' Sigma^(1) are compared bitwise."""
    system = from_pyscf(mean_field(label, symmetry), label, spin_adapted=spin_adapted, ncore=ncore)
    out = []
    for on in (True, False):
        with pair_blocks(on):
            alg = backend(label, symmetry, system=system, **hedin)
            out.append((run_cycles(alg, scheme, 'HF', 2), dict(alg.pair_blocks_info)))
    return out


def check_blocked_solve():
    ok = True
    for label, scheme, kw in (('Ne', 'sg_il', {}), ('Ne', 'sg_gw', {}), ('H2O-sto', 'sg_il', {}),
                              ('N2-sto', 'sg_il', dict(ncore=2)),
                              ('He', 'sg_gw', dict(m_boson=56, closed_boson_sums=True))):
        (hb, ib), (hd, idn) = blocked_and_dense(label, scheme, **kw)
        s1b, s1d = hb.sigmas[1].at_grid(), hd.sigmas[1].at_grid()
        bitwise = np.array_equal(s1b, s1d)
        err = rel(hb.sigmas[2].at_grid(), hd.sigmas[2].at_grid())
        flags = flags_of(hb.numerical_flags)
        more = (', closed sums' if kw.get('closed_boson_sums') else '') + (f', ncore {kw["ncore"]}' if 'ncore' in kw
                                                                           else '')
        ok &= check(bitwise and err <= BLOCK_TOL and ib.get('blocked', 0) >= 1 and not idn and not flags,
                    f'{label}, {scheme}{more}: the blocked solve gives the dense solve\'s Sigma^(2)',
                    f'Sigma^(1) {"bitwise" if bitwise else f"{rel(s1b, s1d):.1e} apart"}, Sigma^(2) {err:.1e}, '
                    f'solves {ib} with the blocks and {idn} without, flags {flags}')
    return ok


# ---------------------------------------------------------------------------- 5. spin orbitals
def check_spin_orbitals():
    alg = backend('H2O-sto', spin_adapted=False)
    ctx = alg.ctx
    block = np.empty(ctx.N * ctx.N, dtype=int)
    for i, p in enumerate(ctx.pair_blocks):
        block[p] = i
    cross = block[:, None] != block[None, :]
    sizes = [len(p) for p in ctx.pair_blocks]
    ok = check(len(sizes) == 12 and sizes[4:8] == sizes[8:] == [n // 2 for n in sizes[:4]]
               and np.any(ctx.irreps >= SPIN_IRREP_BIT) and not np.any(kernel_matrix(alg)[cross]),
               'H2O/STO-3G in spin orbitals: twelve pair blocks (same spins, and each order of opposite spins), K '
               'exactly zero between them', f'blocks {sizes}')
    (hb, ib), (hd, _) = blocked_and_dense('H2O-sto', 'sg_il', spin_adapted=False)
    err = rel(hb.sigmas[2].at_grid(), hd.sigmas[2].at_grid())
    return ok & check(err <= BLOCK_TOL and ib.get('blocked', 0) >= 1,
                      'spin orbitals: the blocked solve gives the dense solve\'s Sigma^(2)', f'{err:.1e}, solves {ib}')


# ---------------------------------------------------------------------------- 6. workers and diagnostics
def check_workers_diagnostics():
    ok = True
    if cpus() < 2:
        print('  [skip] this process may run on one CPU, and the two-worker check needs two')
    else:
        with blas_single_threaded(min_threads=1):
            algs = [backend('Ne', n_workers=k) for k in (1, 2)]
            runs = [run_cycles(a, 'sg_gw', 'HF', 2) for a in algs]
        ok &= check(same(*runs, 2) and algs[0].pair_blocks_info == algs[1].pair_blocks_info,
                    'two workers give one worker\'s run bitwise, with the same solve counts',
                    f'{dict(algs[1].pair_blocks_info)}')
    alg = backend('Ne')
    hist = run_cycles(alg, 'sg_il', 'HF', 1)
    info = alg.cycle_diagnostics(hist, 0)
    plain = backend('Ne', symmetry=False)
    keys = set(plain.cycle_diagnostics(run_cycles(plain, 'sg_il', 'HF', 1), 0))
    new = {'pair_blocks', 'pair_work_ratio', 'irreps_dropped'}
    ratio = alg.ctx.N ** 4 / sum(len(p) ** 2 for p in alg.ctx.pair_blocks)
    return ok & check(set(info) == keys | new and not keys & new and info['pair_work_ratio'] == ratio
                      and info['pair_blocks'] == [len(p) for p in alg.ctx.pair_blocks],
                      'cycle_diagnostics reports the blocks with irreps and today\'s keys without them',
                      f'pair_blocks {info["pair_blocks"]}, work ratio {info["pair_work_ratio"]:.2f}, dropped '
                      f'{info["irreps_dropped"]:.1e}')


# ---------------------------------------------------------------------------- 7. a broken partition
def check_broken_partition():
    ok = True
    with pair_blocks(False):
        dense = run_cycles(backend('Ne'), 'sg_il', 'HF', 2)
    for case in ('splits a pair irrep', 'leaves a pair out'):
        alg = backend('Ne')
        blocks = [p.copy() for p in alg.ctx.pair_blocks]
        if case == 'splits a pair irrep':
            blocks[1] = np.sort(np.append(blocks[1], blocks[0][-1]))
        blocks[0] = blocks[0][:-1]
        alg.ctx.pair_blocks = blocks
        hist = run_cycles(alg, 'sg_il', 'HF', 2)
        ok &= check('hedin_pair_blocks_broken' in flags_of(hist.numerical_flags)
                    and alg.pair_blocks_info == {'dense': 1} and same(hist, dense, 2),
                    f'a partition that {case}: \'hedin_pair_blocks_broken\', the dense solve, bitwise',
                    f'solves {dict(alg.pair_blocks_info)}')
    return ok


def run():
    warnings.simplefilter('ignore')
    print('-- 1. systems')
    ok = check_systems()
    print('\n-- 2. the start line by irrep')
    ok &= check_start_line()
    print('\n-- 3. the kernel\'s blocks')
    ok &= check_kernel_blocks()
    print('\n-- 4. the blocked solve')
    ok &= check_blocked_solve()
    print('\n-- 5. spin orbitals')
    ok &= check_spin_orbitals()
    print('\n-- 6. workers and diagnostics')
    ok &= check_workers_diagnostics()
    print('\n-- 7. a broken partition')
    ok &= check_broken_partition()
    print('\nALL PASSED' if ok else '\nFAILURES DETECTED')
    return ok


def test_hedin_cycles_point_group():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
