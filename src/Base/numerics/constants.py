"""Numeric defaults shared by every layer: physical constants, tolerances, grid
sizes and memory knobs, each with the reason for its value."""
import math

# Physical constants. Defined here and nowhere else: import them, never re-spell
# the digits, so every route reports the same number. Each line says the CODATA
# adjustment its value is from. pyscf.data.nist holds older values for most of
# them (HARTREE2EV = 27.21138602); BOHR_TO_ANGSTROM is CODATA 2010, equal to
# nist.BOHR bitwise, so a geometry passes between pyscf and this code unchanged
# (GEOMETRIC_START_TOL relies on it).
HARTREE_TO_EV = 27.211386245988          # CODATA 2018
HARTREE_TO_KCAL = 627.509474             # CODATA 2018
BOHR_TO_ANGSTROM = 0.52917721092         # CODATA 2010 = pyscf nist.BOHR

# Bytes in one GB and MB in one GB (decimal, as pyscf's max_memory MB is 1e6
# bytes), for every memory estimate.
BYTES_PER_GB = 1e9
# float64 numbers per gigabyte, BYTES_PER_GB / 8: what a block budget in GB holds
FLOAT64_PER_GB = BYTES_PER_GB / 8
MB_PER_GB = 1000.0

# Auxiliary functions per chunk of a pyscf DF loop turned into MO factors
# (`pyscf_interface.mo_factor_block`): bounds the chunk's (nb, nao, nao) copy.
DF_MO_BLOCK = 200

# Imaginary frequencies of the O(N^4) imaginary-axis GW route
# (`GW.imaginary_axis`): its W(i omega) quadrature, minimax by default.
IMAGFREQ_NFREQ = 20

# The stopping tolerance of the set-valued AAA fit (`Base.utils.grids.
# analytic_continuation.AAAFit`): the largest error at the samples left, each
# column scaled by its largest modulus. On exact rational data the fit stops
# at rounding, so 1e-13 stops it there and no earlier (measured on cycle 1 of
# the Hedin cycles, whose density responses are exactly rational).
AAA_RTOL = 1e-13
#: The imaginary-frequency grid types a quadrature may name: the tabulated
#: GreenX minimax grid or a mapped Gauss-Legendre grid. One list for every
#: choice of grid type, checked when the setting is made; for now the GW
#: density's outer grid (`numerics.gwdensity.grid`).
IMAGINARY_FREQUENCY_GRIDS = ('minimax', 'gauss_legendre')

# Defaults of `numerics.gwdensity` (`nfreq`, `grid`), which a run overrides
# there: the outer imaginary-frequency points of the GW density's dynamic
# integral (`GW.density_matrix`), on the minimax grid of [gap/2, span] of
# the particle-hole window. The integrand has structure on every scale from
# half the smallest particle-hole gap (the frontier |eps - mu|) to the
# largest transition energy, so what the grid must resolve is the ratio of
# that window, not the size of the system. It grows with deep core levels
# (heavier atoms), large basis sets and small gaps. A minimax grid is fitted
# to the window itself and follows it; a mapped Gauss-Legendre grid has a
# single scale (w0, near the gap) and loses the far end of a wide window,
# where the deep cores sit. On that window minimax 24 already reaches the
# route's floor (set elsewhere: the W grid and its fit) on every system
# studied, up to HBr and Br2 (span/gap up to 2900), and minimax 16 is within
# 1e-7 of it; the points are cheap next to the W build, so the default keeps
# a wide margin. 34, not 32: most rows of GreenX's 32-point
# frequency table miss their own target by 2-11 % (rows serving
# e_max/e_min = 5846-6665 and >= 10044), which a window of [gap/2, span]
# reaches on Br2/cc-pVDZ PBE0; every row of the 34-point table is sound.
GW_DENSITY_NFREQ = 34
GW_DENSITY_GRID = 'minimax'

# The Lorentzian fit of W_c(i w') on the W grid of the GW density's
# imaginary-frequency Sigma (`GW.imaginary_axis.fitted_self_energy_matrix_imaginary_axis`):
# one pole 2 Omega/(w'^2 + Omega^2) per W-grid point, the Omega log-spaced over
# [LOW * gap, HIGH * span] of the particle-hole window, and a Tikhonov
# regularization relative to the largest singular value squared of the
# (column-normalized) design matrix. Fixed, not user settings. The poles
# overlap, so without regularization the fit is rank-deficient and its
# amplitudes are fragile; the regularization only has to be large enough to
# fix them, and the density hardly depends on its value beyond that.
GW_DENSITY_W_FIT_LOW = 0.5
GW_DENSITY_W_FIT_HIGH = 2.0
GW_DENSITY_W_FIT_TIKHONOV = 1e-10

# Lorentzian broadening for self-energy denominators / spectral functions.
DEFAULT_BROADENING_ETA = 1e-3

# Relative eigenvalue floor of the Coulomb metric's square root, the gauge of
# the separable factors (D = M^T V^1/2): a direction below it is the metric's
# numerical null space and is dropped from the root rather than carried at
# the rounding level. It can sit this low because the root is never
# inverted: a small eigenvalue enters it as w^1/2, which is harmless.
AUX_METRIC_ROOT_FLOOR = 1e-12

# How negative, relative to the largest eigenvalue, a dressed metric v + vtilde
# may be before its root is refused. v + vtilde is a positive kernel, so a
# negative eigenvalue beyond rounding means the discretized reaction field
# over-screens the bare interaction: an error of the cavity or of eps, not a
# truncation to be dropped.
AUX_METRIC_INDEFINITE_TOL = 1e-10

# The bytes of auxiliary-metric eigensystems and roots `separable_ri` keeps,
# keyed by the metric's content (`metric_eigensystem`): a chain asks for the
# same (V + vtilde)^1/2 several times per geometry -- each factor, the
# reaction field's congruence, the D branch's root and its adjoint -- and the
# eigendecomposition is the cost. A metric too large for the budget is not
# kept; the row fit's `metric_root` never is.
METRIC_ROOT_CACHE_BYTES = 512 * 2**20

# The smallest dimension of a symmetric eigenproblem that every rank of a
# genuine MPI communicator solves together through ELPA (`elpa_eigh`) instead
# of rank 0 or every rank solving it alone: the auxiliary metric's factor,
# the ISDF metric root's decomposition and the SCF's generalized
# eigenproblem. ELPA and LAPACK agree to rounding,
# not to the bit, and ELPA's bits depend on the rank count. Below it, on one
# rank, or without pyelpa, the solve is the serial one, bit for bit. The
# default of `LayoutNumerics.shared_eigensolve_min`: None, off, so every such
# solve stays serial unless a run sets a dimension. With ELPA on, the DF
# metric's eigen-replacement moved the CzBN1 aug-cc-pVDZ ground state by 1e-5
# Ha for 27 s at 4 nodes and 2 s at 8.
SHARED_EIGENSOLVE_MIN_DIM = None

# Eigenvalues within this fraction of the largest |eigenvalue| of each other
# span one degenerate subspace for `eigenvector_gauge`, which takes the
# subspace's basis from its projector rather than from the solver.
EIGH_DEGENERATE_RTOL = 1e-10

# The largest OPENBLAS_NUM_THREADS a stock OpenBLAS build accepts. Its thread
# pool is sized at compile time (NUM_THREADS); asking for more can segfault
# mid-SCF. Every launcher that sets the thread environment clamps OpenBLAS to
# this while leaving OMP free to use the whole node.
OPENBLAS_MAX_THREADS = 128

# OpenMP's wait policy for a launch that sets none. An active (spinning) wait
# keeps every idle OpenMP thread on its core between parallel regions, where it
# competes with the BLAS pool and the Python thread; a passive wait sleeps.
# Only waiting changes: no sum is reordered, so no number moves.
OMP_WAIT_POLICY_DEFAULT = 'passive'

# Validated ISDF interpolation grids: {basis: {level: (A1, A2, A3, B1)}}, the
# Lebedev sub-shell replica counts measured to reach an accuracy; the only
# place a validated count is written down.
#
# A level is an accuracy target, not a size: the largest deviation of the lowest
# BSE roots from `solve_bse_df` at the same mean field, over sixteen molecules
# spanning H B C N O Si P S (fifteen at cc-pVQZ), singlets and triplets, with
# the roots matched between the two routes. G1 < 8 meV, G2 < 4 meV, G3 < 2 meV,
# at 6*A1 + 8*A2 + 12*A3 + 24*B1 points per atom. Each level is the cheapest
# rung of the ladder 8, 16, ... 72 (A1 = rung) that meets its target on both
# spins.
#
# The ladder is not monotone, so an entry licenses its own count and no other.
# A missing level is a refusal, not a fallback: nobody measured it, so a
# neighbouring level, a larger count and another basis are all equally
# unlicensed. aug-cc-pVQZ has no entry; cc-pVTZ G3 is the best rung although
# it measures 2.02 meV (glyoxal triplet) against 2 meV. Worst root error at the
# entry, meV: cc-pVDZ 16 6.79 / 24 1.94; aug-cc-pVDZ 16 6.66 / 24 1.86; cc-pVTZ
# 16 4.40 / 32 3.18 / 40 2.02; aug-cc-pVTZ 24 3.88 / 32 1.43; cc-pVQZ 32 3.81 /
# 64 1.41.
#
# 'GH' is not an accuracy target: it is the grid a finite-difference Hessian of
# an ISDF-K mean field is built on (`ISDF_HESSIAN_MIN_GRID`), set by the
# smoothness of the energy surface and not by the BSE roots: cc-pVDZ
# formaldehyde frequencies against density fitting are off by up to 93 cm^-1
# (HF) and 24 cm^-1 (B3LYP) at (24, 15, 9, 3), by 35 and 11 at (32, 20, 12, 4).
# The 'GH' radii are the ones the Hessian was validated on; do not re-optimize
# them for the BSE. A basis without a 'GH' entry has no validated Hessian grid.
# The target each level is validated to, in eV: G1 < 8, G2 < 4, G3 < 2 meV.
ISDF_GRID_ACCURACY_TARGET_EV = {'G1': 8e-3, 'G2': 4e-3, 'G3': 2e-3}

# The ISDF-vs-DF acceptance check of a geometry (`photophysics.df_check`).
# Its Davidson residual, Ha: the check decides a pass or a fail at the meV
# scale of the targets above, and two kernels are solved per spin per stage.
DF_CHECK_BSE_CONV_TOL = 1e-6
# The largest |eps_DF - eps_ISDF| on the explicit set, eV, that still proves
# the two mean fields order their orbitals alike (same functional; the ISDF-K
# and the J/K fit differ by a few meV).
DF_CHECK_ORBITAL_MATCH_TOL_EV = 5e-2
# Roots solved above the compared one, so the Davidson's last root is not it.
DF_CHECK_ROOTS_ABOVE_FOLLOWED = 3

# Orbitals listed on each side of the gap in a vertical record's
# quasiparticle spectrum, and the largest quasiparticle shifts (or the worst
# unrepresented orbital densities) a vertical record reports.
VERTICAL_FRONTIER_LISTED = 3
VERTICAL_WORST_LISTED = 8

# The production TADF run's command-line defaults (`photophysics.cli`), each
# named in --help. The functional of the chain (the factors' grid level has
# no default: --grid-accuracy is required); the BSE roots solved (above every
# reported one) and the roots reported per spin; the shape of the frozen
# quasiparticle shift beyond the explicit set.
TADF_REFERENCE = 'lrc-wpbeh'
TADF_NROOTS = 6
TADF_N_STATES = 3
TADF_OUTSIDE_SCISSOR = 'curve'
# Threads per rank, and the memory (MB) of a launch whose scheduler names no
# allocation.
TADF_THREADS = 2
TADF_ALLOCATION_MB = 100000
# The UISC rate model's defaults (`photophysics.declaration.UiscModel`): the
# promoting modes differenced, the dimensionless step each way, the lowest
# singlets and triplets of the coupling block, and the reorganization
# energies (eV) Samanta et al., J. Am. Chem. Soc. 139, 4042 (2017), Sec. 2
# scan with S = 0.
UISC_N_MODES = 12
UISC_DQ = 0.1
UISC_BLOCKS = (2, 2)
UISC_LAMBDA_SAMANTA_EV = (0.10, 0.20)
ISDF_GRID_ACCURACY = {
    'cc-pvdz':     {'G1': (16, 10, 6, 2), 'G2': (24, 15, 9, 3),
                    'G3': (24, 15, 9, 3), 'GH': (32, 20, 12, 4)},
    'cc-pvtz':     {'G1': (16, 10, 6, 2), 'G2': (32, 20, 12, 4),
                    'G3': (40, 25, 15, 5), 'GH': (40, 25, 15, 5)},
    'cc-pvqz':     {'G1': (32, 20, 12, 4), 'G2': (32, 20, 12, 4),
                    'G3': (64, 40, 24, 8)},
    'aug-cc-pvdz': {'G1': (16, 10, 6, 2), 'G2': (24, 15, 9, 3),
                    'G3': (24, 15, 9, 3)},
    'aug-cc-pvtz': {'G1': (24, 15, 9, 3), 'G2': (24, 15, 9, 3),
                    'G3': (32, 20, 12, 4), 'GH': (40, 25, 15, 5)},
    'def2-tzvpp':  {'G1': (40, 25, 15, 5), 'G2': (40, 25, 15, 5),
                    'G3': (40, 25, 15, 5)},
}

# The pivots per atom a named level carries at a basis: the floor of its
# default pivot count (`ao_product_fit.level_pivot_floor`), which still grows
# where the factors miss an orbital density. Only a named level carries it;
# explicit shell counts keep the default count (`pivot_count`). At def2-TZVPP
# the default (200 a atom at these molecules) leaves the kernel error to the
# count, not the grid: SiCl2 15.3 meV at (40, 25, 15, 5) on 711 points, 1.0 at
# (32, 20, 12, 4) on 1200. Measured, PBE0/def2-TZVPP with def2-TZVPP-RI, DF
# mean field and DF G0W0 diagonal on both sides, three lowest singlets and
# triplets of BSE-TDA, worst |ISDF - DF| over twelve molecules holding H C N O
# F Si P S Cl Se Br: (40, 25, 15, 5) 0.68 meV at 400 a atom, 0.42 at 600;
# (24, 15, 9, 3) 1.1 meV at 400 and 2.0 at 600 where it builds, but its Se and
# Br factors are refused at 400 and Se's at 600. No def2-TZVPP level resolves
# the most diffuse virtual of a benzenoid ring: refused there, as every
# missed density is.
ISDF_GRID_PIVOTS_PER_ATOM = {
    'def2-tzvpp': {'G1': 400, 'G2': 400, 'G3': 400},
}

# Multi-start descents behind every grid tabulated above. A shipped radii row is
# keyed on its recipe as well as its counts, so the same counts found from one
# start are a different grid and not the one that was scored.
ISDF_GRID_N_START = 8

# Highest auxiliary angular momentum the ISDF interpolation grid represents.
ISDF_MAX_AUX_L = 5

# Auxiliary set standing in for an element the augmented RI family lacks, keyed
# (element, orbital basis). Mg has no aug-cc-pV{D,T}Z-ri. Lowest five BSE singlets
# of MgH2, MgF2, Mg(OH)2 against the autoaux set, Mg set varied, others genuine:
# cc-pVQZ-ri stays within 1.0 meV (cc-pVDZ-ri up to 3.9, cc-pVTZ-ri 1.7 at aug-DZ),
# and it reaches l = 5 = ISDF_MAX_AUX_L (src/Base/basis/ri_fallback.py).
ISDF_AUX_FALLBACK = {('Mg', 'aug-cc-pvdz'): 'cc-pvqz-ri',
                     ('Mg', 'aug-cc-pvtz'): 'cc-pvqz-ri'}

# CasidaSolver-only: TDA-shortcut threshold and omega^2 clipping before sqrt().
CASIDA_NUMERICAL_EPS = 1e-6

# Newton solve of the pair-channel Riccati equation B^+ + D T + T A + T B T = 0
# (ring-CCD / ladder-CCD amplitudes, LinearResponse/riccati.py): converged when
# max|residual| falls below the tolerance. Newton is quadratic from T = 0 for a
# stable channel, so the cap is a safeguard, not a budget.
RICCATI_CONV_TOL = 1e-10
RICCATI_MAX_ITER = 50
# The DF-streamed ladder amplitudes iterate Jacobi steps with DIIS instead of
# Newton (no pair-space Sylvester solve at scale): linear, not quadratic.
RICCATI_MAX_ITER_JACOBI = 200

# N^{-1/2} v by Lanczos (ADC/solve.py apply_inverse_sqrt), the Faddeev-ADC(3)
# metric turned into a plain symmetric eigenproblem vector by vector: stop when
# two successive Krylov approximations agree to tol*|v|. The metric is 1 + dN
# with dN small, so a handful of steps settle it; the cap is a safeguard.
INV_SQRT_LANCZOS_TOL = 1e-12
INV_SQRT_LANCZOS_MAX_STEPS = 100

# Chunk size for blocked exciton contractions (memory/speed tradeoff only).
DEFAULT_BLOCK_SIZE = 512

# Eigenvalue-self-consistent GW (evGW): the quasiparticle energies are
# reinjected into G and P0 and the cycle repeated until the set stops moving.
# The tolerance is on max |delta eps| in Hartree; 1e-5 is 0.27 meV, below the
# basis and grid errors of any quantity built on top.
EVGW_MAX_CYCLE = 30
EVGW_TOL = 1e-5
# Linear mixing eps <- (1 - d) eps_new + d eps_old. Zero is the plain fixed
# point; raise it only for a spectrum that oscillates, which happens when a
# level crosses another between cycles.
EVGW_DAMPING = 0.0
# DIIS subspace for the evGW fixed point, and the cycle it starts on. The first
# cycle is the whole mean-field-to-G0W0 jump, several eV and nothing like the
# later steps, so extrapolating through it hurts; DIIS takes over once the
# iteration is in the linear regime.
EVGW_DIIS_SIZE = 8
EVGW_DIIS_START = 2

# Quasiparticle-self-consistent GW (qsGW). The loop stops when HOMO and LUMO
# move by less than EVGW_TOL and the density by less than QSGW_DM_TOL,
# ||D' - D||_F / nmo, PySCF's criterion. The DIIS space is PySCF's qsGW one;
# QSGW_MIXING_LAMBDA is the new Hamiltonian's weight lambda in Kaplan's linear
# mixing (J. Chem. Theory Comput. 12, 2528 (2016), eq. 21, their 0.3), used
# only when mixing='linear'. QSGW_BLOCK_ELEMS bounds the (chunk, norb, nmo)
# buffers of the static self-energy builder: 2**24 doubles is 128 MB each.
QSGW_DM_TOL = 1e-6
QSGW_DIIS_SIZE = 10
QSGW_MIXING_LAMBDA = 0.3
QSGW_BLOCK_ELEMS = 2**24
# SRG flow parameter s of the qsGW static self-energy, in Hartree^-2 (Marie and
# Loos, JCTC 2023, doi 10.1021/acs.jctc.3c00281, eq. 44). A diagonal term with
# energy denominator a enters with weight 1 - exp(-2 a^2 s), above 0.99 for
# |a| > 4.1 eV at s = 100. Off the diagonal the kernel K(a, b) is at most
# (1 + sqrt 2) / (2 max(|a|, |b|)) at every s, so a virtual's near-pole terms
# stay out of its couplings to the occupied orbitals, the block that rotates the
# density; mode A carries them there at size 1/eta. Marie and Loos recommend
# 500 or 1000 (accuracy plateau from s = 50, judged from a HF start). On water
# cc-pVDZ from s = 200 up the high virtuals carry two self-consistent branches
# and PBE and PBE0 starts end 0.9 to 1.6 meV apart at the frontier; at s = 100
# they agree to 1e-4 meV, with HOMO and LUMO about 1 meV from s = 1000.
QSGW_SRG_FLOW = 100.0
# Relative error bound of the quadrature behind the SRG kernel,
# (1 - exp(-s lam)) / lam = int_0^s exp(-t lam) dt ~ sum_n w_n exp(-t_n lam):
# each term of Sigma~ is off by at most this fraction of itself.
QSGW_SRG_QUAD_TOL = 1e-7

# Defaults of `numerics.downfolding`, the static environment self-energy of the
# RPA downfolding (`EffectiveHamiltonian.Downfolding.methods.rpa`).
# The SRG flow parameter s of Sigma_bar^E, Hartree^-2 (Marie and Loos, JCTC
# 2023, doi 10.1021/acs.jctc.3c00281, eq. 44): Marie and Loos recommend 500
# to 1000 for their one-shot and self-consistent schemes. Separate from
# QSGW_SRG_FLOW: that one is held at 100 by the self-consistent qsGW loop's
# branch problems in the high virtuals, which a one-shot Sigma_bar^E on the
# active orbitals does not have. A term with denominators a, b is damped by
# 1 - exp(-(a^2 + b^2) s), so terms further than about 1/sqrt(2 s) = 0.03 Ha
# from a pole are kept whole.
DOWNFOLDING_SRG_S = 500.0
# The 'averaged' pole check warns of an active orbital energy within this many
# 1/sqrt(2 s) of the pole-free window's edge: beyond three such widths the SRG
# damping exp(-(a^2 + b^2) s) of every term is below exp(-9), so a
# regularization is not needed there; closer in, the undamped terms of
# 'averaged' (eta = 0) grow without bound.
DOWNFOLDING_POLE_MARGIN = 3.0
# The 'sigma_poles' check warns when the SRG damping moves an element of
# Sigma_bar^E by more than this, in Ha: max |Sigma_bar(s) - Sigma_bar(inf)|.
# The damping is the regularization at work, so a small one is expected;
# above this H_eff depends on the choice of srg_s at the level the code
# treats as significant elsewhere: the threshold of the continuation
# warning (DOWNFOLDING_SIGMA_CONTINUATION_WARN), which never fires for the
# same run, and the accuracy the route tests aim for. At 1e-6 the
# regularization itself is reported.
DOWNFOLDING_SRG_DAMPING_WARN = 1e-4
# The 'sigma_continuation' diagnostic of the imaginary-axis routes warns when
# two Pade fits of S^E on disjoint halves of the nodes (even- and
# odd-indexed) disagree by more than this, in Ha, at an element's evaluation
# point: the 1e-4 Ha target of the continued Sigma_bar^E. The
# spread is a lower-bound-type indicator, not an error bound: near the
# pole-free window's edge the continuation amplifies the small error of the
# sampled S^E (2e-8) and the spread falls short of the error by ten to
# twenty times (water/6-31G, occupied 3, 4 and virtual 5, 6, 12: 0.089 Ha
# from the edge, spread 3.6e-5 against an error of 7.0e-4; with the H
# positions at 0.95, 0.111 Ha, 3.0e-5 against 3.5e-4), so a quiet spread
# does not certify the result there; the guard near the edge is
# DOWNFOLDING_CONTINUATION_MARGIN. Elsewhere it can exceed the error
# (benzene (6,6): spread 1.2e-5, error 1.6e-7; water virtual 11 at 0.277 Ha:
# 1.9e-4, error 6.9e-5).
DOWNFOLDING_SIGMA_CONTINUATION_WARN = 1e-4
# The numerical routes (imagfrequency, space-time) warn of Sigma^E for an
# active orbital closer than this, in Ha, to the edge of the pole-free window
# (or pole_margin/sqrt(2 s), if larger), and compute it all the same: the
# Pade continuation from the imaginary axis loses accuracy towards the poles
# (3.5e-4 at 0.111 Ha and 7.0e-4 at 0.089 Ha from the edge, the comment of
# DOWNFOLDING_SIGMA_CONTINUATION_WARN above). Fixed by measurement, the
# error of Sigma_bar^E against casida on the same three-index object
# (srg_s = None, default numerics), against the active orbitals' smallest
# distance d to the window edge, over water/6-31G spaces along a symmetric
# O-H scan (0.6 to 1.3 of equilibrium) and benzene (6,6) cc-pVDZ spaces:
#   d (Ha)  error (Ha)   space (occupied | virtual), O-H scale
#   0.049   1.1e-3       water 3, 4 | 5, 6, 12, 1.10
#   0.089   7.0e-4       water 3, 4 | 5, 6, 12, 1.00
#   0.111   3.5e-4       water 3, 4 | 5, 6, 12, 0.95
#   0.143   3.4e-4       water 3, 4 | 5, 6, 12, 0.75
#   0.153   1.2e-4       water 3, 4 | 5, 6, 12, 0.85
#   0.162   1.1e-4       water 3, 4 | 5, 6, 12, 0.825  (the last above 1e-4)
#   0.171   8.7e-5       water 3, 4 | 5, 6, 12, 0.80
#   0.190   7.6e-5       water 3, 4 | 5, 6, 11, 0.75
#   0.277   6.9e-5       water 3, 4 | 5, 6, 11, 0.80
#   0.41-0.65  <= 1.7e-5 water 3, 4 | 5, 6, 9 / 10 / 11 and 2, 4 | 5, 6, 8
#   0.078   1.2e-5       benzene 16, 19, 20 | 21, 22, 35
#   0.316   1.6e-7       benzene 16, 19, 20 | 21, 22, 29 (the pi space)
# Every case beyond d = 0.17 meets 1e-4 (some much closer do too, e.g. a
# water high virtual whose nearest pole carries a small residue: 1.5e-6 at
# d = 0.001, so the distance is a sufficient, not a sharp, criterion); 0.26
# is 1.5 times that.
# Space-time samples S^E as imagfrequency does (the Lorentzian fit of W on
# its own ISDF factors), so the margin is the same. The scan repeated there
# (water, NH3, benzene in cc-pVDZ, G1 grid, 160 spaces) compares with casida
# on the RI factors, so it holds the ISDF fit of the integrals as well:
# beyond 0.26 Ha at most 4.2e-5 (water), 8.2e-6 (NH3) and 8.5e-5 (benzene).
# The continuation error alone, against casida on the same ISDF factors, was
# checked on 5 spaces (three of benzene, two of NH3, none of water): at
# most 9.3e-7. Sampling the space-time
# GW self-energy through its imaginary-time quadrature instead left 1e-7 of
# noise on the nodes and errors of 1e-4 to 5e-4 for orbitals far from the
# gap at any distance; that sampler is not used.
DOWNFOLDING_CONTINUATION_MARGIN = 0.26
# Omega_min of the pole-free window on the numerical routes (imagfrequency,
# space-time), which diagonalize nothing, is the lowest root of the full
# Casida problem, found by a Lanczos iteration that never builds it
# (`rpa.lowest_excitation`). The seed of its start vector. The vector is
# pseudo-random because it has to overlap with the lowest root: one with
# equal weights on degenerate pairs is orthogonal to their antisymmetric
# combinations, and such a combination can be the lowest root, since its
# transition density vanishes and the Coulomb kernel leaves it at the
# orbital-energy gap. N2 in symmetry-adapted orbitals is the case:
# pi_x -> pi*_y minus pi_y -> pi*_x, where an equal-weight start returned
# the next root, 0.056 Ha (6-31G) and 0.049 Ha (cc-pVDZ) too high. The seed
# is fixed so that Omega_min is the same number on every run.
DOWNFOLDING_OMEGA_LANCZOS_SEED = 0
# Working set, in GB, of one block of excitations of the SRG Sigma_bar^E
# (`rpa.srg_self_energy`, Eq. 44) when numerics.layout.tile_gb is None: the
# kernel (D_tr + D_ur)/(D_tr^2 + D_ur^2) [1 - exp(-(D_tr^2 + D_ur^2) s)] is
# (nexc, n_act, n_act, n_r), and whole, with its four other temporaries,
# about 5 GB on benzene/cc-pVTZ (10,10) (nexc 5103, n_r 254), where the
# residues w are 0.1 GB and X+Y 0.2 GB. A quarter GB keeps the block below
# what the casida route already holds, and still hundreds of excitations
# (246 there), so the loop costs nothing; the block moves only the memory
# and the order of the sum over excitations.
DOWNFOLDING_SIGMA_TILE_GB = 0.25

# Energy convergence of the active-space exact diagonalization (pyscf FCI);
# tight because its densities land in a gradient, not only its energy.
FCI_CONV_TOL = 1e-13

# The spin penalty of the active-space FCI at a requested total spin
# (`solve(..., spin=2S)`), Eh: pyscf's fci.addons.fix_spin_ at Ms = S adds
# shift (S^2 - S(S+1)), zero on the requested spin and lifting every higher
# S' by shift [S'(S'+1) - S(S+1)]: 2 Eh from a singlet to a triplet, 4 Eh
# from a triplet to a quintet. pyscf's default, 0.2, lifts a triplet by 0.4
# Eh only, which on H4/sto-3g left the lowest triplet below the fourth
# singlet (tests/test_active_space_solver.py); 0.5 sufficed there.
# FCI_SPIN_SQUARE_TOL: how far <S^2> of a returned root may be from S(S+1);
# a root beyond it is of another spin and is refused, its energy carrying the
# penalty.
FCI_SPIN_PENALTY_SHIFT = 1.0
FCI_SPIN_SQUARE_TOL = 1e-6

# The active-space DMRG (block2): bond dimension, sweep count, the noise added
# in the sweeps and the tolerance of its Davidson.
DMRG_BOND_DIM = 500
DMRG_N_SWEEPS = 20
DMRG_NOISE = 1e-4
DMRG_DAVIDSON_TOL = 1e-12

# The active-space coupled cluster (pyscf's CCSDT / CCSDTQ): the amplitude
# iteration stops when the energy moves by less than CC_ACTIVE_ENERGY_TOL and
# the residual norm is below CC_ACTIVE_RESIDUAL_TOL, or after
# CC_ACTIVE_MAX_CYCLE cycles; its Hartree-Fock reference in the active space
# converges to CC_ACTIVE_SCF_TOL within CC_ACTIVE_SCF_MAX_CYCLE cycles.
CC_ACTIVE_ENERGY_TOL = 1e-10
CC_ACTIVE_RESIDUAL_TOL = 1e-8
CC_ACTIVE_MAX_CYCLE = 200
CC_ACTIVE_SCF_TOL = 1e-12
CC_ACTIVE_SCF_MAX_CYCLE = 200

# |element| below which an active-space vertex counts as absent, or a spin or
# Hermiticity residual of the effective Hamiltonian as round-off.
ACTIVE_SPACE_VERTEX_TOL = 1e-10

# The direct DF exchange diagonal (`qp_solve._df_direct_exchange_diagonal`):
# natural occupations of the density below DF_EXCHANGE_OCCUPATION_FLOOR times
# the largest, and Coulomb-metric eigenvalues below DF_EXCHANGE_METRIC_FLOOR
# times the largest, are dropped.
DF_EXCHANGE_OCCUPATION_FLOOR = 1e-10
DF_EXCHANGE_METRIC_FLOOR = 1e-12

# The (A - B) probe (`LinearResponse.probe`): its residual tolerance, and the
# looser tolerances a sign-only probe tries first, stopping at the first that
# proves the sign (theta -+ |r| clear of zero).
AMB_PROBE_TOL = 1e-6
AMB_PROBE_SIGN_TOLS = (1e-2, 1e-3, 1e-4)

# The static correction's relaxed density on the tighter tolerance of a
# correlated force.
CORRELATION_CPHF_TOL = 1e-10

# QP root-finding (src/Solvers/qp_equation.py).
QP_GRAPHICAL_TOL = 1e-8
QP_GRAPHICAL_N_OMEGA = 150
QP_GRAPHICAL_MAX_BISECTION = 100
# Central-difference step (Hartree) for dSigma/dw when evaluating Z.
QP_Z_DERIV_STEP = 1e-3
# <S^2> above S(S+1) by more than this on an unrestricted reference is warned:
# the quasiparticle energies of a spin-contaminated determinant describe a
# mixture of spin states, which no correction downstream undoes.
UHF_SPIN_CONTAMINATION_WARN = 0.1

# Singlet/triplet factor on the bare exchange kernel of a Casida/BSE problem:
# kappa (ia|jb) with kappa = 2 for a singlet and 0 for a triplet.
KAPPA = {'singlet': 2.0, 'triplet': 0.0}

# Working-set budget in GB for the tiled (M, M) intermediates of the ISDF
# routes: the polarizability sweep and the BSE block action. Memory only; the
# flop count is unchanged.
ISDF_TILE_GB = 4.0

# The most grid rows a (rows, M) tile of an (M, M) intermediate holds
# (`space_time.square_tile_rows`): the polarizability's Green's functions, their
# adjoints and the BSE's factorized adjoint. Above it no rank forms an (M, M)
# array whole, whatever ISDF_TILE_GB allows (at M = 10000 the budget alone gives
# every row); at or below it the tiles are the budget's, the same bits. A tile of
# 2048 rows at M = 15000 is 0.25 GB.
ISDF_SQUARE_TILE_ROWS = 2048

# Grid points per tile of the row-distributed ISDF fit (`fit_rows`): the Gram
# tiles, the Cholesky panels and diagonal blocks, the substitution blocks, the
# three-centre contraction and the projections all run on tiles of this edge,
# owned block-cyclically. Fixed, never derived from the rank count: a GEMM's
# bits depend on its call shape, so the same tile sequence whoever owns it is
# what makes the factor, the solve and D bitwise identical at every rank
# count. 256 cuts the 14200 points of a 70-atom emitter's fit into 56 tiles, so
# that 64 ranks still share the tile work (512 left 36 of them idle); the
# trailing update's inner dimension is one BLAS panel.
FIT_CHOLESKY_BLOCK = 256

# Share of the fit's working set (`fit_settings` 'block_memory_gb') one shell
# run's block of three-centre integrals may take in the AO-product fit's
# projection and its adjoint (`ao_product_fit.fit_shell_runs`); the rest holds
# the half-transformed tiles formed from it.
AO_PRODUCT_BLOCK_SHARE = 0.25

# How an ISDF fit is realized: 'replicated', the whole fit on every rank
# (`fit_M_streaming`), or 'rows', `separable_ri.fit_rows` by the grid-row tiles
# above. A realization, not a functional: both solve one estimator, the Gram
# matrix over every product pair and F D^T over the screened pairs.
FIT_REALIZATIONS = ('replicated', 'rows')

# GB of float64 the fit adjoint formed whole may hold on one rank: the test set
# over every product pair and the auxiliaries, (M, nao*n2 + naux), three times
# (D_test, its adjoint, one temporary), F of the same width and the whole
# (nao, nao, naux) three-centre tensor with its adjoint, estimated before any
# is allocated (`isdf_derivatives.whole_fit_adjoint_gb`). The size grows as
# M * nao^2 and does not divide by the rank count, since every rank forms it.
# Above the cap the whole form refuses and names the row fit, whose adjoint
# runs in the fit's grid-row tiles (`fit='rows'`).
WHOLE_FIT_ADJOINT_MAX_GB = 256.0

# What the ISDF fit is trained on (`IsdfNumerics.test_set`). 'duchemin_blase':
# every AO times the AOs up to l_max_second plus the auxiliary functions, the
# residual on the RI coefficients (Duchemin and Blase, JCP 150, 174120 (2019)).
# 'ao_products': every AO product chi_m chi_n and nothing else, the residual in
# the Coulomb metric (`ao_product_fit`). On augmented bases the first misses the
# densities of near-null AO combinations, and a BSE on such factors binds a
# spurious root (CBP, LRC-wPBEh/aug-cc-pVDZ in the full basis: S1 2.6 eV below
# DF-RI at 27528 points, on the tabulated G3 grid and on pivoted points alike);
# the second puts every root within 0.5 meV of DF-RI at 9000 pivoted points.
# A grid named without a test set (a level, counts or radii) is 'ao_products'
# on points pivoted by ISDF_PIVOT_FRACTION / ISDF_PIVOT_POINTS_PER_ATOM; the
# first is reached only by naming it.
ISDF_DUCHEMIN_BLASE = 'duchemin_blase'
ISDF_AO_PRODUCTS = 'ao_products'
ISDF_TEST_SETS = (ISDF_DUCHEMIN_BLASE, ISDF_AO_PRODUCTS)
#: The test set a named grid means where none is named.
ISDF_DEFAULT_TEST_SET = ISDF_AO_PRODUCTS

# The parent grid points are hard-pivoted from (`IsdfNumerics.pivot_points`):
# the tabulated atomic grid of the level or counts with every sub-shell's radii
# resampled this many times as densely (log r interpolated over the sorted
# radii, the optimized clustering kept). Two was measured: on CBP and PXZ-TRZ
# (aug-cc-pVDZ, about 55000 parent points) the pivot reaches DF-RI within
# 0.6 meV at 9000-10000 points.
ISDF_PIVOT_PARENT_FACTOR = 2

# The pivoted point count where none is asked for (`ao_product_fit.pivot_count`):
# max(ISDF_PIVOT_FRACTION x the parent, ISDF_PIVOT_POINTS_PER_ATOM x the atoms),
# at most the parent. The tabulated levels' parents hold the same points for
# every element (G3 x2: 888 per atom, G1 x2: 592), so at them the per-atom
# count decides. Measured, LRC-wPBEh/aug-cc-pVDZ full basis, lowest three
# singlets and triplets on the DF-RI Kohn-Sham diagonal, worst |ISDF - DF-RI|:
# CBP (62 atoms) 0.45 meV at 9000, 0.17 at 11000; PXZ-TRZ (60) 0.57 at 10000,
# 0.10 at 15000; DMABN (21) 0.91 at 3500, 0.71 at 5000. The rule gives 12400,
# 12000 and 4200, each between two measured counts within 1 meV.
ISDF_PIVOT_FRACTION = 0.16
ISDF_PIVOT_POINTS_PER_ATOM = 200

# The factor a default pivot count grows by where the factors miss an orbital
# density (`ao_product_fit.grown_pivot_count`): the points are pivoted again
# with this many times as many, at most the parent, and checked again; only
# the whole parent is refused. Measured on cc-pVTZ high virtuals (LRC-wPBEh,
# G0W0/BSE-TDA, S1 and T1): ketene moves 1.0 / 0.8 meV from the default to
# 3000 points and 0.1 / 0.0 meV from 3000 to 6000; propynal, refused at the
# default, moves 0.1 meV from 3000 to 6000.
ISDF_PIVOT_GROWTH = 2

# GB of the pivot's factor columns one rank may hold (`ao_product_fit.pivot_gb`):
# count x (the parent rows it owns) float64; the parent's Gram matrix is never
# formed. About 16 GB over the ranks at 20000 of 100000 parent points (a
# 119-atom molecule in aug-cc-pVDZ). Above it the pivot is refused before
# anything is formed: run it over more ranks.
ISDF_PIVOT_MAX_GB = 64.0

# Points the blocked pivot (`ao_product_fit.column_pivots`) takes as
# candidates for one block: their residual Gram matrix is formed and pivoted
# until its largest residual falls below the best point outside them.
ISDF_PIVOT_CANDIDATES = 1024

# The most a composed force may move, in Ha/Bohr, when the Casida-level seeds
# its fold reads change by one ulp per element: 1e-9 of a 0.1 Ha/Bohr force.
# A fit adjoint formed from single solves of the Gram matrix (cond ~ 2e8)
# carries such a change to ~1e-12 on water/cc-pVDZ, whole fit and row fit
# alike; applying G^-1 twice to an (nk, nk) product would carry it to ~1e-8.
FIT_ADJOINT_ULP_RESPONSE_MAX = 1e-10

# How far, in Ha/Bohr and Ha, a composed force and its energy over ranks may
# sit from the same calculation serially on the same mean field. A rank split
# re-associates the reductions -- chi0(0) behind the static W, the tau and
# frequency sweeps, the Davidson's products -- which moves their results by a
# few ulp; the chain carries an ulp change of what reaches its fold to at most
# FIT_ADJOINT_ULP_RESPONSE_MAX (water/cc-pVDZ: 8e-13 to 1.5e-12 Ha/Bohr at 2
# and 3 ranks), and a total energy of ~100 Ha by up to a few hundred of its
# ulp: the non-equilibrium solvated chain at 2 ranks reaches 2e-12 Ha on some
# CPU/BLAS types while its forces still agree to 1e-12 Ha/Bohr.
# It assumes the factors themselves are not re-associated: the fit's
# three-centre sum is one block on the molecules gated here, and where a rank
# split cuts it, its last bits reach the force through the fit's Gram matrix
# (cond ~ 2e8) at ~1e-8, as a one-BLAS-thread repeat does (FIT_REALIZATION_
# FORCE_TOL).
RANK_SPLIT_FORCE_TOL = 1e-10
RANK_SPLIT_ENERGY_TOL = 5e-12

# How far a force may move between two mean fields each converged to
# SCF_DIFFERENTIABLE_GRAD_TOL (two SCF runs, or the SCF divided over ranks
# against the serial one). Their orbitals differ by at most ~that / gap,
# 4e-11 for gaps above 0.25 Ha; the factors D depend on the geometry alone and
# do not move; the force is linear in the orbital difference with
# coefficients the size of the one-electron derivative integrals, below
# 10 Ha/Bohr per unit density on these molecules: 4e-10, with headroom.
CONVERGED_SCF_FORCE_TOL = 1e-9

# How far a force may move between two realizations of the one ISDF fit
# (the replicated fit_M and the tiled row fit, or the fit with its
# arithmetic re-associated). Both solve the Gram matrix of cond ~ 2e8, so
# they agree in D only to cond(G) u ~ 3e-8 relative, in its near-null space;
# a force reads D through branches below 1 Ha/Bohr here, so it moves by at
# most ~3e-8 (water/cc-pVDZ: 1.5e-8 row fit against whole, 7.9e-9 under a
# one-BLAS-thread repeat). A different estimator -- the Gram matrix over the
# screened pairs alone -- moves it by 1e-3.
FIT_REALIZATION_FORCE_TOL = 1e-7
# The same for a total energy, in Ha. An energy reads D through the products
# the fit reproduces (Z = D D^T contracted with densities), which the Gram
# matrix's near-null space does not reach to first order: the two
# realizations' 3e-8 relative in D moves a ~100 Ha energy by ~1e-12 (water/
# cc-pVDZ: 9.1e-13 row fit against whole on a shape-skewed BLAS).
FIT_REALIZATION_ENERGY_TOL = 1e-10
# The same, relative to its norm, for D itself and for the fit branch
# contracted with RANDOM adjoints, both of which reach the Gram matrix's
# near-null space, where the two blockings agree only to cond(G) u ~ 3e-8 per
# solve; the branch applies the solve on both sides of G_bar: 6e-8, here
# with headroom for the denser grids' cond(G) (water/cc-pVDZ: D 2.4e-8, the
# branch 2.5e-8). A different estimator moves either by ~1e-3.
FIT_REALIZATION_REL_TOL = 1e-6
# The same, relative, for what reads D through the products the fit
# reproduces -- W(0), the quasiparticle and the BSE energies: second order in
# the near-null-space difference, plus their solvers' own convergence
# (W(0) 1.5e-13, the BSE roots 4.8e-11 on ethylene/cc-pVDZ).
FIT_REALIZATION_OBSERVABLE_REL_TOL = 1e-9

# How far a sum of well-conditioned terms (one sign or a few orders apart),
# re-associated over grid tiles, may move relative to its result: N u for
# N ~ 1e3 grid points, ~1e-13; 1e-12 with headroom (1e-14 measured on the
# collocation adjoint and X_mo^T X_bar).
REASSOCIATED_SUM_REL_TOL = 1e-12

# How many times the replicated fit's own reassociation response a different
# realization of the same fit may sit from it. The response is measured on the
# run: the replicated fit re-run with its three-centre blocks cut per shell and
# accumulated in reverse order, which moves D, the quasiparticle energies, W(0)
# and the BSE roots by what one reordering of an eps-level sum costs once the
# balanced Gram matrix (cond ~ 1e8) amplifies it. The row-distributed fit
# differs from the replicated one by several such reorderings at once (Gram
# tiles, a blocked Cholesky, per-tile contractions), so its distance is a few
# responses; ten covers that and still fails a defect, which moves the fit by
# whole digits.
FIT_REASSOCIATION_K = 10
# Floor on the measured reassociation response the distance is divided by: a
# grid on which reordering a sum happens to move a number by an ulp would
# otherwise turn a 1e-12 realization difference into a ratio of thousands.
# The row fit and the replicated fit differ by 1.3e-12 relative on the BSE root
# there; a defect moves the fit by whole digits.
FIT_REASSOCIATION_FLOOR = 2e-13

# How many times a measured repeat or reassociation response of a number that
# number may move when a comparison spans two SCF runs, two threaded pyscf K
# builds or a sum reduced in another order. pyscf's OpenMP GEMM (`lib.ddot`)
# adds its K-split partials in thread-arrival order, so at 16 threads no pyscf
# result repeats bit for bit, and a fixed tolerance gates one machine's BLAS
# rather than the method; the response is measured where the comparison runs
# (the serial force re-associated on one BLAS thread, or the spread of repeated
# evaluations on one mean field). Three puts the BSE@GW excitation force's gate
# at 5.4e-8 Ha/Bohr on water/cc-pVDZ, where that response is 1.8e-8.
COMPOSED_GRAD_K = 3

# How far a Casida vector may sit from <X|X> - <Y|Y> = 1 before a consumer
# refuses it. Loose enough for a Davidson root at conv_tol 1e-5, tight enough
# that pySCF's 1/2 can never pass: that factor of two is invisible in every
# excitation energy and squared in every oscillator strength.
CASIDA_NORM_TOL = 1e-4

# GiB of the per-block intermediates of the static second-order GW kernel on the
# GPU (`linear_response.static_second_order_kernel_df`, layout.device 'gpu'): every
# block over virtuals is capped where its intermediates reach this, beside the
# pair-sized accumulators and the DF factors, which it does not count. It moves
# the memory and the GEMM shapes only, never a number beyond the summation order.
BSE2_GPU_BLOCK_GB = 16.0

# Closest a classical polarizable site may sit to a QM nucleus, in Bohr. The
# exact folding of W onto the QM region holds only where the two subsystems'
# orbitals do not overlap (Li, D'Avino, Duchemin, Beljonne and Blase, Phys.
# Rev. B 97, 035108 (2018), Sec. II C), and nothing damps the field integral
# between a site and the QM charge: a site the density reaches answers a field
# the induced-dipole model has no physics for and drives v + vtilde indefinite.
# Two heavy atoms in van der Waals contact are about 3.4 Angstrom apart, which
# is the closest an MM centre comes to a QM one in any site list the model
# describes.
MIN_SITE_TO_QM_DISTANCE = 3.4 / BOHR_TO_ANGSTROM

# Uniform field strength in a.u. for the finite-field dipole derivative that
# gives a molecule's polarizability. Central in the field, so the leading error
# is the cubic hyperpolarizability term; 1e-3 keeps that far below the 10 %
# spread between classical site models calibrated against it (Li et al., J.
# Phys. Chem. Lett. 7, 2814 (2016)) and far above the dipole's SCF noise.
POLARIZABILITY_FIELD = 1e-3

# SCF convergence for a calibration polarizability. The finite-field dipole
# derivative divides by 2e-3 a.u., so a dipole converged to 1e-9 already puts
# 1e-6 Bohr^3 of noise on alpha; the same tolerance is held for the analytic
# response so that the two levels of theory differ by their kernel and by
# nothing else.
POLARIZABILITY_SCF_TOL = 1e-12

# Density-direction step for the reaction field's cross term in a correlated
# gradient (src/environments/pcm_derivatives.py). The solvation energy is quadratic in
# the density it is built from, so the central difference this scales carries
# no truncation error and the value is a conditioning choice only (measured
# step-independent to 3e-15 from 1e-1 down to 1e-3).
PCM_CROSS_TERM_STEP = 1e-2

# Contour deformation of the GW self-energy
# (src/SingleReference/GW/contour_deformation.py). A pole of G at
# |omega - eps_q| below RESIDUE_ON_CONTOUR_TOL counts as on the contour.
# QP_POLE_OFFSET is how far toward the chemical potential from its orbital
# energy a state's start point lies, where the pole condition and the
# residue backend's frequency margin are read before any root is known
# (`qp_equation.qp_start`). The integral term takes its singular part in
# closed form (`cd_integral_weights`), so Sigma is continuous through every
# orbital energy and the root search needs no distance from them.
RESIDUE_ON_CONTOUR_TOL = 1e-10
QP_POLE_OFFSET = 1e-3
# Margin (Hartree) past the residue frequencies of the root search's start that the
# tau grid must carry for the Laplace residue backend to be chosen: the root
# moves by the quasiparticle correction, a few tenths of an eV to 2 eV.
RESIDUE_FREQ_MARGIN = 0.1
# Gauss-Legendre points on the imaginary-frequency integral of the dRPA
# correlation energy in the space-time route; converged to 1e-8 Ha at 40.
RPA_ENERGY_NFREQ = 40
# Minimax points on the same integral where the grid is minimax
# (`rpa_energy.rpa_correlation_energy_imaginary_axis`): the GreenX tables
# stop at 34, and 20 minimax points already match the Casida trace to 1e-6 Ha.
RPA_ENERGY_NFREQ_MINIMAX = 20
# Gauss-Legendre points on the imaginary-frequency half of a contour
# deformation, for a quasiparticle set with a state on the quadrature routes.
# The grid is never resized: the Lorentzian a pole of G puts at nu = 0 is
# integrated in closed form.
CD_NFREQ = 64
# Contour-deformation points for a quasiparticle set the pole model carries
# whole (every state on the sum-over-poles route or a frozen scissor): that
# Sigma is analytic in omega, so the grid only feeds the fit. Against 512
# points (formaldehyde, acrolein and DMABN, gas and toluene, at
# LRC-wPBEh/cc-pVDZ; ethylene HF with 24 poles; admitted window): from 32
# points up every S1 and T1 is within 0.034 meV and the frontier
# quasiparticle within 0.009 meV; at 24, acrolein T1 is 0.12 meV off. The
# deepest explicit state (the occupied scissor probe) converges slower, 44 meV
# off at 32 and 15 meV at 64.
CD_NFREQ_SOP = 32
# Imaginary-time points behind the contour-deformation grid. The cosine
# transform onto the imaginary-frequency quadrature would be converged at 18;
# a residue asks the same grid for the cosh transform at a real frequency w',
# which reaches down to gap - w' and needs the wider range these points buy.
CD_NTAU = 24

# Root tolerance (Ha) and step cap of the bracket-safeguarded refinement of a
# bracketed quasiparticle root with a closed-form slope, on every route of the
# one root finder (`Solvers.qp_equation.find_qp_root`). The root is
# converged far tighter than an energy needs because the gradient chain
# differentiates the equation at that root: a residual of 1e-6 leaves Z and
# every adjoint that multiplies it off by the same relative amount.
QP_ROOT_TOL = 1e-11
QP_ROOT_MAX_ITER = 100

# Relative cutoff on the eigenvalues of S = C_ov C_ov^T when the auxiliary-boson
# (AB-G0W0) basis is built (src/SingleReference/GW/auxiliary_bosons.py). The
# auxiliary basis is rank-deficient whenever naux exceeds the rank of the
# particle-hole space, and the small eigenvalues are noise that S^{-1/2} would
# amplify.
AB_RCOND = 1e-10

# Below this fraction of the lowest auxiliary pole, a denominator of the
# sum-over-poles self-energy (src/SingleReference/GW/sum_over_poles.py) is
# resonant rather than compressible and the value is not to be believed.
SOP_CLEARANCE_MIN = 0.05
# Least-squares cutoff of the auxiliary-pole fit. F is a Cauchy-like matrix and
# is ill-conditioned by construction once the poles crowd; the cutoff is what
# keeps the amplitudes of a near-degenerate pair finite.
SOP_FIT_RCOND = 1e-12
# Relative distance below which the vector fit's poles are merged into one
# (`sum_over_poles.merge_poles`), before every relocation pass and after the
# last. Zeros of the fit's weight that fall below the particle-hole gap are
# clipped onto it, and a complex pair keeps its real part, so poles pile onto
# one position and the pole basis F gets duplicate columns (cond ~1e16 on
# water/cc-pVDZ at CD_NFREQ_SOP points): the least squares is rank-deficient,
# the next relocation is decided by rounding, and a one-ulp change of W_c can
# move a pole by 43%. Merged, F has cond <= 1.4e6, but the relocation itself
# stays sensitive: its first pass solves a weight least squares of cond 1e11
# to 6e12 on the log-spaced start, so W_c 1e-12 apart (relative) gives poles
# 1e-5 to 1e-2 apart after the five passes and quasiparticle energies 2.5e-10
# Ha apart (water/cc-pVDZ, PBE0, the row fit against the whole fit). Frozen
# poles make the surface one function of W_c; two realizations of it agree to
# that floor, and to ~1e-12 on shared poles.
# Two poles a relative delta apart have kernel columns a relative delta apart,
# so the data cannot tell them apart below ~delta; one pole at their mean
# u = Om^2 changes the model by O(delta^2) of their amplitude, 1e-6 at 1e-3,
# below the 32-point model's own error. At 32 points S1 and T1 sit within
# 0.006 meV of 512 (formaldehyde, acrolein; LRC-wPBEh/cc-pVDZ, admitted
# window); without the merge formaldehyde is 3.1 and 16.9 meV off, a branch of
# the fit. The merged set keeps fewer poles (8-12 of 12) and is not refilled
# to M: thioformaldehyde's HOMO-1 quasiparticle sits 0.038 meV from the
# contour at 64 points.
SOP_POLE_MERGE_TOL = 1e-3
# Factor by which a group's common-pole fit loosens the merge tolerance while
# its pole basis is worse conditioned than its log-spaced start's
# (`group_poles`). Poles a few percent apart are not resolved on the
# imaginary-frequency grid: the union of acetaldehyde's pair's own fits has a
# condition number of 4.6e17, where the fit's pseudoinverse truncates by
# round-off and the force misses its finite difference by 1e-7.
SOP_GROUP_MERGE_STEP = 1.25

# Auxiliary poles by default, set by the gradient rather than the energy: the
# energy is converged at 8 and the derivative needs 12.
SOP_N_POLES = 12
# Largest pole strength below which an orbital's freshly fitted pole model is
# taken to have lost its quasiparticle, and the orbital's poles are frozen on
# the log-spaced start instead (no relocation; `QuasiparticleSet.
# freeze_qp_branch`, flagged 'sop_qp_root_refit'). The vector fit places its
# poles where W_c's data cannot pin them, and a set that misses the region of
# a valence orbital's quasiparticle leaves only satellites of the pole comb
# (acetaldehyde/cc-pVDZ, PBE0: largest Z 0.008 at -0.852 Ha, the root of Z
# 0.87 at -0.489 Ha on the log-spaced poles). Far below QP_WINDOW_Z_MIN, which
# demotes an orbital whose quasiparticle is weak: a weak one is physics, a
# model with none at all is the fit. The same bound tells a satellite from a
# weak quasiparticle on a branch a walk pinned (`qp_equation.find_qp_root`):
# a pinned root at or below it is left for a quasiparticle beside it.
SOP_QP_REFIT_Z_MIN = 0.1
# Fit the auxiliary poles on every n-th orbital column. They are common to all
# orbitals, so a subset places them, and the least squares is dense and cubic
# in the columns kept.
SOP_FIT_STRIDE = 8

# Smallest pole strength Z a valence-window orbital must have to keep an
# explicitly solved quasiparticle energy on the BSE diagonal
# (src/SingleReference/GW/qp_states.py). A root below it carries less than half
# the spectral weight of the state, so what was solved is a satellite rather
# than the quasiparticle, and the orbital is better served by the frozen
# scissor.
QP_WINDOW_Z_MIN = 0.5

# Root tolerance (Ha) of `GW.quasi_boson.QPqb.quasiparticle_root`, the dense
# route's largest-weight root of w = eps_p + Sigma_pp(w): the bracket width it
# is refined to, and the budget of couplings it may drop before bracketing. By
# Weyl's inequality, removing couplings of total norm sqrt(sum W^2) from the
# arrowhead supermatrix moves every root by at most that norm, so dropping the
# weakest poles while the norm stays below this moves the answer by no more
# than the solve itself resolves. What goes is the symmetry-forbidden poles,
# |W| ~ 1e-17, whose roots sit closer to their pole than w can resolve. The
# same 1e-12 as `QPqb.solve_diag`'s followed root, so both rules converge alike.
QB_QP_ROOT_TOL = 1e-12

# Bytes of one (intervals x poles) block of `Solvers.qp_equation.end_value_bounds`,
# the pruning pass of the largest-weight root search: an orbital can hold
# hundreds of thousands of poles, so a block is a few rows of them.
QB_QP_END_BLOCK_BYTES = 64 << 20

# The bare Laplace quadrature error a residue frequency must be carried to
# before the cosh transform of proj(tau) may stand in for an explicit chi0(w')
# (src/SingleReference/GW/real_screening.py::LaplaceRealScreening). It gates a
# representation, not an iteration: the transform is exact only while every
# pair energy d -/+ w' still lies inside the grid's fitted 1/y range, and past
# that the residue is not inaccurate but meaningless.
LAPLACE_SCREENING_TOL = 1e-8

# Upfolded BSE: dense diagonalization below this Hamiltonian dimension
# (src/SingleReference/BSE/bse_upfolded.py).
UPFOLDED_BSE_DENSE_LIMIT = 4000

# BSE Casida solver: dense below this occupied-virtual pair count, the
# matrix-free ISDF/DF Davidson above (12000 pairs is ~1.2 GB per block).
# `solve_bse`'s solver='auto' compares BSE_DENSE_MAX_GB against
# 2 * n_ov**2 * 8 bytes, the dense route's own (A, B) storage; TDA is not
# exempt, since the dense route builds B whether or not `tda` is set and only
# the eigensolver drops it. BSE_DENSE_MAX_GB is the memory form
# of BSE_DENSE_MAX_NOV so the two spellings of the boundary cannot drift apart.
BSE_DENSE_MAX_NOV = 12000
BSE_DENSE_MAX_GB = 2 * BSE_DENSE_MAX_NOV**2 * 8 / BYTES_PER_GB

# Working-set cap for one block of AO derivative integrals (grad mu nu|lam sig)
# in the analytic gradient assembly (src/gradients/grad_engine.py); memory
# only, the flop count is unchanged.
DERIV_BLOCK_BYTES = 2 << 30

# Ha. The static <p|Sigma_x - v_xc|p> shift vanishes on a Hartree-Fock
# reference, where v_xc is Sigma_x, but only analytically: evaluated there it
# is round-off, while a Kohn-Sham reference carries tenths of a Hartree. A
# gradient route that cannot differentiate the shift must therefore ask
# whether one is present by magnitude and not by nonzeroness, a shift this
# size having no force.
XC_SHIFT_GRADIENT_TOL = 1e-10

# Ha/Bohr. Two evaluations of one ISDF gradient agree to this and no better:
# a quasiparticle root re-solved from a frozen seed lands one ulp (1e-16 Ha) from the
# unseeded root, and the interpolative fit's conditioning turns that into
# 4e-9 Ha/Bohr on water. A gate that asks for bitwise equality of two such
# gradients is asking for a property the arithmetic does not have.
ISDF_GRADIENT_FLOOR = 1e-8
# Ha/Bohr. A force against the finite difference of its own energy on
# formaldehyde/cc-pVDZ at the default and G1 counts, on the BSE-selected radii
# of the shipped table: measured 1.2e-8 to 2.9e-8, where the radii of the table
# before gave below ISDF_GRADIENT_FLOOR. Read only by the tests that measure it
# (test_one_fit_forces_follow_their_energy, test_mean_field_force_tiles); every
# other gate stays at the floor.
ISDF_ROW_FORCE_ENERGY_TOL = 4e-8

# Nuclear finite-difference step (Bohr) for the gradient/derivative-coupling
# layer: the finite-difference gradient of a surface and the derivative
# couplings by eigenvector overlap.
NUCLEAR_FD_STEP = 1e-3
# Steps (Bohr) of the spin-orbit operator's own nuclear derivative at a fixed density
# (properties.spin_orbit.richardson_operator_derivative), inside the complete derivative
# of a GW-BSE element (properties.spin_vibronic, direct='complete') and the remainder D
# of an ADC(2) one (properties.adc2_spin_vibronic): Richardson over (h, 2h), each term
# on its own step. (One central step of 1e-3 Bohr of the whole operator, which ADC(2)
# took before, sits in the X2C noise: 3e-3 relative on twisted formaldehyde, and up to
# 3e-2 of the Herzberg-Teller dV/dQ on TPA-Ph2CN.) The two-electron mean-field term and the Breit-Pauli and Koseki
# one-electron terms are integrals: on twisted formaldehyde/cc-pVDZ their Richardson
# derivative scatters by 2e-9 relative at h = 5e-3 to 1e-2 Bohr, with an O(h^4) error
# of 3e-8 at 2e-2. The X2C one-electron term carries its decoupling's ~1e-12 Ha per
# element, which a difference divides by h: 1.4e-6 / h relative there (3.5e-5 at
# 4e-2), so it takes the longer step, where the O(h^4) error is 5e-7.
SOC_OPERATOR_RICHARDSON_STEP = 1e-2
# How far (Hartree) a rebuilt spectrum's roots may lie from those a held minimum
# records before its spin-orbit derivatives are redone on it
# (photophysics.method_stages, redo_soc_derivatives): the same geometry and
# settings reconverge to the roots' tolerance, far inside this; a larger
# difference is another spectrum and refuses.
SOC_REDO_ROOT_TOL = 1e-7
SOC_OPERATOR_RICHARDSON_STEP_X2C = 4e-2
# The relative scatter of each term's Richardson difference at those steps, measured
# there and recorded with every derivative that used them.
SOC_OPERATOR_RICHARDSON_FLOOR = 2e-9
SOC_OPERATOR_RICHARDSON_FLOOR_X2C = 3e-5
#: The noise of one spin-orbit matrix element (Hartree) of each one-electron
#: operator: X2C's decoupling leaves ~1e-12 per element (properties.
#: adc2_spin_vibronic), Breit-Pauli is analytic. A finite-difference slope of a
#: Condon element within VIB_SOC_NOISE_FACTOR of its operator's floor is noise
#: (photophysics.method_stages, the vib stage's 'vib_derivative_noise').
VIB_SOC_ELEMENT_NOISE = {'x2c': 1e-12, 'breit-pauli': 1e-15}
VIB_SOC_NOISE_FACTOR = 100.0
#: The Richardson error estimate of the vib stage's dominant |dV/dq| (from dq
#: and dq/2) above which that slope is flagged, relative.
VIB_DQ_RICHARDSON_MAX = 1e-2

# Convergence of the orbital-response (Z-vector) equation of every relaxed
# density and every force (src/Base/pyscf/cphf.py; the multipliers'
# antisym(Y_E + Y[fold(Lambda)]) = 0 of src/gradients/multipliers.py too):
# lgmres runs to an absolute residual of this times max(1, |rhs|).
ORBITAL_MULTIPLIER_TOL = 1e-11

# Iteration ceiling of that lgmres solve (`ScfNumerics.multiplier_max_iter`).
# Reaching it is a numerical event: the last iterate is returned, warned about
# and flagged 'orbital_response_not_converged'.
ORBITAL_MULTIPLIER_MAX_ITER = 3000

# Two orbital energies closer than this make a degenerate pair, whose rotation
# the equation cannot determine. The pair is projected out of the solve; its
# right-hand side must vanish by symmetry and is asserted to.
ORBITAL_MULTIPLIER_DEGENERACY_TOL = 1e-8

# Two orbital energies closer than this are one degenerate pair to a derivative
# coupling between excited states (`orbital_coupling.coupling_degenerate_pairs`):
# both of its terms hold the pair's rotation at zero, the interstate element's
# multiplier solve and the configuration term alike, since a canonical rotation
# there divides numerical noise by numerical noise. Above the splitting the XC
# grid gives a symmetry-degenerate pair (up to about 2e-6 Ha on s-triazine and
# benzene, PBE0, cc-pVDZ and aug-cc-pVDZ, grid level 4) and below the closest
# gap between orbitals of different energy measured there (about 1e-5 Ha).
COUPLING_DEGENERACY_TOL = 1e-5

# Acceptance threshold on the converged residual, relative to max(1, |rhs|).
# It guards against a silently wrong Lagrangian: an lgmres that stagnates
# short of `ORBITAL_MULTIPLIER_TOL` still returns info=0.
ORBITAL_MULTIPLIER_RESIDUAL_TOL = 1e-7

# A multiplier solve whose true residual is below ORBITAL_MULTIPLIER_RESIDUAL_TOL
# ends at the first lgmres outer cycle that lowers it by less than this ratio:
# the matvec's round-off floor lies above ORBITAL_MULTIPLIER_TOL, and lgmres
# would restart there to its iteration ceiling. Measured on DMABN
# aug-cc-pVDZ, LRC-wPBEh, density-fitted, the gas-phase kernel on a toluene
# mean field (overlap eigenvalues down to 1.4e-6): true residual 4.3e-11,
# 1.9e-11, 1.8e-11, 1.4e-11 after outer cycles 2, 3, 5 and 10 against a
# tolerance of 1e-11, with 7 s per matvec on four ranks; a solve that reaches
# its tolerance is unchanged to the bit.
ORBITAL_MULTIPLIER_STALL_RATIO = 0.1

# BSE Casida solver on the gradient chain: the ISDF Davidson's root count and
# residual tolerance. Tighter than the solver's own default because
# Hellmann-Feynman reads the eigenvectors and their convergence lands in the
# force directly.
BSE_DAVIDSON_NROOTS = 5
BSE_DAVIDSON_CONV_TOL = 1e-8
# Residual |r| a root the force reads needs, where the Davidson stopped above
# BSE_DAVIDSON_CONV_TOL: its eigenvector error is |r| over the gap to the
# roots outside the trial space, and the force moves by it at first order.
# On C1 ethylene/cc-pVDZ (SOP chain, 5 roots spanning 0.073 Ha) the S1 force
# moves by 7e-3 |r| Ha/Bohr down to the fit's floor, 3e-9 at |r| = 1e-7; a
# spectrum ten times denser keeps 1e-7 under ISDF_GRADIENT_FLOOR.
BSE_FORCE_RESIDUAL_TOL = 1e-7
# A Casida eigenvector's sign is fixed by its largest |X| element, positive;
# elements within this relative distance of the largest are a tie, broken by
# the lowest index, so that a symmetry-equal pair whose magnitudes differ only
# by rounding does not decide the sign by its last bits.
CASIDA_PHASE_TIE_TOL = 1e-8

# Coulomb-metric fit error at which an ISDF atomic grid has stopped being a
# coarse grid and become a failed fit; see `separable_ri.optimize_atomic_radii`.
ISDF_FIT_ERROR_FAILED = 1.0

# Working-set cap for one block of the three-centre integral (mu nu|P) when the
# ISDF fit gathers its test-set pairs; memory only, the integrals are unchanged.
THREE_CENTER_BLOCK_BYTES = 2 << 30

# Auxiliary functions per tile of the fitted Fock skeleton
# (`gradients.skeleton_tiles`): tile t of consecutive auxiliary shells is rank
# t % size's, and its (mu nu|P) and derivative integrals are made, contracted
# and dropped in slabs of the first AO index under THREE_CENTER_BLOCK_BYTES.
# Fixed by the basis, never by the rank count, so each tile's contribution is
# the same bits whoever computes it. A tile of the exchange's
# L = (mu nu|P) C_occ holds nao * nocc * SKELETON_AUX_TILE doubles, and the
# auxiliary set splits into naux / SKELETON_AUX_TILE tiles, several a rank on
# a large system.
SKELETON_AUX_TILE = 32

# AO functions per tile of the four-centre exchange skeleton's derivative pass
# (`gradients.skeleton_tiles.exchange_skeleton_tiled`): runs of consecutive
# shells, tile t rank t % size's, so each rank's rows interleave every part of
# the molecule (a screened row's cost differs between atoms by far more than
# its AO count says), and the tiles' (natm, 3) addends are added in tile order.
# Fixed by the basis, never by the rank count: the same bits at every rank
# count. At nao 1300 this is some 160 tiles.
SKELETON_EXCHANGE_TILE = 8

# Occupied orbitals per column block of the fitted exchange skeleton's metric
# solve (`gradients.skeleton_tiles.FittedFockSkeleton`): Kt = V^-1 L and
# At = Kt g are taken one block of whole occupied orbitals at a time, a rank's
# blocks one contiguous run, and the blocks' (naux, naux) terms of
# <g Kt^P, Kt^Q> add in block order. Fixed by nocc, never by the rank count, so
# every block is the same call shapes and bits on whichever rank holds it. A
# rank holds one (naux, naux) term per block it owns until the sum passes it.
SKELETON_EXCHANGE_OCC_BLOCK = 4

# Points per tile of the xc skeleton's Becke-grid sum (`gradients.skeleton_tiles`,
# `xc_grid_skeleton`): tile t of the mean field's own sorted grid is rank
# t % size's, a multiple of pyscf's 56-point screening block. Fixed by the
# grid, never by the rank count or the free memory, so each tile's addend is
# the same bits whoever computes it. One tile holds the AO values to second
# order, 10 * nao * XC_SKELETON_TILE doubles.
XC_SKELETON_TILE = 1008

# Points per tile of the moving-grid exchange-correlation jets
# (`gradients.xc_grid_jets`): each tile holds (points, nao, D, D) doubles,
# D = 3 natm, so the tile shrinks below this to stay inside
# DENSE_HESSIAN_MAX_GB.
XC_JET_POINT_TILE = 2000

# Memory a dense analytic Hessian (`DenseRPASurface.hessian`) may take before
# it is refused: it holds the four-index first-derivative integrals of every
# atom (3 natm nao^4 doubles) beside a few four-index temporaries.
DENSE_HESSIAN_MAX_GB = 16.0

# Geometries whose rebuilt environment a gradient chain retains. The reuse is
# within one geometry (an energy and a gradient ask for the reaction field
# several times at the point they are evaluated at); there is none across
# geometries, since a finite-difference sweep or a relaxation visits each one
# once.
ENVIRONMENT_CACHE_SIZE = 2

# Orbital-gradient ceiling max |F_ia| for a trustworthy gradient Lagrangian,
# which assumes the occupied-virtual Fock block vanishes, and for a state
# model's relaxed density and Hellmann-Feynman force (STATE_MODEL_SCF_GRAD_TOL
# is this ceiling under its callers' name). Symmetry hides a violation: a
# symmetric molecule looks converged and is wrong in the fourth digit of the
# force.
SCF_GRAD_TOL = 1e-9

# The floor stop of the solvation loop's SCF (`scf_convergence.
# GradientFloorStop`, installed by `state_models.HFState`). The orbital
# gradient of a large mean field built on a fitted exchange and a quadrature
# grid can stall at a floor of a few SCF_GRAD_TOL, where the loop would spend
# the rest of its cycle cap without lowering it. The SCF is accepted there
# (and flagged 'scf_grad_floor') when its last SCF_GRAD_FLOOR_CYCLES cycles
# all have |g| below SCF_GRAD_FLOOR_FACTOR x conv_tol_grad and |dE| below
# SCF_GRAD_FLOOR_FACTOR x conv_tol, and the smallest |g| among them is not
# below SCF_GRAD_FLOOR_DROP x the smallest |g| before them: a converging loop
# lowers |g| by far more than that in a few cycles. The residual gradient
# enters a force and its orbital response linearly, so a factor of ten on
# SCF_GRAD_TOL stays below what a walk resolves.
SCF_GRAD_FLOOR_FACTOR = 10.0
SCF_GRAD_FLOOR_CYCLES = 5
SCF_GRAD_FLOOR_DROP = 0.8

# What a mean field is converged to when only an energy is taken from it. An
# energy test at 1e-14 is at or below the noise floor of an
# exchange-correlation quadrature grid, so a Kohn-Sham reference spends its
# cycles chasing grid noise -- several times the cycles this pair takes, for
# the same excitation energy. Hartree-Fock carries no grid and does not care
# either way.
SCF_ENERGY_CONV_TOL = 1e-10
SCF_ENERGY_GRAD_TOL = 1e-7

# Orbital-gradient norms |g| = ||2 F_vo||_F at which an SCF's record notes the
# first cycle below: the energy-only threshold, the force path's, and two
# decades between.
SCF_HISTORY_GRAD_MARKS = (1e-7, 1e-9, 1e-11)

# Bohr. Largest atomic displacement over which an SCF along a walk starts
# from the previous geometry's converged density rather than the atomic
# guess: optimizer steps and finite-difference displacements are below the
# optimizer's trust ceiling of 0.5 Bohr; a reoriented copy of the molecule is
# not, and starts afresh.
SCF_WARM_START_MAX_SHIFT = 0.5

# The second-order finish of an SCF (`scf_convergence.newton_finished`):
# pyscf's DIIS loop is run to an orbital gradient of SCF_NEWTON_FINISH_FROM
# with the energy-only conv_tol (SCF_ENERGY_CONV_TOL), then exact Newton steps on the orbital
# Hessian take it to the mean field's own conv_tol_grad. Each step solves
# H x = -g by preconditioned conjugate gradients to a residual of
# SCF_NEWTON_RESIDUAL_FRACTION x conv_tol_grad (the next gradient is that
# residual plus O(|x|^2), so one step from 1e-7 reaches a 1e-11 target),
# with at most SCF_NEWTON_MAX_HOPS Hessian products (one response Fock build
# each) per step and SCF_NEWTON_MAX_STEPS steps.
SCF_NEWTON_FINISH_FROM = SCF_ENERGY_GRAD_TOL
SCF_NEWTON_RESIDUAL_FRACTION = 0.1
SCF_NEWTON_MAX_HOPS = 40
SCF_NEWTON_MAX_STEPS = 4
# Ha. Smallest |2 (F_aa - F_ii)| the Newton solve's diagonal preconditioner
# divides by: a near-degenerate pair across the gap is not divided by zero.
SCF_NEWTON_PRECOND_FLOOR = 1e-2

# What a mean field is converged to when it will be differentiated. The
# Lagrangian assumes the occupied-virtual Fock block vanishes, so a loose SCF
# biases the force rather than degrading it gracefully: the force moves by
# |dF| <= 1.2 |g| (|g| = ||2 F_vo||_F; S1 forces of formaldehyde, ethylene
# and acetaldehyde/cc-pVDZ at HF, PBE0 and LRC-wPBEh on ISDF-K), so the
# orbital gradient is what this pair converges. The energy test is made
# non-binding: an energy at |g| is converged to O(|g|^2 / gap), and one ulp
# of a total energy is 2.2e-16 |E|, so |dE| < 1e-14 is met above ~50 Ha only
# by a cycle that repeats the density bit for bit, which on a large system
# need never happen. At 1e-10 the forces sit within 5e-11 Ha/Bohr of the
# 1e-14 runs', their own reproducibility floor between two SCF runs.
SCF_DIFFERENTIABLE_CONV_TOL = SCF_ENERGY_CONV_TOL
SCF_DIFFERENTIABLE_GRAD_TOL = 1e-11
# The energy test of a reference mean field held to the last bits a total
# energy has (one ulp is 2.2e-16 |E|): what the dense reference surfaces and
# the gates that compare against them converge, with SCF_DIFFERENTIABLE_GRAD_TOL
# on the orbital gradient.
SCF_TIGHT_CONV_TOL = 1e-14

# Overlap-based root following, <Psi(prev)|Psi(now)> from `properties.
# nonadiabatic.follow_state`. Below ROOT_FOLLOW_WEIGHT_MIN the state being
# followed has no counterpart in the displaced manifold: it left the solved
# window, or nroots is too small to hold it. ROOT_FOLLOW_MARGIN_MIN is the gap
# between the best overlap and the runner-up; a small margin is not a small
# weight, since two roots that have mixed share the reference character and
# both overlaps are moderate.
ROOT_FOLLOW_WEIGHT_MIN = 0.5
ROOT_FOLLOW_MARGIN_MIN = 0.2
# The same gap where the anchor decides (`track='anchor'`): the best overlap
# with the state the walk started on minus the runner-up's.
ROOT_ANCHOR_MARGIN_MIN = 0.2

# What an orbital with no explicitly solved quasiparticle energy carries on the
# BSE diagonal: its mean-field eigenvalue, or that eigenvalue plus the frozen
# shift `GW.qp_states.calibrate_scissor` reads off the explicit roots at the
# reference geometry.
OUTSIDE_TREATMENTS = ('scissor', 'mean-field')

# The adaptive explicit set (`GW.qp_selection`): an analytic-continuation GW at
# the reference geometry selects which admitted orbitals are solved, and the
# rest of the window borrows a solved orbital's shift. Its first-order error
# in each target excitation, B = sum_p |n_p| (|delta_p| + u_p), is held below
# this many meV per target state, well under the ISDF grid's own error.
ADAPTIVE_QP_TOL_MEV = 1.0
# The fraction of that budget the selection aims for before the explicit roots
# exist, so that the check on the production eigenvectors rarely has to add a
# state (each addition costs a second Casida at the reference geometry).
ADAPTIVE_SELECT_MARGIN = 0.5
# Largest residual AC minus explicit shift on the frontier pair, eV, above
# which the continuation is unfit to select and the whole window is solved.
ADAPTIVE_AC_CALIBRATION_MAX_EV = 0.1
# Largest |AC shift| the continuation is trusted to judge, eV; beyond it the
# state is solved explicitly. Explicit shifts seen on HF and range-separated
# references stay below 1.6 eV.
ADAPTIVE_AC_SHIFT_MAX_EV = 3.0
# Roots within this many eV of a target, on the selection spectrum, become
# targets too: along a walk they can mix with or swap onto the followed state.
ADAPTIVE_ROOT_MIX_EV = 0.1
# Largest |delta_p| + u_p of a hole, eV, whatever its weight in the targets: a
# hole further from its own root than this is solved. A single excitation has
# sum_p |n_p| ~ 2, so every root, targeted or not, then sits within twice this
# of its whole-window energy, i.e. within ADAPTIVE_ROOT_MIX_EV: a root too far
# from a target at R0 to be one cannot be pushed onto it by the scissors.
ADAPTIVE_HOLE_MAX_EV = 0.5 * ADAPTIVE_ROOT_MIX_EV
# Rounds of additions after the reference-geometry check on the production
# eigenvectors before the whole window is solved instead.
ADAPTIVE_MAX_ROUNDS = 2

# Single-pole energy Omega_p (eV) of a solvent's electronic response. Duchemin,
# Amblard and Blase, J. Chem. Theory Comput. 20, 9072 (2024) write
# eps_opt(w)^-1 = 1 + (eps_inf^-1 - 1) f(w; Omega_p) and show that the spatial
# and frequency degrees of freedom of the reaction field then decouple, so
# v_reac(w) = v_reac(0) f(w; Omega_p); on the imaginary axis f continues to
# g(iu) = Omega_p^2 / (u^2 + Omega_p^2), a scalar that damps vtilde above the
# solvent's own plasmon.
#
# 'fit' is a fit to the measured visible-UV response, 'f_sum' the value that
# makes the model's high-frequency tail match the f-sum rule -omega_p^2/u^2
# with omega_p = sqrt(4 pi n_e) the valence plasma frequency, Omega_p =
# omega_p / sqrt(1 - 1/eps_inf).
SOLVENT_PLASMON_EV = {
    'water':            {'fit': 21.0, 'f_sum': 32.5},
    'toluene':          {'fit': None, 'f_sum': 26.6},
    'carbon disulfide': {'fit': None, 'f_sum': 29.0},
    'dichloromethane':  {'fit': None, 'f_sum': 32.8},
}

# ---------------------------------------------------------------------------
# src/properties/: everything computed from a potential-energy surface
# ---------------------------------------------------------------------------

# Reciprocal centimetres per Hartree, for a vibrational frequency.
HARTREE_TO_CM = 219474.6313702          # CODATA 2014
# Electron masses per unified atomic mass unit: a chemist's mass into the
# atomic units a Hessian is expressed in.
AMU_TO_ME = 1822.888486209               # CODATA 2018

# Boltzmann constant in Hartree per Kelvin: k_B T of a rate expression, in the
# same energy unit as every gap and reorganization energy it is compared with.
BOLTZMANN_HARTREE_PER_KELVIN = 3.166811563e-6
# The atomic unit of time in seconds; a rate in inverse atomic time becomes s^-1
# by dividing by it.
ATOMIC_TIME_SECONDS = 2.4188843265857e-17
# The speed of light in atomic units, 1/alpha. It enters spontaneous emission
# as c^-3, so a rate is cubic in this number and quoting it to three digits is
# a 0.1% error in every radiative lifetime.
SPEED_OF_LIGHT_AU = 137.035999177        # CODATA 2022

# hc in Hartree nm: a photon of E Hartree has the vacuum wavelength
# HARTREE_WAVELENGTH_NM / E nm (lambda = 2 pi c / E in Bohr).
HARTREE_WAVELENGTH_NM = 2.0 * math.pi * SPEED_OF_LIGHT_AU * BOHR_TO_ANGSTROM / 10.0
# Avogadro's number, exact in the 2019 SI.
AVOGADRO = 6.02214076e23
# A molar absorption coefficient in M^-1 cm^-1 per absorption cross section in
# Bohr^2: eps = sigma N_A / (1000 cm^3 L^-1 ln 10), the decadic convention of
# a measured spectrum.
MOLAR_ABSORPTION_PER_BOHR2 = ((BOHR_TO_ANGSTROM * 1e-8) ** 2 * AVOGADRO
                              / (1000.0 * math.log(10.0)))
# Grid points per standard deviation of the narrowest band in a Förster
# overlap integral (`photophysics.forster`): by default, and the fewest a
# supplied grid may have. The overlap interpolates the convolution of two
# bands, at least as wide as either, by a cubic spline between grid points;
# for a Gaussian of width sigma its error is about (5/384) 3 (h/sigma)^4 of
# the peak: 2e-7 at 20 points, 1e-5 at 8.
FORSTER_POINTS_PER_WIDTH = 20
FORSTER_MIN_POINTS_PER_WIDTH = 8
# A photon-energy grid built from a vibronic model's cumulants
# (`band_shape.vibronic_band_grid`) reaches BAND_GRID_WIDTHS standard
# deviations (plus the Lorentzian FWHM) beyond each band's mean and resolves the
# narrowest width by BAND_GRID_POINTS_PER_WIDTH points. A rate integral reaches
# RATE_BAND_GRID_WIDTHS: its E^3 (radiative) or overlap weight puts weight in a
# tail that BAND_GRID_WIDTHS leaves short by a few 1e-7 of the rate.
BAND_GRID_WIDTHS = 8.0
BAND_GRID_POINTS_PER_WIDTH = 20
RATE_BAND_GRID_WIDTHS = 12.0
# FWHM of a Gaussian per standard deviation, 2 sqrt(2 ln 2).
GAUSSIAN_FWHM_PER_SIGMA = math.sqrt(8.0 * math.log(2.0))
# Exponent F below which a Franck-Condon density e^F times its bell integral is
# zero in double precision: ln of the smallest normal float (-708) less a
# margin of e^40 for a bell prefactor 1/sqrt(2 pi F''), which only a band
# narrower than 1e-17 Hartree could exceed.
FC_UNDERFLOW_EXPONENT = -748.0
# The real-time Franck-Condon integrals (src/properties/franck_condon.py,
# duschinsky.py): points per period of the fastest phase, the first window in
# widths of the band (t_decay over its standard deviation), and the cap on a
# grid's points (`FCTimeGrid`); the fraction of its largest |G| below which
# the integrand at a window's ends counts as decayed; the windows tried, each
# twice the last; and the fewest points of a grid over [-t_max, t_max].
FC_DT_PER_PERIOD = 24
FC_T_DECAY = 9.0
FC_MAX_POINTS = 1 << 20
FC_DECAYED_FRACTION = 1e-10
FC_WINDOWS = 13
FC_MIN_POINTS = 33

# Largest |H_ixjy - H_jyix| a finite-difference Hessian (src/properties/
# hessian.py) may carry before it is refused, relative to its own largest
# element. The two halves of a central difference of an exact force differ by
# the force noise over h plus the O(h^2) truncation, so a large value means
# the step is outside the surface's Taylor radius or the forces are noisy.
# Formaldehyde/cc-pVDZ/B3LYP at NUCLEAR_FD_STEP: 4.0e-07 density-fitted,
# 7.6e-02 on the 148-point interpolation grid.
HESSIAN_FD_ASYMMETRY_TOL = 1e-3

# Relative asymmetry below which a finite-difference Hessian is at its force
# noise floor and its step scaling is not tested: an ISDF force reproduces to
# ~1e-8 Ha/Bohr, which over h = 1e-3 is ~1e-5 of a force constant.
HESSIAN_FD_NOISE_REL = 1e-5

# Range the asymmetry ratio between steps 2h and h must fall in above the
# noise floor: h^2 truncation gives 4 (3.85 on formaldehyde's G3 ISDF grid). A
# surface still rough on the step's scale gives less (2.38 on a coarser grid of
# the same molecule).
HESSIAN_FD_STEP_RATIO = (2.5, 6.0)

# Level of ISDF_GRID_ACCURACY ('GH', see there) a finite-difference Hessian of
# an ISDF-K mean field is built on. The ISDF energy depends on the orientation of each
# atom's interpolation cloud (1e-5 to 1e-4 Ha within a few degrees on
# formaldehyde), and the covariant atomic frames turn the clouds at 1-20 rad
# per Bohr of nuclear motion, so on coarse grids the surface is rough on a
# 1e-3 Bohr scale and its force constants are wrong even in the h -> 0 limit
# although the force is exact. Formaldehyde/cc-pVDZ/B3LYP against density
# fitting, largest frequency error: 1362 cm^-1 at 148 points per atom, 405 at
# the (16, 10, 6, 2) grid, 24 at (24, 15, 9, 3), 11 at (32, 20, 12, 4); on
# Hartree-Fock 93 at (24, 15, 9, 3) and 35 at (32, 20, 12, 4).
ISDF_HESSIAN_MIN_GRID = 'GH'

# Minimum share of sum (X+Y)^2 in a BSE root's winning Gamma_i (x) Gamma_a
# channel for the root's point-group irrep label (src/properties/
# characters.py) to be trusted. Below this the transition amplitude is spread
# over more than one symmetry channel -- by a distorted geometry, or by an SCF
# that converged to a symmetry-broken solution -- and the label is not
# meaningful.
PURITY_FLOOR = 0.99

# Orbitals of one mean field closer than this (Ha) form one block that
# `characters.symmetry_labels` rotates into irrep-pure orbitals before it labels
# the roots: an SCF run without symmetry returns any rotation within a
# degenerate pair (the B2u/B3u halves of a linear molecule's pi), and the
# amplitudes are rotated with it. Rotating a block of orbitals that are already
# pure changes nothing, so the window may hold accidental near-degeneracies.
SYMMETRY_BLOCK_TOL = 1e-4

# Quasiparticle-orbital character (`properties.characters`). The window of
# canonical orbitals Pipek-Mezey localizes, on the orbital's own side of the
# gap and starting at the frontier; a localized orbital whose largest fragment
# population is below the floor is reported as not cleanly assigned.
CHARACTER_WINDOW = 6
LOCALIZED_ASSIGNMENT_FLOOR = 0.8

# Fragment localization (`fragments.localization`): the Pipek-Mezey
# functional tolerance. Tighter than pyscf's 1e-6 default because the local
# orbitals are differentiated -- a finite difference of a diabatic element
# over h = 1e-3 Bohr needs the localization converged well past h^2.
FRAGMENT_PM_CONV_TOL = 1e-12
FRAGMENT_PM_CONV_TOL_GRAD = 1e-9
FRAGMENT_PM_POLISH_MAX = 2000
# pyscf's Pipek-Mezey solve takes at most FRAGMENT_PM_MAX_CYCLE cycles; the
# Newton polish after it at most FRAGMENT_PM_POLISH_STEPS steps, each a dense
# least squares (singular values below FRAGMENT_PM_POLISH_RCOND of the largest
# cut) up to FRAGMENT_PM_POLISH_MAX rotation parameters, else a MINRES solve
# to FRAGMENT_PM_POLISH_MINRES_RTOL in FRAGMENT_PM_POLISH_MINRES_MAX_ITER steps.
FRAGMENT_PM_MAX_CYCLE = 500
FRAGMENT_PM_POLISH_STEPS = 8
FRAGMENT_PM_POLISH_RCOND = 1e-12
FRAGMENT_PM_POLISH_MINRES_RTOL = 1e-6
FRAGMENT_PM_POLISH_MINRES_MAX_ITER = 500

# The fragment partition (`src.fragments.partition`). Up to
# FRAGMENT_DENSE_MAX rows every block is diagonalized and every resolvent
# solved densely; above it, by Davidson and conjugate gradients to
# FRAGMENT_SOLVE_TOL. The pole guard asks Omega_0 to sit FRAGMENT_POLE_MARGIN
# Hartree (0.27 eV) below the lowest eigenvalue of A_QQ, so Sigma(Omega) is
# smooth over the diabats' range.
FRAGMENT_DENSE_MAX = 3000
# The same limit for a matrix-free (ISDF) operator: forming a block there
# costs one whole-system action per row, against the few hundred an
# iterative solve takes.
FRAGMENT_MATRIX_FREE_DENSE_MAX = 256
FRAGMENT_SOLVE_TOL = 1e-10
FRAGMENT_POLE_MARGIN = 0.01
# A partition checkpoint (`fragments.checkpoint`) is reused only
# when its fingerprint arrays agree with the new build's to this much, relative
# to the larger of 1 and the array's largest entry: at the solvers' own
# tolerance, far below what a 5e-4 Bohr step or another orbital choice moves.
FRAGMENT_CHECKPOINT_MATCH_TOL = 1e-10
# The fingerprint's probe (`fragments.checkpoint`): the seed of its random
# vectors, the rows of the operator's action it keeps and the columns of the
# random block the operator acts on. Any seed: a probe only has to be the same
# in the run that saves and the run that reads.
FRAGMENT_CHECKPOINT_PROBE_SEED = 1
FRAGMENT_CHECKPOINT_PROBE_ROWS = 4096
FRAGMENT_CHECKPOINT_PROBE_COLUMNS = 2

# Finite-difference diabats (`tests/fragment_diabatic_fd.py`): a displaced diabat that
# overlaps its reference by less than this has mixed within its block, and its
# difference would follow a different state.
DIABAT_OVERLAP_FLOOR = 0.9

# Analytic diabatic gradients (`gradients.fragment_diabatic`): a diabat whose
# block holds another state closer than this (Hartree) has no well-defined
# eigenvector response, which divides by the gap.
DIABAT_GAP_MIN = 1e-4
# The localization response of a diabatic gradient
# (`gradients.fragment_diabatic`): MINRES over the rotations between fragments
# (FRAGMENT_LOCALIZATION_MINRES_MAX_ITER steps), accepted when its full
# residual is within FRAGMENT_DECOUPLING_RESIDUAL_FACTOR of the tolerance (the
# inside-fragment rotations decouple to that), else MINRES on the full system
# (FRAGMENT_LOCALIZATION_FULL_MAX_ITER steps); a last iterate whose residual is
# within FRAGMENT_RESPONSE_ACCEPT_FACTOR of the tolerance counts as converged.
# The diabat response's MINRES takes FRAGMENT_RESPONSE_MINRES_MAX_ITER steps
# and the same acceptance factor.
FRAGMENT_LOCALIZATION_MINRES_MAX_ITER = 5000
FRAGMENT_LOCALIZATION_FULL_MAX_ITER = 20000
FRAGMENT_DECOUPLING_RESIDUAL_FACTOR = 10.0
FRAGMENT_RESPONSE_ACCEPT_FACTOR = 1e3
FRAGMENT_RESPONSE_MINRES_MAX_ITER = 5000
# Hartree. The smallest magnitude the diagonal preconditioner of the diabat
# response's MINRES may take (`gradients.fragment_diabatic`).
DIABAT_RESPONSE_PRECONDITIONER_FLOOR = 1e-2
# Hartree. A root gradient's partition must have been built at the root: the
# A_eff eigenvalue nearest the guess and Omega_0 agree to this.
FRAGMENT_ROOT_MATCH_TOL = 1e-8
# Columns per folded ADC(2) product when a fragment operator's K(Omega_0) is
# formed whole (`gradients.adc.fragment_adc2`).
ADC2_FRAGMENT_DENSE_BLOCK = 64
# Eigenvalues of the ADC(2) fragment pair matrix sum_k w_k sym(s_k t_k^T) below
# this fraction of its largest carry no weight (`ADC2Response.pair_force`): the
# pair vectors' span holds the rest exactly.
ADC2_FRAGMENT_PAIR_RANK_CUT = 1e-14
# Gigabytes of three-index factors the triplet-pair coupling
# (`fragments.tta_coupling`) holds at once while it streams the fitted
# integrals over the auxiliary index.
TTA_DF_BLOCK_GB = 2.0
# Roots carried beyond those asked for in the full-BSE block Davidson of the
# fragment partition (`davidson.run_davidson`'s extra_roots): with only the
# quasiparticle diagonal as preconditioner, a root just above the last one
# asked for otherwise leaves the subspace at each restart.
FRAGMENT_DAVIDSON_EXTRA_ROOTS = 4
# Hartree. The smallest magnitude the diagonal preconditioner of the
# partition's resolvent solve may take: no correction is divided by a number
# closer to zero.
FRAGMENT_PRECONDITIONER_FLOOR = 1e-3
# Newton step (Hartree) at which the pole guard stops locating the lowest
# positive eigenvalue on Q. It sharpens the reported value only, not the
# guard's verdict.
FRAGMENT_GUARD_NEWTON_TOL = 1e-6
# Residual norm and cycle budget of the pole guard's Davidson on Q. The guard
# decides a sign against FRAGMENT_POLE_MARGIN, and a Ritz value's error goes
# as |r|^2 over the gap to the next eigenvalue, so 1e-5 decides it with
# orders of magnitude to spare. Q holds every pair but the diabats' and a dense
# cluster of states at its low end, where one root converges slowly.
FRAGMENT_GUARD_TOL = 1e-5
FRAGMENT_GUARD_MAX_CYCLE = 1000
# Seed of the two generic AO vectors a, b that fix each diabat's sign: the
# sign of a^T T b, T its AO transition density (`partition.diabat_phase`).
# Any integer: it fixes a convention, and |couplings| do not depend on it.
FRAGMENT_PHASE_SEED = 1

# How many orbitals past the frontier are solved to find the lowest-energy
# attachment or removal: G0W0 reorders states relative to the mean field, so
# the quasiparticle LUMO is not always the first virtual, but it is never far.
QP_ORDER_SEARCH = 4

# Eq. (18) arrays kept per mean field (`reaction_field`): callers alternate
# between the optical response and its static partner, per spin layout.
REACTION_FIELD_CACHE_SIZE = 4

# Above this nuclear charge a scalar-relativistic reference stops being
# optional: the X2C spin-orbit operator and a non-relativistic mean field are
# then in visibly different pictures. Krypton, i.e. anything past the 3d row,
# which is where every phosphorescent emitter sits.
HEAVY_ATOM_Z = 36
# Assembling the singlet-triplet blocks of the effective relativistic
# Hamiltonian inconsistently shows up as non-Hermiticity, so it is refused
# rather than symmetrised away; the blocks are sums of a handful of
# contractions and land far inside this.
QDPT_HERMITICITY_TOL = 1e-12
# Davidson residual for a spin-orbit manifold. Looser than the gradient
# chains' because a coupling is a contraction over the whole vector rather
# than a single eigenvalue, and averages its residual down.
SOC_MANIFOLD_CONV_TOL = 1e-5

# Cartesian geometry optimizer, Hartree/Bohr and Bohr; all four must hold.
# `opt_grad_max` is the largest force component at the converged geometry, the
# residual the convergence test is applied to. The name is not `grad_max`
# because that word also means the driving force at a fixed input geometry, a
# different number about a different geometry.
GEOM_OPT_CONV = {'opt_grad_max': 4.5e-4, 'grad_rms': 3.0e-4,
                 'step_max': 1.8e-3, 'step_rms': 1.2e-3}

# Bohr. geomeTRIC carries a geometry in Angstrom through its own Bohr radius
# (CODATA 2018, 3.2e-11 relative from BOHR_TO_ANGSTROM), so the start it
# hands back is the given one displaced by ~1e-10 Bohr. A requested geometry
# within this of the walk's start is the start, evaluated at its own bits,
# which is what lets a surface's first point (`FirstPoint`) answer it.
GEOMETRIC_START_TOL = 1e-8

# The body frame (`body_frame.BodyFrame`): a frozen convention that carries a
# direction turns with the Kabsch rotation of the geometry onto the one it was
# frozen at. That rotation is undetermined where the atoms lie on a line: a
# geometry whose superposition Sylvester denominators fall below this fraction
# of the largest has no rotation derivative, nor has an axis rotation where the
# leading spread gap closes to this fraction.
BODY_FRAME_MIN_SPREAD = 1e-6

# A reference whose second principal spread is at most this fraction of its
# first is linear for the body frame: turned by its axis, not by Kabsch. The
# Kabsch denominators at a geometry are about s1_ref s1_here cos(turn of the
# bend plane), so a reference bent by little has none a step later, wherever
# the walk turns the bend plane about the line (near a linear minimum, freely).
# 1e-2 is a bend of about 0.6 degrees. The axis frame is a convention whose
# force is the slope of its own energy, so taking it there costs no
# consistency; a bent reference that takes it is flagged.
BODY_FRAME_LINEAR_BEND = 1e-2

# The refreeze of both optimizers, an outer loop around the walk. After a walk
# converges at R*, its frozen conventions are rebuilt there -- the ones this
# geometry would choose -- and the drift E_new(R*) - E_old(R*) is measured at
# that one geometry (the rebuilt surface's first evaluation against the old
# surface's last), so it holds the change of the conventions and none of the
# walk's descent. The state is relaxed on the rebuilt surface; a drift above
# REFREEZE_TOL_MEV refreezes again at that walk's minimum, at most
# REFREEZE_MAX_PASSES times, and a drift still above it is warned about and
# flagged (`optimize.RefreezeNotConverged`). A few meV is far below the accuracy of GW-BSE
# excitation energies and gaps.
REFREEZE_TOL_MEV = 3.0
REFREEZE_MAX_PASSES = 4

# The start of every excited-state walk (`optimize.start_nudge`). A surface
# invariant to rigid motion keeps the point group of the geometry a walk
# starts at, so a walk from a symmetric geometry stops at the symmetric
# stationary point even where it is a saddle. The start is moved by a fixed
# random internal displacement (rigid motion projected out), scaled so that
# its largest atomic displacement is START_NUDGE_BOHR: a tenth of the first
# trust radius, worth ~1e-4 Ha on a stiff mode, and above what a walk
# converges to (GEOM_OPT_CONV's step_max 1.8e-3 Bohr). START_NUDGE_SEED makes
# it the same vector at every launch for a given geometry.
START_NUDGE_BOHR = 0.02
START_NUDGE_SEED = 1729

# A walk held in its start's point group (`Base.geometry.point_group`) detects
# the group at HOLD_POINT_GROUP_TOL_BOHR: pyscf's own detection tolerance
# (1e-5 Bohr), ten times looser, so a start written to five decimals in
# Angstrom is still found in its group and then symmetrized onto it exactly.
HOLD_POINT_GROUP_TOL_BOHR = 1e-4
# `point_group.transition_characters` evaluates a transition density on CHARACTER_SAMPLES_PER_ATOM points per atom,
# drawn from a Gaussian cloud of spread CHARACTER_SAMPLE_SPREAD_BOHR around each atom by a generator seeded with
# CHARACTER_SAMPLE_SEED, so the same molecule is sampled on the same points.
CHARACTER_SAMPLES_PER_ATOM = 64
CHARACTER_SAMPLE_SPREAD_BOHR = 1.5
CHARACTER_SAMPLE_SEED = 1
# A followed root in a held walk is of one irrep when every character of its
# transition density under the held operations has |chi| at least
# HOLD_IRREP_PURITY_MIN: 1 at a symmetric geometry up to rounding, so 0.9
# only tolerates a geometry the projection holds to 1e-10 Bohr; a root below
# it has left the walk's irrep (or mixed out of it).
HOLD_IRREP_PURITY_MIN = 0.9

# Conformer search over the soft torsions of a twisted emitter.
# A bond is drawn when the internuclear distance is within this factor of the
# sum of the two covalent radii.
CONFORMER_BOND_SCALE = 1.25
# ... and it counts as single, hence torsionally soft, only above this fraction
# of the same sum, which stands in for a bond order the connectivity does not
# carry. A C=C at 1.33 A is 0.88 of 2 r_C and an amide C-N at 1.33 A is 0.92 of
# r_C + r_N, while a C-C single bond at 1.53 A is 1.01 and butadiene's central
# bond at 1.47 A is 0.97, so the cut separates the rotatable bonds from the
# rigid ones. Conjugation that shortens a formally single bond below it is read
# as rigid, which is the conservative error: a torsion is missed, never invented.
CONFORMER_SINGLE_BOND_RATIO = 0.93
# Torsion values enumerated per rotatable bond, as offsets from the input
# geometry; 3 is the anti/gauche+/gauche- pattern of an sp3-sp3 bond.
CONFORMER_TORSION_GRID = 3
# Starts the enumeration is truncated to. The product is
# CONFORMER_TORSION_GRID ** n_torsions, so this and not the grid size is what
# bounds the cost: five soft torsions on a donor-acceptor emitter is already
# 243 relaxations, each a full excited-state optimization.
CONFORMER_MAX_STARTS = 64
# Two relaxed structures are one conformer when they agree in energy to this
# (Hartree) and in superposed heavy-atom RMSD to this (Angstrom). 1e-4 Ha is
# 2.7 meV, a tenth of k_B T at room temperature and far below any gap that
# changes a population; 0.15 A sits above the geometric residual of a loose
# relaxation and below the 0.5-1 A that separates a gauche minimum from an anti
# one.
CONFORMER_ENERGY_TOL = 1e-4
CONFORMER_RMSD_TOL = 0.15
# Graph automorphisms enumerated to make that RMSD symmetry-aware. Permuting
# equivalent atoms is what stops the two ends of a symmetric molecule from
# being reported as two conformers; the cap keeps a highly symmetric skeleton
# from enumerating a combinatorial group.
CONFORMER_MAX_AUTOMORPHISMS = 64
# Screening relaxation: GEOM_OPT_CONV loosened by this factor. The pass only has
# to identify which torsional basin a start fell into, and the survivors are
# relaxed again at full convergence, so a threshold an order of magnitude looser
# locates the basin at a fraction of the cycles.
CONFORMER_SCREEN_LOOSENING = 10.0
CONFORMER_SCREEN_CONV = {k: CONFORMER_SCREEN_LOOSENING * v
                         for k, v in GEOM_OPT_CONV.items()}
# Temperature (Kelvin) the conformer populations are reported at.
CONFORMER_TEMPERATURE = 300.0
# Weisfeiler-Lehman refinement rounds behind the symmetry-aware RMSD. Three
# rounds separate atoms that differ within three bonds, which is what tells a
# CH2 from a CH3 and one ring substitution pattern from another; more rounds
# only ever split classes further, so a missed automorphism costs a duplicate
# conformer and never a wrong merge.
COLOUR_REFINEMENT_ROUNDS = 3
# Torsion change between a ground-state conformer and the excited minimum it
# relaxes to, degrees, above which the pair is a twisted-ICT pair: a
# carbazole-triazine dihedral goes from 50-60 in S0 towards 90 in a TICT
# state, and a planar-to-twisted switch moves by more.
CONFORMER_TWIST_TOL = 25.0
# Geometric tolerance (Bohr) of the point-group detection behind the
# rotational symmetry number: a relaxed minimum is symmetric to the
# optimizer's residual, a few 1e-3 Bohr, not to pyscf's default 1e-5.
CONFORMER_SYMMETRY_TOL = 0.05
# A molecule whose smallest principal moment of inertia is below this fraction
# of its largest is treated as linear by `conformer_weights.log_moments`, whose
# rotational term is then ln I of the two equal moments.
CONFORMER_LINEAR_INERTIA_RATIO = 1e-6

# Ring and inversion conformer starts (`properties.ring_conformers`).
# Total puckering amplitude Q of a start, Angstrom: cyclohexane's chair has
# 0.63, cyclopentane 0.43, a dihydroacridine's fold ~0.3.
RING_PUCKER_AMPLITUDE = 0.5
# Phases (degrees) of the starts of every puckering mode m < N/2. Off the
# symmetric values on purpose: a boat (phase 0 of a six-ring) is a saddle
# between two twist-boats, and a start exactly on it keeps its C2v symmetry
# all the way down (cyclohexane HF/STO-3G: the boat start stays a boat, 0.30
# eV up, the 15-degree one reaches the twist-boat, 0.26 eV up).
RING_PUCKER_PHASES = (15.0, 75.0)
# Rings of these sizes are searched; larger rings are macrocycles, whose
# conformers no single puckering mode describes.
RING_SIZES = (4, 5, 6, 7, 8)
# Height of a three-coordinate centre above the plane of its neighbours,
# Angstrom, below which it counts as planar and has no inversion: ammonia
# stands 0.38 out of its plane, trimethylamine 0.45, an amide nitrogen < 0.1.
INVERSION_MIN_HEIGHT = 0.15
# A ring bond counts as single (the ring can pucker about it) above this
# fraction of the summed covalent radii (pyscf's table, C 0.73 A): benzene's
# C-C is 0.95, pyridine's C-N 0.93, pyrrole's 0.95, thiophene's C-S 0.96 and
# carbazole's C-N 0.965, against 1.05 for a C-C single bond, 1.03 for an
# ether C-O and 0.98-0.99 for phenoxazine's C-O and C-N (a furan's 0.98
# passes too and costs two starts that relax back to planar).
RING_SINGLE_BOND_RATIO = 0.97

# Restrained torsion scans (`properties.torsion_scan`).
# Force constant of the torsional restraint of a scan point, Hartree/rad^2:
# 2 Hartree/rad^2 holds a dihedral whose surface pulls with 1 kcal/mol/deg
# (0.091 Ha/rad) to within 3 degrees; a scan point reports its residual.
TORSION_RESTRAINT_K = 2.0
# Halvings of one scan increment before the scan stops.
SCAN_MAX_HALVINGS = 3

# The ISDF interpolation grid `gradients.gwbse.surface_factory.potential_energy_surface`
# asks for when the caller names none: the level of ISDF_GRID_ACCURACY
# validated to 4 meV on the three lowest BSE roots. A basis or an element with
# no row at it is refused there rather than dropped to a coarser default,
# which is a different factorization and not a coarser one.
SURFACE_GRID_ACCURACY = 'G2'

# eV in meV, for a difference already taken in eV.
EV_TO_MEV = 1000.0

# Hartree in meV. Derived from HARTREE_TO_EV rather than spelled again, so the
# refreeze drift a relaxation record reports in meV and the excitation energy
# it reports in eV can never be two different conversions.
HARTREE_TO_MEV = EV_TO_MEV * HARTREE_TO_EV

# The saddle test of a minimum's Hessian (`optimize.escape_saddle`). A walk's
# end is a saddle when the lowest curvature of the internal Cartesian Hessian
# (rigid motion projected out, Ha/Bohr^2) is below SADDLE_CURVATURE_TOL; it is
# then left along that mode by SADDLE_ESCAPE_STEP_BOHR (the first trust radius
# of `optimize`) and walked again. The tolerance is the curvature whose
# energy gain over that step, |k| s^2 / 2, is SADDLE_ENERGY_TOL_MEV: a softer
# negative mode lowers the energy by less than 0.1 meV over the escape step,
# far inside the refreeze tolerance. It sits five times above the noise of a
# central-difference Hessian of the excited-state force at NUCLEAR_FD_STEP
# (asymmetry 1.5e-4 Ha/Bohr^2 at the formaldehyde S1 minimum, LRC-wPBEh/
# cc-pVDZ, ISDF-K mean field converged to SCF_OPTIMIZATION_GRAD_TOL).
SADDLE_ESCAPE_STEP_BOHR = 0.1
SADDLE_ENERGY_TOL_MEV = 0.1
SADDLE_CURVATURE_TOL = (-2.0 * SADDLE_ENERGY_TOL_MEV / HARTREE_TO_MEV
                        / SADDLE_ESCAPE_STEP_BOHR ** 2)

# Seconds `properties.excitations` waits for git to name the commit a record
# was produced on. Provenance is not worth blocking a calculation for: the
# stamp falls back to 'unknown' when the call does not return in time.
GIT_PROVENANCE_TIMEOUT = 10.0


# BLAS threads at or above which a pyscf-OpenMP kernel is worth running with
# the BLAS pool held at one thread (`Base.utils.parallel.threads.blas_single_threaded`).
# The two pools spin against each other, and the cost of that contention is
# what the wrap removes. It grows with the threads there are to contend over,
# so on two or three threads there is nothing to win and the entry cost of
# the wrap is all that is left -- which is what this gates.
BLAS_WRAP_MIN_THREADS = 4
# Threads the einsum's operand copies run on at most (`threaded_copies`): more copy
# threads than this gain nothing over it.
THREADED_COPY_MAX_THREADS = 32


# Fraction of the job allocation's memory that `Base.utils.parallel.memory.
# allocation_max_memory_mb` hands to pyscf's own `max_memory`. pyscf's buffers
# (the DF tensor, the numint grid) are not the whole process: mo_coeff, the
# ISDF factors and python's own overhead can run close to as large as the
# capped buffers do. Handing pyscf the whole allocation would leave that other
# half nowhere to go and the job would be killed for memory it never asked
# pyscf for; 0.6 leaves it 40% of the allocation.
ALLOCATION_MEMORY_FRACTION = 0.6


# Pseudo-inverse cutoff of the minimax transform fits
# (`Base.utils.grids.time_frequency.minimax_transform_weights`), relative to the
# largest singular value of that row's design matrix. The fit is a per-point
# least squares solved through an SVD, and below `_REGULARIZATION_ABOVE` points
# it carries no Tikhonov term, so the filter is 1/S: an exactly zero singular
# value gives 0/0 and one below 1.5e-162 squares to zero and gives an
# infinity, either filling a row of the transform with non-numbers that
# propagate into W(i.tau) and the self-energy. Both occur: a minimax tau point
# large enough that exp(-x tau) underflows over the whole node range leaves an
# exactly zero column in the design matrix. The cutoff separates
# arithmetically zero from small: the smallest relative singular value any
# grid here reaches is 2e-17, and GreenX inverts those deliberately
# (conditioning is the regularization's business), so it drops only what the
# arithmetic cannot invert.
TRANSFORM_FIT_RCOND = 1e-100


# Lebedev order of the cavity surface: 11 is 50 points per sphere against
# pyscf's own default of 29, which is 302. The continuum's cost is the surface
# potential of the density, n_ao^2 x n_surf, so this is the only knob that
# moves it, and refining it buys almost nothing: formaldehyde's solvation
# energy in toluene moves 0.4 meV between orders 11 and 29, and biphenyl's
# relaxed inter-ring torsion agrees at orders 11 and 17 to a hundredth of a
# degree.
PCM_LEBEDEV_ORDER = 11

# COSMO-optimized atomic radii in Angstrom (Klamt, Jonas, Buerger and Lohrenz,
# J. Phys. Chem. A 102, 5074 (1998)), the radius set of the 'cosmo' cavity
# convention, used unscaled. An element without one is refused by that
# convention rather than given a radius from another set.
COSMO_RADII_ANGSTROM = {
    'H': 1.30, 'C': 2.00, 'N': 1.83, 'O': 1.72, 'F': 1.72,
    'S': 2.16, 'Cl': 2.05, 'Br': 2.16, 'I': 2.32,
}


# The smallest residual the BSE/Casida Davidson (`LinearResponse.davidson`) may
# be asked for, as a multiple of machine epsilon times the largest particle-hole
# energy difference. The residual A x - omega x comes from block actions good to
# eps * ||A||, and ||A|| is that diagonal: the ISDF action at
# naphthalene/cc-pVDZ matches the dense blocks to 1.3 eps max(d). On
# Casida-shaped model problems (500 to 12000 pairs, max(d) 14 and 63 Ha) the
# solver reached 5e-14 to 1.5e-12 Ha, 15 to 110 eps max(d), and asked for less it
# stopped for want of a new direction. A tolerance under this -- 3e-12 Ha at
# max(d) = 15 Ha -- is refused before the first cycle.
DAVIDSON_FLOOR_EPS_MULTIPLE = 1e3
# pyscf `real_eig`'s own linear-dependence threshold, passed explicitly because
# the Davidson's preconditioner sizes corrections against it.
DAVIDSON_LINDEP = 1e-12
# Hartree. The residual below which a Davidson correction is sized for
# real_eig's linear-dependence test rather than handed over at its raw length
# r / (d - omega). Above it the raw length clears pyscf's absolute test and is
# left raw, so a solve at conv_tol >= 1e-5 (a root is only corrected while
# |r| > conv_tol) is pyscf's own unsized iteration.
DAVIDSON_SIZED_RESIDUAL = 1e-5
# The smallest part of a sized Davidson correction that may lie outside the
# trial subspace, as a fraction of the correction, for it to be added; nearly
# dependent directions fill the subspace and its projected (A-B) block loses
# definiteness. With every correction sized, 1e-6 broke down on 1 of 24
# Casida-shaped model problems at conv_tol 1e-8 and 2 at 1e-10, 1e-4 and 1e-3
# on none of 48. As used, sized below DAVIDSON_SIZED_RESIDUAL, 1e-3 converges
# 48 of 48 at 1e-8 and 47 at 1e-10.
DAVIDSON_MIN_NEW_FRACTION = 1e-3
# The largest residual |H z - omega M z| of a Casida subspace solution,
# relative to max |H| max |z|, that pyscf's LU-based subspace solver may
# leave before the pencil is solved again by a symmetric-definite eigh
# (`trial_space.subspace_eigen`). Its error grows as eps cond(sigma - pi)^2,
# and a trial pair with |x| close to |y| makes that condition large; its root
# error runs at about 5 max |H| times this residual. Water/cc-pVDZ
# BSE@LRC-wPBEh: one cycle at cond 1.2e3 left 1.6e-9 and S1 2.2e-9 Ha too
# high, the others at most 2.4e-14. Benzene/cc-pVDZ BSE@HF, 12 roots at
# conv_tol 1e-9: cycles at 2.7e-13 to 1e-10 left roots 1e-12 to 5e-10 Ha off,
# and at 1e-11 a solve that stopped on a 9.3e-12 cycle was 3.7e-11 Ha off
# the dense roots; at 1e-13 every solve met them to 2.8e-13.
DAVIDSON_SUBSPACE_RESIDUAL_TOL = 1e-13

# The projected Casida Hessian [[a, b], [b, a]] of a Davidson cycle with an
# eigenvalue below -this x max |H| proves the Hessian not positive definite
# ((A - B) or (A + B) not): a trial vector with a negative Rayleigh quotient,
# whatever the basis' conditioning, which round-off alone puts at about 1e-15
# x max |H|. The subspace solver keeps positive roots only, so without this
# test a problem with an imaginary root returned the real roots above it as
# its lowest (a model of 120 pairs, omega^2 = -0.0024 Ha^2: converged to
# the second root in 10 cycles); nitrosomethane aug-cc-pVDZ, LRC-wPBEh, full
# BSE has min eig(A + B) = -0.0017 Ha at max |H| about 2 Ha.
DAVIDSON_INDEFINITE_TOL = 1e-10
# The one symmetric Davidson (`Solvers.davidson.solve_symmetric`): its default
# residual tolerance and cycle cap; the bounds its davidson1 linear-dependence
# threshold is held between (1e-2 |r|^2, never looser than pyscf's own 1e-14
# and floored well above round-off: a vector orthogonalized to a squared norm
# of 1e-22 still has ~6 honest digits left); and the norm below which a
# direction projected off the converged set counts as null.
DAVIDSON_TOL_RESIDUAL = 1e-6
DAVIDSON_MAX_CYCLE = 200
DAVIDSON_LINDEP_FLOOR = 1e-22
DAVIDSON_LINDEP_CEILING = 1e-14
DAVIDSON_NULL_DIRECTION = 1e-8


# Share of a rank's own slice of the fitted tensor that the distributed DF
# build (`Base.factorization.distributed_df`) may hold in the transients of its exchange.
# The build cuts the three-centre integrals by AO-pair column and stores them
# by auxiliary row, so every round holds four buffers of (naux, block width):
# the two integral buffers, the piece this rank sends and the pieces it
# receives. Sizing the block against the slice rather than against free memory
# keeps the peak near the slice the split exists to fit: at 0.5 the build
# peaks at 1.5x the slice, where a single exchange of the whole column layout
# would peak at 3x.
DF_EXCHANGE_TRANSIENT_FRACTION = 0.5

# The largest exchange buffer (GB) of a rank's density-fitted J/K build on its
# auxiliary rows (`distributed_df.DistributedDF`): pyscf's K loop holds
# (2, rows, nao, nao), so a block takes at most DF_JK_BLOCK_GB / (16 nao^2)
# auxiliary rows, never more than pyscf's own 240 and never fewer than 4. A
# function of nao alone, not of the free memory, so the K sum's order and bits
# are the same in every run. At nao 1090 a block is 26 rows (0.49 GB), where
# pyscf's 240 rows are 4.6 GB.
DF_JK_BLOCK_GB = 0.5
# The working set (GB) of the DF particle-particle ladder (`SingleReference.common.df_ladder`):
# the integral slab or the auxiliary chunk it holds at once when the caller names none.
DF_LADDER_BLOCK_GB = 2.0

DF_JK_BLOCK_ROWS_MAX = 240

# The least time (s) between two writes of the SCF's checkpoint file in a
# distributed SCF (`distributed_df.distributed_mean_field`). pyscf writes it
# after every cycle, on rank 0, and the other ranks wait for that write at the
# next collective: on a shared file system 0.16 s a cycle of a 1300-function
# molecule. Throttled, a cycle's write is skipped while the last one is younger
# than this, and the newest cycle is always written when the loop ends, raise
# or no raise, so a restart repeats at most this much of the SCF. 0 writes
# every cycle, as pyscf does.
SCF_CHKFILE_INTERVAL_S = 60.0

# Rows of the orthonormal-basis DIIS error matrix in one block of the
# distributed DIIS (`distributed_diis.DistributedCDIIS`): a block is made by
# one rank, eight GEMMs of (rows, nao, nao), and blocks are dealt round-robin.
# Fixed, not cut from the rank count, so a block is the same arithmetic at every
# rank count and the DIIS coefficients are the same bits; 32 rows keep the GEMMs
# BLAS-3 sized (41 blocks at nao 1297).
DIIS_ROW_BLOCK = 32

# An SCF DIIS extrapolation (`Base.pyscf.scaled_diis`) drops the eigen-directions
# of its bordered DIIS matrix below this fraction of the largest eigenvalue,
# after the error-overlap block is scaled to a largest diagonal of one: a
# direction is dropped where the stored error vectors are linearly dependent to
# about double precision, not where they are small. pyscf's own cut is 1e-14
# absolute on the unscaled matrix, which drops every error direction once the
# errors fall below about 1e-7.
DIIS_RELATIVE_LINDEP = 1e-14

# The most memory (MB) a rank's block of the distributed XC quadrature may plan
# for (`distributed_df.DistributedNumInt`): pyscf's block loop sizes its AO
# values by the max_memory it is handed, which is rank 0's free share and so
# several GB on a large node, at every rank count. Capped, a block of AO values
# stays near 1 GB (some 19 000 points at nao 1300, 6 000 at nao 4000, both
# large BLAS-3 blocks), and the points' blocking, the order of the sums inside a
# rank's partial, does not depend on the free memory.
XC_BLOCK_MAX_MB = 1000

# The digest `mpi_grid.agreement` compares across ranks: an array's C-ordered
# bytes as 64-bit words u_i, summed mod 2^64 against W[i mod L] c[i div L],
# with W and c odd words of one PCG64 stream drawn from this seed and L the
# block length below. One changed word always changes the sum (an odd weight is
# invertible mod 2^64); changes in several words cancel only where their
# differences stand in the ratio of pseudo-random weights, ~2^-64. Any fixed
# seed serves: it changes every digest, never a verdict between ranks running
# one tree.
AGREEMENT_DIGEST_SEED = 1
# 64-bit words per block of that digest; a throughput knob only (4096 is the
# fastest block length measured for the uint64 matrix-vector product over the
# blocks, which runs far faster than blake2b over the same bytes).
AGREEMENT_DIGEST_BLOCK = 4096

# Weight of the normalized cold start 1/d added to the lowest converged Casida
# root's normalized X - Y when the (A - B) probe's Davidson starts after the
# Casida Davidson (`LinearResponse.probe`). (A - B) is block diagonal over the
# pair irreps and the root lies in one of them, so the root alone would confine
# the subspace there; 1/d has weight in every irrep. At 0.1 a tenth of the
# start reaches the other irreps while the root still carries most of it, so
# the warm start reaches the sign certificate in fewer block actions than 1/d
# alone.
PROBE_START_MIX = 0.1

# How the Hellmann-Feynman adjoint of a BSE root is realized. 'explicit'
# contracts the Casida vectors against the three-index blocks B[P, i, a] of
# `gradients.gwbse.bse_isdf.bse_cache`, (naux, nocc, nvir) each, ten of them alive at
# once; 'grid' is the reverse of the ISDF block action
# (`gradients.gwbse.isdf_bse_adjoint`), which closes over the grid and forms no
# three-index block at all. The same derivative to rounding, not the same
# bits, so the vocabulary is spelled once for the chain and the record.
BSE_ADJOINTS = ('explicit', 'grid')

# Grid points per row tile of the grid BSE adjoint
# (`gradients.gwbse.isdf_bse_adjoint`). Fixed, never derived from a memory
# budget or a rank count: a GEMM's bits depend on its call shape, so one tile
# sequence is what lets the rows be handed to their owners unchanged. Each
# rank holds its own row tiles and streams the other ranks' column tiles,
# so a pass keeps a handful of (256, M) and (256, naux) tiles alive.
BSE_ADJOINT_TILE_ROWS = 256

# Blocks of a rank's share of C_ov (its pair columns, naux * ceil(nocc*nvir /
# ranks) * 8 bytes) the explicit residue backend of the quasiparticle solves
# holds at once: its columns of C_ov, and inside each residue evaluation or
# push one more of that size; in the reverse pass also the state's Cov_bar.
# `qp_space_time.explicit_residue_gb` sizes the route by them against the
# rank's max_memory, and the route is refused where they do not fit.
EXPLICIT_RESIDUE_BLOCKS = 3

# Auxiliary rows per slab of W_bar in the distributed grid BSE adjoint
# (`gradients.gwbse.isdf_bse_adjoint`): slab s is summed by rank s % nranks
# over the grid tiles in tile order, and the slabs are then gathered verbatim.
# Fixed, like BSE_ADJOINT_TILE_ROWS and for the same reason: a slab is a
# GEMM's row count, so it must not follow the rank count. The grid index is
# cut in BSE_ADJOINT_TILE_ROWS tiles on both sides of every M^2 product, so
# one pass holds (2 nT + 4) (tile, tile) blocks, 6.3 MB, not (rows, M) tiles.
BSE_ADJOINT_AUX_ROWS = 256

# The largest C int: a count a 32-bit LAPACK, MPI or libcint argument holds.
INT32_MAX = 2 ** 31 - 1

# The dimension at which a dense symmetric eigensolve of a method's final matrix
# (ADC, Casida) leaves the local LAPACK: distributed by ELPA over the ranks, or on
# a visible GPU under layout.eigh_device 'auto'. The default of
# `LayoutNumerics.eigh_distribute_min`.
EIGH_DISTRIBUTE_MIN_DIM = 5000

# The largest count one MPI call may carry, in elements of the call's
# datatype. mpi4py hands the library an MPI_Count only where the library has
# the MPI-4 large-count routines (MPI_Allreduce_c, ...), which Open MPI 5.0.x
# does not provide; its fallback narrows the count to a C int and raises
# MPI_ERR_ARG past 2^31 - 1, a count proj(tau) and D pass at large M, so every
# collective of `Base.utils.parallel.mpi_grid` moves at most this many float64 per
# call, in windows; below it a call is one window, the unchunked call itself.
MPI_COUNT_MAX = INT32_MAX

# The window, in float64, through which a collective of
# `Base.utils.parallel.mpi_grid` on a communicator spread over several nodes
# moves its data: a buffer each thread keeps for the run. An array the caller
# has just allocated sits in fresh pages that the network must register before
# every transfer (glibc maps each array above 32 MB on its own and unmaps it
# when it is freed); a broadcast of 40 MB slices into fresh arrays between two
# nodes ran 36 times slower than into one reused buffer. 128 MiB a thread.
MPI_STAGE_DOUBLES = 2 ** 24

# Seconds between two looks at a pending non-blocking barrier by a rank that
# waits while another rank of its node computes alone (`on_root_with_node_cpus`).
# A blocking MPI wait spins a core per waiting rank; this one sleeps, so the
# computing rank has the node's cores. A latency knob only: the wait ends at
# most this long after the computation.
NODE_IDLE_POLL_S = 0.01

# Relative Coulomb-energy error above which the ISDF-K mean field
# (`Base.factorization.isdf_jk.ISDFJK.check`) warns that its grid is weak, on the first density the SCF
# asks about: benzene/cc-pVDZ on `optimize_atomic_radii`'s default single
# descent puts 0.31 Ha of error into a single J element and collapses the SCF
# by 129 eV, while K stays good to 5e-3.
ISDF_JK_CHECK_TOL = 1e-3

# Fraction of max_memory that the distributed ISDF-K SCF
# (`Base.factorization.distributed_isdf_jk`) lets this rank's rows of Z take, for the two
# operators a range-separated functional asks for; above it Z's blocks are
# formed per K build from G = M^T V instead ('factored'). The serial ISDFJK's
# 'auto' mode takes a third for its whole Z, and so does this: the SCF's own
# buffers, the DFT grid and the fit's peak need the rest. Read from the budget,
# not from what the process holds at the moment, so one input always takes one
# mode; rank 0's decision.
ISDF_SCF_KERNEL_MEMORY_FRACTION = 0.33

# The exchange guard after every converged ISDF-K SCF (`isdf_exchange_guard`):
# dE_x = E_x(ISDF-K) - E_x(DF on the same -jkfit set) at the final density,
# one density-fitted K build. Measured, PBE0/def2-TZVPP: healthy SCFs sit at
# 0.01 mHa (thiophosgene), -0.23 mHa (selenoformaldehyde, shipped Se row) and
# -1.8 mHa (a denser constructed Se row); the variational collapse of
# selenoformaldehyde, where the SCF fills near-null overlap directions in which
# the fitted K is up to 11x the density-fitted one, sits at +68 mHa to -200 Ha,
# some of it with the SCF flagged converged. Above WARN: warned and flagged
# 'isdf_exchange_offset'. Ha.
ISDF_EXCHANGE_OFFSET_WARN = 2e-3

# The refusal of the same guard: the state is unphysical, and the SCF fails
# (`ISDFExchangeCollapse`, a StepFailed a walk catches), when the fitted
# exchange at the converged density overshoots the density-fitted one by more
# than this fraction, |tr(D K_ISDF) - tr(D K_DF)| / tr(D K_DF). Relative, so
# the bar does not tighten with the size of the molecule. Measured: healthy SCFs
# <= 1e-4; a coarse 200-point AO-product fit on formaldehyde/cc-pVDZ 1.2%
# (warned and flagged, not refused); selenoformaldehyde's bad unconverged
# state 0.4%; its collapsed one +1000%.
ISDF_EXCHANGE_OVERSHOOT_REFUSE = 0.05

# The second guard signal, on every ISDF-K SCF the guard sees: the largest population
# of the density in an overlap eigenvector direction whose eigenvalue is below
# ISDF_NULL_OVERLAP_CUT (s_u u^T D u, at most 2 for a closed shell). Measured on
# selenoformaldehyde/def2-TZVPP (two such directions, S_min 6.2e-4): 2e-4 in the
# guess, 2e-5 converged on DF; a collapsed ISDF-K state fills them (density
# matrix elements ~1/S_min). Where the final value is both GROWTH x the first
# cycle's and above FLOOR the SCF fails (`ISDFExchangeCollapse`): the density
# sits where the fit is worst. The floor keeps a guess of 1e-6 from refusing
# 1e-5.
ISDF_NULL_OVERLAP_CUT = 1e-3
ISDF_NULL_POPULATION_GROWTH = 10.0
ISDF_NULL_POPULATION_FLOOR = 1e-2

# The serial ISDFJK's row block when `layout.block` is None: the Hadamard
# argument and, factored, the rebuilt Z rows (2 x b x M doubles) take
# ISDF_JK_BLOCK_MEMORY_FRACTION of max_memory, at least ISDF_JK_BLOCK_MIN_MB,
# and the block has at least ISDF_JK_BLOCK_MIN_ROWS rows. Read from the budget,
# never from what the process holds at the moment, so one input always takes
# the same blocks and the same bits.
ISDF_JK_BLOCK_MEMORY_FRACTION = 0.25

ISDF_JK_BLOCK_MIN_MB = 200

ISDF_JK_BLOCK_MIN_ROWS = 16

# Auxiliary functions per slab of the metric V (or its attenuated form) that
# the distributed ISDF-K SCF evaluates at a time to form G = M^T V: a slab is
# a GEMM's column count, so it is fixed by the basis and not by the rank
# count, and no rank holds V whole: naux^2 doubles, where a slab is 512 naux.
ISDF_SCF_METRIC_SLAB = 512

# Bytes of one thread's temporary in the element-wise work of the ISDF fit's
# three-centre pass (`Base.factorization.separable_ri`): a shell block's test co-densities
# are screened and built a slab of grid rows at a time, and its kept
# (mu nu|P) rows gathered a slab of auxiliary functions at a time, so no
# block is ever whole and each slab is made, scaled and reduced while it is
# still in cache. A cost knob only: every element is the same product whatever
# the slab.
FIT_ROW_CHUNK_BYTES = 4 << 20

# Edge, in grid points, of the square tiles in which the replicated ISDF fit
# (`Base.factorization.separable_ri`) writes the transpose of its Gram matrix's lower block
# triangle into the upper one while balancing it: a tile's transposed read
# touches one cache line and one page per source row, 256 of each. A cost
# knob only: every element is the same two products whatever the tile.
FIT_TRANSPOSE_TILE = 256

# The trial space the Casida/BSE Davidson (`LinearResponse.davidson`) holds
# before pyscf's `real_eig` collapses it. real_eig sizes that space from its
# process-wide MAX_MEMORY (4000 MB), so the trial pairs it holds fall as the
# pair space grows, and a collapse keeps only the nroots Ritz vectors and
# applies the action to them again: a solve that collapses takes more cycles
# and block actions than one that never does, its top roots converging last.
# The space is raised to DAVIDSON_SPACE_CYCLES of real_eig's per-cycle
# increment, never past what this rank's memory holds of its four
# pair-space-long holders per trial pair and never below real_eig's own bound,
# so a solve that fits within real_eig's own space runs pyscf's iteration.
# Where no allocation says what this rank's memory is (a single machine
# outside SLURM, whose max_memory is pyscf's process default), the whole
# holders are held within DAVIDSON_SPACE_GB instead.
DAVIDSON_SPACE_CYCLES = 50
DAVIDSON_SPACE_GB = 16
# Cycle cap of the gradient chain's Davidson: three trial spaces of
# DAVIDSON_SPACE_CYCLES increments, so a solve whose space collapses twice
# still reaches its tolerance. It differs from the solver's default cap of 100
# cycles only for a solve that needs more.
BSE_FORCE_MAX_CYCLE = 3 * DAVIDSON_SPACE_CYCLES

# Bohr. Largest atomic displacement over which a Casida Davidson along a walk
# starts from the previous geometry's converged vectors, carried into this
# geometry's orbitals (`davidson.DavidsonWarmStart`), rather than from unit
# vectors alone: the SCF warm start's rule, for the same steps.
DAVIDSON_WARM_START_MAX_SHIFT = SCF_WARM_START_MAX_SHIFT

# Fraction of this rank's max_memory (the allocation's share a job hands pyscf,
# `Base.utils.parallel.memory.allocation_max_memory_mb`) that the Davidson's trial space
# (`LinearResponse.davidson`) may take together with the block action's own
# working set (its kernel rows and tiles and one batch's buffers), counted
# on the pair rows this rank holds. One half is real_eig's own rule, which
# gives its holders half of max_memory; the action's arrays come off that half
# rather than out of the other, which the factors, W, the mean field and the
# setup's gathered D hold. On a large system the half left beside the action
# holds more trial pairs than DAVIDSON_SPACE_CYCLES asks for, so the cycle
# bound binds and the iteration path does not depend on the rank count.
DAVIDSON_SPACE_FRACTION = 0.5

# Pair rows per tile of the Casida/BSE Davidson's trial space distributed over
# ranks (`LinearResponse.trial_space`): a rank holds the rows of its
# contiguous run of tiles of V, W, U1 and U2. Fixed, never derived from a rank
# count: a GEMM's bits depend on its call shape, so one tile sequence is what
# makes the row products the same bits at every rank count. A cost knob
# otherwise: a tile of this height costs about what the untiled rows do, a
# smaller one more per row, and the tile count bounds how unevenly the ranks'
# runs of tiles can split the pair space.
DAVIDSON_PAIR_TILE = 1024

# The diagonal the Casida/BSE Davidson (`LinearResponse.davidson`) divides its
# residuals by: 'bare', the pair energies d = eps_a - eps_i, or 'screened',
# d - (ii|W|aa), the diagonal of the screened direct term in the fit's own
# gauge (the bare Coulomb's for TDHF, nothing for RPA). The singlet's Hartree
# diagonal 2(ia|ia) is left out: added, it converged slower. The screened
# diagonal is the default: it is closer to the diagonal of A where the
# screened attraction binds the pairs, so a BSE solve takes fewer cycles and
# block actions to the same roots, and holds whole a trial space the bare one
# collapses. RPA's diagonal is d either way; 'bare' stays selectable, and it is
# what a solve that must reproduce a bare-preconditioned iteration asks for.
DAVIDSON_PRECONDITIONER = 'screened'
DAVIDSON_PRECONDITIONERS = ('bare', 'screened')

# Grid rows per tile of the screened preconditioner's fitted densities
# D^T (X_o o X_o) and D^T (X_v o X_v) (`LinearResponse.davidson`): tile t is
# rows [4096 t, 4096 (t + 1)) of the grid, formed whole by the rank holding
# its first row, and every tile's (naux, n_occ + n_vir) addend is added in
# tile order (`ordered_chain_sum`). Fixed by the grid, never by the rank
# count; a tile's squares are 4096 (n_occ + n_vir) doubles beside the
# (naux, n_occ + n_vir) sum.
DAVIDSON_DIAGONAL_TILE = 4096

# Bohr within which an explicit set of ISDF shell radii counts as the shipped
# table row for the same (element, basis, auxbasis, counts). Both sides are
# float64 (one read back from the JSON table, one held by the caller), so
# agreement is either exact to the last bit or the two are different grids:
# neighbouring rows differ in the second decimal, and a run-time
# re-optimization onto another local minimum lands 1e-3 Bohr or further away.
# This tolerance absorbs decimal round-tripping and nothing else; it is not a
# statement that two grids this close are interchangeable.
ISDF_RADII_MATCH_TOL = 1e-10

# Bytes of W(i.omega) - I per chunk of the omega -> tau transform of the
# space-time self-energy (`GW.imaginary_time`): the frequencies are folded into
# Wt(i.tau) a chunk at a time, naux^2 doubles a frequency. The chunk is also
# the association of that sum (one GEMM per chunk, added in chunk order),
# which the row-distributed transform keeps, so it is fixed by naux alone and
# never by the rank count.
SCREENED_CHUNK_BYTES = 2 << 30

# Working set, in GB, of one occupied tile of the density-fitted folded
# ADC(2) operator (`eeADC.ee_ri_fold`): the tile holds a handful of
# (n_tile nvir, nocc nvir) doubles-shaped blocks, and its size moves only the
# memory and the GEMM shapes, never a number beyond the summation order.
EE_RI_TILE_GB = 8.0

# Working set, in GB, of one tile of the density-fitted spin-orbit mean field
# (`Base.pyscf.spin_orbit_mean_field`, two_electron='ri-somf'): a block of the
# spin-orbit three-centre integrals or of the fitted occupied half-transform.
# It moves the memory and the GEMM shapes, and the summation order with them.
SOMF_RI_TILE_GB = 1.0

# The two-electron terms of the spin-orbit mean-field operator: 'somf' the
# exact integral pass, 'ri-somf' the same operator with its density side
# fitted in a named auxiliary basis, 'amfi' its one-centre blocks alone.
SOC_TWO_ELECTRON_TERMS = ('somf', 'ri-somf', 'amfi')
# The one-electron operators a run may declare: 'x2c' the exact two-component
# operator, 'breit-pauli' its leading term.
SOC_ONE_ELECTRON_TERMS = ('x2c', 'breit-pauli')

# Spin-component scaling (c_os, c_ss) of the doubles in ADC(2): SCS (Grimme,
# J. Chem. Phys. 118, 9095 (2003); Hellweg, Gruen and Haettig, Phys. Chem.
# Chem. Phys. 10, 4119 (2008)) and SOS (Jung, Lochan, Dutoi and Head-Gordon,
# J. Chem. Phys. 121, 9793 (2004)), the factors of Turbomole's ricc2.
ADC2_SPIN_SCALING = {'scs': (6.0 / 5.0, 1.0 / 3.0), 'sos': (1.3, 0.0)}

# Auxiliary functions per chunk while the occupied/virtual factors of the
# folded ADC(2) operator are transformed from the AO three-index tensor; the
# chunk holds (n_aux_chunk, nao, nao) doubles.
EE_RI_AUX_CHUNK = 128

# ---------------------------------------------------------------------------
# Root finders, static screening, ISDF span and grid identity, reaction-field fit
# ---------------------------------------------------------------------------

# Separable-RI factors on near-null AO combinations (`separable_ri`): the
# relative Coulomb residual of an orbital density against its RI-V fit beyond
# which the factors do not represent it. ISDF_DENSITY_RESIDUAL_TOL selects the
# S-normalized overlap eigenfunctions of `represented_span`, which also drops
# every eigenvalue below ISDF_SPAN_OVERLAP_FLOOR (coefficient norms above
# 1e3); ISDF_ORBITAL_RESIDUAL_TOL refuses a set of orbitals
# (`refuse_unrepresented_orbitals`). Measured on CBP gas aug-cc-pVDZ at
# (24,15,9,3): worst virtual density 1.9 and min eig(A - B) -1.7 Ha.
ISDF_DENSITY_RESIDUAL_TOL = 1e-2

ISDF_ORBITAL_RESIDUAL_TOL = 5e-2

ISDF_SPAN_OVERLAP_FLOOR = 1e-6

# A span held at one count of overlap eigenvectors over a walk
# (`isdf_jk.span_confined`): the factor by which its smallest kept eigenvalue
# may fall under the cut it was counted at, or its largest dropped one rise
# above it, at another geometry before the count no longer fits the cut
# there; beyond it the mean field is warned about and flagged
# 'span_count_strained'.
SPAN_COUNT_STRAIN = 10.0

# A refusal names at most ISDF_REFUSED_ORBITALS_NAMED orbitals, worst first;
# the fitted densities D^T X_mo^2 are summed in tiles of
# ISDF_FITTED_DENSITY_ROWS grid rows.
ISDF_REFUSED_ORBITALS_NAMED = 12

ISDF_FITTED_DENSITY_ROWS = 4096

# A UHF Casida exciton whose charge amplitude chi_a for orbital p has norm below
# this is an M_s = 0 triplet component, which the restricted singlet spectrum
# does not hold: it is dropped from the singlet-only PSD sums (PSD1/5/6/8) so a
# closed shell gives the RHF self-energy (agreement measured at 3e-9 eV on
# water/6-31G). The triplet modes PSD2/4/7/9 keep it, as the spin-orbital eh
# pair does.
UHF_PSD_CHARGE_AMPLITUDE_MIN = 1e-5

# Ha. Scan windows of the quasiparticle root search (`qp_equation.
# find_qp_root`) on a self-energy known pointwise, eps -+ half width: (|eps|
# above which the tier applies, half width). Deeper states have
# larger corrections and their satellites sit further out.
QP_SEARCH_WINDOW_TIERS = ((0.0, 0.5), (1.5, 1.0), (4.0, 2.0))

# The graphical quasiparticle solution of AMS's analytic GW code (moGWmodule
# selfEnergy), which the BSE(2) paper's quasiparticle sequences follow
# (`BSE.second_order_qp`): one scan per orbital over eps_HF -+ h, h set by
# |eps_HF - mu| with mu halfway between the HOMO and the LUMO of the energies
# the poles sit at -- (that depth above which the tier applies, half width
# h), Ha -- and no wider window after it. The points are AMS's
# gwConfig%nOmega, whose default lies outside the pasted module: the paper
# runs' roots sit on the lattice 2h/99/2^k of a 100-point scan, and the
# outputs' self-energy call counts are those of 100 points. Each sign change
# of the scan is bisected until its bracket is within the width (Ha), the
# steps at most, and AMS keeps the bracket's midpoint (its eps and maxiter).
AMS_QP_WINDOW_TIERS = ((0.0, 0.5), (1.5, 1.0), (4.0, 2.0))
AMS_QP_GRID_POINTS = 100
AMS_QP_BISECTION_WIDTH = 1e-4
AMS_QP_BISECTION_STEPS = 30
# Elements of one (frequency x pole) block of a broadened pole sum evaluated
# on a grid (`BSE.second_order_qp.pole_sum`): 32 MB of doubles.
QP_POLE_SUM_BLOCK = 1 << 22

# Floor on |Z| below which the periodic root scan (`pbc_self_energy.
# qp_energy_g0w0`) counts a root as a pole artifact (Z -> 0 beside a pole of
# Sigma_c) when it reports how many roots a metal's band has. Not a
# quasiparticle threshold: that is QP_WINDOW_Z_MIN.
PBC_QP_Z_MIN = 0.05

# Ha. Bisection tolerance of the periodic root scan's sign changes.
PBC_QP_ROOT_TOL = 1e-10

# Periodic GW and RPA (Periodic/):
# PBC_RPA_NFREQ: Gauss-Legendre points of the periodic dRPA frequency
#   quadrature (RI-V and THC routes).
# PBC_ISDF_CHOLESKY_STOP: the pivoted Cholesky point selection stops once the
#   largest Schur-complement diagonal falls to this times the first.
# PBC_ISDF_REGULARIZATION: ridge on the ISDF normal equations, relative to
#   trace(Z)/n. Z is Hermitian PSD by construction but is deliberately driven
#   towards rank deficiency -- more interpolation points means a better fit AND
#   a worse-conditioned Z -- so the solve is regularized rather than assumed
#   safe.
# PBC_KERNEL_NEGATIVE_TOL: a Coulomb kernel value below -this times
#   max(its largest, 1) is negative and refused (it would make V^q indefinite).
# PBC_METRIC_EIG_FLOOR: an eigenvalue of the RI-V Coulomb metric below -this
#   times the largest is negative and refused; one below +this times the
#   largest is a linear dependency of the auxiliary basis and is dropped.
# PBC_K_HEAD_TOL: |k| below which the 2pi/k head is replaced by its
#   Brillouin-zone-cell average.
PBC_RPA_NFREQ = 32

PBC_ISDF_CHOLESKY_STOP = 1e-10

PBC_ISDF_REGULARIZATION = 1e-10

PBC_KERNEL_NEGATIVE_TOL = 1e-10

PBC_METRIC_EIG_FLOOR = 1e-10

PBC_K_HEAD_TOL = 1e-8

# Occupation-weighted response (`pbc_occupations`): pairs whose occupation
# difference falls below PBC_OCCUPATION_THRESHOLD carry no useful weight and
# would contribute a zero row to A - B (0/0 for a degenerate pair), so they are
# dropped; measured cost on a Li monolayer: 0.0008% of the weight. Occupations
# are integer when every mo_occ is within INTEGER_OCCUPATION_TOL of 0 or 2.
PBC_OCCUPATION_THRESHOLD = 1e-4

INTEGER_OCCUPATION_TOL = 1e-8

# k-mesh symmetry (pbc_symmetry): an operation is used only if its AO rotation
# carries every overlap S^k onto S^{Sk} to this; Si gth-dzvp meets it at 4e-11,
# the precision of the lattice sums.
KMESH_SYMMETRY_TOL = 1e-8

# A walk step whose evaluation raises `StepFailed` is retried from the last
# accepted geometry with the radius times WALK_STEP_SHRINK, by the Cartesian
# walker and by geomeTRIC alike; below WALK_TRUST_MIN_BOHR (Bohr, the norm of
# the 3N-vector step) the radius has collapsed and the walk stops.
WALK_STEP_SHRINK = 0.25

WALK_TRUST_MIN_BOHR = 2e-3

# A walk that reaches its iteration cap while every one of its last
# WALK_DESCENDING_STEPS evaluations lowered the energy ran out of steps on the
# way down (a soft mode), it did not stall: it is flagged
# 'walk_budget_exhausted_descending' instead of 'walk_not_converged', and a
# relaunch resumes it from its checkpoint with a fresh budget.
WALK_DESCENDING_STEPS = 5

# A trial step refused because a frozen orbital group MIXED with orbitals
# outside it (`ConventionsLost` naming them) is not a step too long: the walk
# refreezes the conventions at the last accepted geometry with those orbitals
# absorbed into the group and retries the step at the same radius; a refusal
# of that retry, before any step is accepted, refreezes again and retries at
# WALK_STEP_SHRINK times the radius. At most WALK_CONVENTION_REFREEZES_MAX
# such refreezes per walk; past them, or when absorbing grows nothing, the
# refusal is an ordinary rejected step. A refreeze that moves the energy at
# the last accepted geometry by more than REFREEZE_TOL_MEV is a new surface,
# not the old one continued: the walk starts a new round there (the walk's
# starting radius and Hessian), at most WALK_CONVENTION_REFREEZES_MAX rounds;
# a jump past them ends the walk, flagged (`optimize`).
WALK_CONVENTION_REFREEZES_MAX = 4

# The walk's step cap and its trust radius (Bohr, the norm of the 3N-vector
# step). The first step is taken on a guessed Hessian, and a longer one can
# carry a quasiparticle root far enough that the root followed from the last
# geometry is no longer the one of largest weight.
WALK_MAX_CYCLE = 50
WALK_TRUST_BOHR = 0.1
WALK_TRUST_MAX_BOHR = 0.5
# ... and those of a mean-field ground state's own relaxation
# (`optimize.relax_ground_state`): no quasiparticle root to carry, so the
# first step may be as long as a ground-state optimizer takes
WALK_GROUND_MAX_CYCLE = 100
WALK_GROUND_TRUST_BOHR = 0.3

# Largest relative error of the auxiliary representation of the reaction field
# a solvated run accepts: || G_fit - G || / || G || over the pair densities of
# the SOLVENT_RI_PROBE_ORBITALS highest occupied x lowest virtual orbitals, G
# the cavity potential of a pair density and G_fit that of its Coulomb fit
# (`SolventScreening.fit_residual`). vtilde_PQ itself is the exact cavity
# contraction; the residual is the fit's missing tail on the cavity, and it
# converges with the auxiliary set's diffuse functions (an even-tempered set
# reaches the exact contraction to 0.02 meV). Measured, IEF-PCM toluene,
# PBE0, static-W BSE: the basis's own -ri set gives 3.9-6.1% at cc-pVDZ
# (water 6.1%: S1 +10.0, T1 -4.7, dEST +14.6 meV; formaldehyde and planar
# DMABN: <= 1.3 meV) and 1.4-1.5% at aug-cc-pVDZ (<= 5 meV); cc-pvdz-ri on
# aug-cc-pVDZ gives 12.6-16.8% and 20-44 meV.
SOLVENT_RI_RESIDUAL_MAX = 0.08

SOLVENT_RI_PROBE_ORBITALS = 20

# Turning rate (rad per Bohr of one nuclear coordinate) above which an atom's
# covariant ISDF frame is reported (`separable_ri.frame_turning_record`). The
# rate is 1/gap of the atom's neighbour-tensor eigenvalues times its slope:
# 0.3-3 rad/Bohr on ordinary atoms (water 0.9, DMABN twisted amine N 3.0),
# 16.2 on DMABN's planar amine N and 18.9 on the ladder formaldehyde's carbon,
# where turning frames made the GH Hessian 2.7 percent asymmetric. Reported,
# not refused: Hessians and walks freeze the frames (`isdf_jk.FrozenFrames`).
FRAME_TURNING_RATE_BAR = 5.0

# The upfolded BSE's non-symmetric Davidson: residual norm, cycle cap, the
# floor on |theta - H_ii| of the diagonal preconditioner, and the norm below
# which a new direction counts as already spanned.
UPFOLDED_BSE_DAVIDSON_TOL = 1e-7

UPFOLDED_BSE_DAVIDSON_MAX_CYCLE = 100

UPFOLDED_BSE_PRECOND_FLOOR = 1e-8

UPFOLDED_BSE_LINDEP_TOL = 1e-8

# Relative imaginary part (|Im| / max(1, |Re|max) Ha) above which a returned
# upfolded-BSE root is complex: the dynamical BSE has no real solution there.
UPFOLDED_BSE_IMAG_TOL = 1e-6

# Orbital-energy separation (Ha), at the geometry the explicit set is decided
# at, below which neighbouring members on one side of the gap share a
# subspace of the quasiparticle Hamiltonian (`ExcitedStateChain(
# qp_hamiltonian=True)`), frozen with the set. Generous: H is invariant to
# rotations inside a subspace, so a pair that later crosses keeps a smooth
# surface, and one that never mixes keeps its own corrections to second order
# in Sigma_pq / gap. DMABN/cc-pVDZ LUMO and LUMO+1 are 0.43 eV apart at R0
# and cross on the S1 walk.
QP_HAMILTONIAN_WINDOW = 0.03

# Broadening (Ha) of the off-diagonal elements of the quasiparticle
# Hamiltonian over an energy window (`QPNumerics.offdiagonal`): each is taken
# as Re Sigma^c_pq(E_p + i eta), the diagonal roots at eta = 0. A far orbital's
# root lies among the satellites, where an element at eta = 0 can sit on a
# pole of the model; 0.1 eV removes that (water aug-cc-pVDZ, LRC-wPBEh: max
# |H_vv| 11.7 eV at eta = 0, 0.8 eV at 0.1 eV) and moves the lowest singlet
# and triplet of DMABN by under 5 meV between 0.05 and 0.2 eV.
QP_OFFDIAGONAL_ETA = 0.1 / HARTREE_TO_EV

# The default energy window (Ha) of the off-diagonal quasiparticle elements
# (`QPNumerics.offdiagonal`): orbitals with |eps - mu| below it, mu mid-gap.
# An orbital the pole model does not carry takes its elements on poles fitted
# to its own diagonal contraction; against explicit residues those are right
# to a median 26 meV per element within 20 eV and off by a median 337 meV
# (2.1 eV at most) beyond, and more poles do not mend it (DMABN cc-pVDZ,
# LRC-wPBEh, 256 members to 2 Ha). The window is cut at 20 eV, and a wider one
# asked for is warned about.
QP_OFFDIAGONAL_CUT = 20.0 / HARTREE_TO_EV

# The switched pair coupling of the quasiparticle Hamiltonian
# (`QPNumerics.switch`): (Delta1, Delta2) in Ha. Two units on one side of the
# gap (a group, or one orbital alone) take their off-diagonal elements at the
# own roots scaled by s(Delta), Delta their quasiparticle gap: 1 below Delta1,
# 0 above Delta2, a quintic smoothstep between (C2). A pair that comes close
# only along a walk is then coupled and matched as one unit before it mixes;
# far apart the diagonal roots are untouched.
QP_SWITCH = (0.03, 0.1)

# The quasiparticle Hamiltonian of one subspace solved to self-consistency
# (`sum_over_poles.subspace_hamiltonian`): the largest element (Ha) of the
# residual e0 + Sigma^c[H] - H at which the Newton takes its last step, and
# the cap on its steps (from the frozen seed one or two steps suffice).
QP_SUBSPACE_TOL = 1e-13

QP_SUBSPACE_MAX_ITER = 200

# The IR grids of a Dyson equation on the imaginary axis (`GW.dyson.ir_grid_rule`):
# omega_max = IR_OMEGA_MAX_FACTOR x (largest |eps - mu| + largest transition),
# beta = IR_BETA_GAP_FACTOR / smallest |eps - mu|, and the Matsubara sampling
# widened to reach about IR_MATSUBARA_REACH x omega_max, the IR size estimated
# from above by IR_SIZE_GUESS (measured on Ne/cc-pVDZ: beta at 100 / min|eps - mu|
# and a reach of 1.12 make the self-consistent cycle diverge).
IR_OMEGA_MAX_FACTOR = 3.0

IR_BETA_GAP_FACTOR = 25.0

IR_MATSUBARA_REACH = 6.0

IR_SIZE_GUESS = 100

# The window quasiparticle equation (`Solvers.qp_equation.solve_window_qp`):
# the eigenvalue of M(w) = F[D] + Sigma_c(w) on a window of levels followed by Newton
# until a step is below QP_WINDOW_ROOT_TOL (Ha), at most QP_WINDOW_MAX_ITER
# steps; a step longer than QP_WINDOW_STEP_CAP (Ha) is halved, which keeps the
# eigenvalue on its level across the poles near the start.
QP_WINDOW_ROOT_TOL = 1e-11

QP_WINDOW_MAX_ITER = 100

QP_WINDOW_STEP_CAP = 0.05

# The window of that equation (`QPNumerics.matrix_levels`, `matrix_valence`):
# the eigenvectors of F[D], FOV_WINDOW_LEVELS levels on either side
# of the gap, the occupied ones only within FOV_VALENCE_WINDOW_HA (Ha) of the
# mid-gap mu, so that no core level enters.
FOV_WINDOW_LEVELS = 8

FOV_VALENCE_WINDOW_HA = 3.0

# The two choices of the quasiparticle problem on the window: the reference
# (`QPNumerics.f_ov`) 'none', the route's own orbitals with Sigma_x - v_xc, or
# 'rotated', the semicanonical orbitals of h + J - K/2 with its ov block f_ov;
# and the static self-energy update (`QPNumerics.static_update`) 'none',
# 'dlin' (F of the linearized density) or 'dyson' (F of the density of the
# Dyson G solved once with Sigma_c).
FOV_MODES = ('none', 'rotated')

STATIC_UPDATES = ('none', 'dlin', 'dyson')

# The grid subspace of the space-time BSE (`IsdfNumerics.subspace`,
# `LinearResponse.space_time_subspace`): the Casida problem projected on the
# pair products u_P(ia) = X_Pi X_Pa of orbitals on space-time points
# P = (r, tau), X_Pi = phi_i(r) e^{e_i tau}, X_Pa = phi_a(r) e^{-e_a tau}.
# ST_SUBSPACE_RATIO is the number of space-time vectors per orbital before the
# dependent ones are dropped (ratio n / len(taus) spatial points of the ISDF
# grid, each at every tau); at 20 about 13 n of them stay, and the HOMO and
# LUMO of octane (cc-pVDZ, GWGammaInf at HF with BSE screening) lie within
# 0.05 meV of the full Casida problem. ST_SUBSPACE_TAUS are the tau values in
# units of 1 / (e_LUMO - e_HOMO).
ST_SUBSPACE_RATIO = 20.0

ST_SUBSPACE_TAUS = (0.0, 0.5, 1.0, 2.0, 4.0)

# The dependent vectors are dropped twice: a pivoted Cholesky factorization of
# the metric S = (Xo Xo^T) o (Xv Xv^T) stops at ST_SUBSPACE_PRUNE_TOL times its
# largest diagonal, and the eigenvectors of the kept metric below
# ST_SUBSPACE_METRIC_TOL times its largest eigenvalue are left out of the
# orthonormal basis (a Cholesky factor of a nearly singular S would amplify the
# near dependence; at 1e-10 instead of 1e-14 the lowest exciton of ethane moved
# by 1.2 eV with every grid point kept).
ST_SUBSPACE_PRUNE_TOL = 1e-12

ST_SUBSPACE_METRIC_TOL = 1e-14

# Precision of the W^1/2-dressed three-index tensor and of the exchange rows of
# the subspace build: 'double', or 'single' (half the memory of the tensor,
# quasiparticle energies moved by a few 1e-5 meV on octane); the metric, the
# Hartree rows, the closing products and the solve stay in double.
ST_SUBSPACE_PRECISIONS = ('double', 'single')

# The spatial points are the pivots of a column-pivoted QR of a random sketch of
# the pair vectors weighted by 1/Delta_ia^2 (Delta^-2 = sum_k w_k tau_k
# e^{-Delta tau_k} on the minimax time grid of ST_SUBSPACE_SKETCH_NODES nodes),
# ST_SUBSPACE_SKETCH_OVERSAMPLE columns per point, drawn from the generator
# seeded with ST_SUBSPACE_SKETCH_SEED, so the same molecule picks the same
# points on every run.
ST_SUBSPACE_SKETCH_NODES = 8

ST_SUBSPACE_SKETCH_OVERSAMPLE = 1.25

ST_SUBSPACE_SKETCH_SEED = 7

# The linearized density of the grid-subspace route (`GW.space_time_vertex`)
# writes every pole denominator as an exponential sum, 1/x ~ sum_k w_k
# e^{-x s_k} and 1/x^2 ~ sum_k w_k s_k e^{-x s_k} (the second for the
# divided differences of the occupied-occupied and virtual-virtual double
# poles), the tabulated minimax time grid of the run's pole range
# (`Base.utils.grids.exponential_sum`): the smallest tabulated size of at least
# ST_SUBSPACE_LAPLACE_NODES nodes that represents both to LAPLACE_SUM_TOL
# relative. At 12 nodes the tables reach 7e-8 on octane's range (cc-pVDZ, 1 to
# 28 Ha) and 6e-7 on water's (1 to 49 Ha); a sum of 4e-6 moved water's one-shot
# energies by less than 1e-6 eV. A range 500 wide takes 18. The table replaces
# a nonlinear fit whose optimizer stopped at platform-dependent node sets, some
# of them cancelling by 1e4: its density moved by 2e-5 eV between two runs.
ST_SUBSPACE_LAPLACE_NODES = 12

LAPLACE_SUM_TOL = 1e-6

# A restart of the linearized density reads partial sums only from a run with
# the same pole energies: their sum, smallest and largest must agree to
# CKPT_POLE_RTOL relative. The same points and orbitals reproduce the poles
# only to about 1e-8 relative under threaded BLAS (1.4e-8 measured on
# dodecane over four ranks), and partial sums mixed at that level move the
# density by as little; another point set moves the count or the poles by far
# more.
CKPT_POLE_RTOL = 1e-6

# The orbital gauge of a run that wrote space-time vectors or partial sums is
# carried into a reading run by U = C_old^T S C, block by block (occupied,
# virtual). U is snapped to its signed permutation where it is one to
# MO_GAUGE_SNAP_TOL (the same gauge or flipped signs: unsnapped, its 1e-16
# noise reaches the window Newton and moves a restarted energy by 5e-8 eV),
# and a U that is not orthogonal to MO_GAUGE_ORTHO_TOL (another orbital space)
# is refused.
MO_GAUGE_SNAP_TOL = 1e-8

MO_GAUGE_ORTHO_TOL = 1e-6

# A U that mixes orbitals of different energies is refused as well: the
# vectors and partial sums carry factors of e^{e tau} per orbital, which a
# rotation carries over only within (near-)degenerate levels. The test is
# max |U^T diag(e) U - diag(e)| <= MO_GAUGE_ENERGY_TOL (Ha); degenerate pairs
# split by the SCF convergence (1e-6 Ha) and rotated give 1e-6 at most.
MO_GAUGE_ENERGY_TOL = 1e-5

# A points file of the subspace vectors or a checkpoint of the linearized
# density is read only at the geometry it was written at, every coordinate
# within SUBSPACE_FILE_GEOMETRY_TOL_BOHR (Bohr): a displaced geometry moves the
# poles by less than CKPT_POLE_RTOL long before the vectors are right.
SUBSPACE_FILE_GEOMETRY_TOL_BOHR = 1e-8

# The linearized density of the grid-subspace route prints a progress line at
# most every DLIN_PROGRESS_S seconds (the row blocks done and an estimate of
# the rest), and with a checkpoint path writes its partial sums at most every
# DLIN_CHECKPOINT_S seconds, at a row-block boundary.
DLIN_PROGRESS_S = 300.0

DLIN_CHECKPOINT_S = 1800.0

# The Newton steps a group that stopped above QP_SUBSPACE_TOL takes once more
# to report how far it is from self-consistency (the size of that step, Ha).
QP_SUBSPACE_PROBE_STEPS = 1

# A group of more orbitals than QP_SUBSPACE_DENSE_MAX is solved without its
# n^2 x n^2 Jacobian: Newton's equation (1 - J) dH = residual by GMRES on the
# operator J (batched products over the poles, QP_SUBSPACE_POLE_CHUNK at a
# time, each rank taking its share of the poles), to the relative residual
# QP_SUBSPACE_GMRES_RTOL, restarted every QP_SUBSPACE_GMRES_RESTART
# iterations, at most QP_SUBSPACE_GMRES_MAXITER restart cycles. The fixed
# point is the same one: the Newton residual the iteration stops on is exact.
# A group of at most QP_SUBSPACE_DENSE_MAX orbitals takes the dense solve.
QP_SUBSPACE_DENSE_MAX = 24

QP_SUBSPACE_GMRES_RTOL = 1e-11

QP_SUBSPACE_GMRES_RESTART = 64

QP_SUBSPACE_GMRES_MAXITER = 100

QP_SUBSPACE_POLE_CHUNK = 256

# The QP-set reverse pass (`gradients.gwbse.qp_space_time.QPSetPass`) joins each
# state's B_p_bar terms in frequency order (`ordered_sliced_sum`, two
# collectives of every rank per sum). Consecutive states of one slice owner are
# summed together as one stacked sum, up to this many GB a rank (the busiest
# rank's share of their terms, stacked, sliced and packed, and the sums), so one
# sum carries several states: fewer collectives, the same additions and bits.
QP_CHAIN_BATCH_GB = 0.5

# Ranks a contour-deformation frequency of the QP set's forward pass is shared by
# (`gradients.gwbse.qp_space_time.forward_team`): each slice passes to one member of
# each team alone, so a rank receives 1/team of the slices and factorizes team times
# as many frequencies. A layout choice: who computes each (pair, frequency) entry,
# never what it is. 4 balanced the slice traffic against the extra factorizations
# and chi0 copies for a 71-atom emitter on aug-cc-pVDZ at 32 and 64 ranks.
QP_FORWARD_TEAM = 4

# Interior samples of an interval between neighbouring poles that no bound
# certifies as holding exactly one root (`qp_equation.PoleSum`): a negative
# fitted amplitude at one of its ends, or negative ones nearby strong enough
# to bend f. The sign of f next to a pole is known from its amplitude, and a
# turning point of f between two samples is located on the closed-form slope,
# so the 0 or 2 crossings an interval with mixed-sign amplitudes holds are
# found. An unbounded outer interval is sampled on QP_GRAPHICAL_N_OMEGA points.
QP_POLE_INTERVAL_SAMPLES = 3

# The pole-aware grid scan of a self-energy known only pointwise
# (`qp_equation.SampledEquation`: contour deformation, analytic continuation).
# f = w - eps - Sigma rises with slope >= 1 between the poles of a
# positive-weight Sigma, so a grid cell whose secant slope is below
# QP_SCAN_SECANT_MIN hides a pole, and with it possibly a root beside it with
# no sign change at the cell's ends; such a cell is halved, at most
# QP_SCAN_SPLIT_DEPTH times, until the sign changes show.
QP_SCAN_SECANT_MIN = 0.5
QP_SCAN_SPLIT_DEPTH = 6
# Two roots of one scan cell closer than this many refinement tolerances are
# one root refined twice: a cell split around a satellite
# (`SampledEquation.solve`) keeps the root solved first and drops its copy.
QP_SCAN_ROOT_SAME = 10.0
# A followed root whose window holds no quasiparticle while the sum rule
# says one is missing: the satellite cells nearest it scanned finer for the
# root a pole hid beside it (`SampledEquation._hidden_beside`), at most this many.
QP_SCAN_HIDDEN_CELLS = 3
# The scan's points per window are QP_GRAPHICAL_N_OMEGA whether f has a
# closed-form slope or not. A cell must not hold a root, a pole and a second
# root, which show as one sign change: 40 points (25 mHa cells) lost the
# Z 0.54 root of water/cc-pVDZ's orbital 15 1.80 Ha up to its Z 0.37 partner
# 20 mHa away, which 150 points resolve.
# The pole strengths of every root of a positive-weight Sigma sum to one, so
# once the weights a scan window has refined leave no more than the largest of
# them for the brackets not yet refined, those cannot hold a larger weight and
# are passed over (`qp_equation._weighed_roots`). QP_WEIGHT_SUM_SLACK is the
# margin kept on that sum against the quadrature's error in each Z.
QP_WEIGHT_SUM_SLACK = 1e-3

# Width of the energy bins whose median correction is one knot, eV; probes
# within one bin of the window edge are left to the edge's explicit root.
OUTSIDE_CURVE_BIN_EV = 1.0

# Largest excursion, eV, of the curve's spline beyond the values of the two
# knots bounding an interval, read at the members' eigenvalues; a curve past it
# is kept, warned about and flagged at build time. Measured on the reference curves of LRC-wPBEh
# ISDF-K/cc-pVDZ: formaldehyde 0.046 (gas) and 0.005 eV (toluene), DMABN 0.15
# (gas) and 0.20 eV (toluene), all on the virtual side.
OUTSIDE_CURVE_OVERSHOOT_EV = 0.5

# Length, eV, over which the outside curve's tail past its outermost knot
# saturates: Delta = y_end + s_end * L * tanh(u / L), u the distance past the
# knot. Past the knots the curve has no data, so it holds the end value, as the
# tiers hold the nearest explicit correction, and leaves it by at most
# |s_end| * L; one bin (OUTSIDE_CURVE_BIN_EV), the knots' own resolution. The
# linear tail it replaces carried benzene-TCNE/cc-pVTZ's end slope -2.9 over
# 300 eV of virtuals (Delta -981 eV, 16 members across the window edge).
OUTSIDE_CURVE_TAIL_EV = 1.0

# Orbital energy, Ha, below which an orbital is a core level and no knot of
# the outside curve (qp.curve_core): a core level from a continuation route is
# not reliable data. -2 Ha (-54 eV) lies between the 2s valence of F (about
# -1.1 Ha in PBE0) and every 1s or 2p core of C to Cl (C 1s about -10 Ha).
OUTSIDE_CURVE_CORE_HA = -2.0

# Ritz pairs the Davidson tracks beyond the requested roots, Tamm-Dancoff and
# Casida alike, as max(floor, nroots // divisor). A root whose guess pair is
# dressed far below its own diagonal by couplings to high pairs starts as a
# Ritz value ABOVE the next root up, and a solve that corrects only the lowest
# nroots then converges on that next root instead: formaldehyde/cc-pVDZ
# triplet in toluene, 4 Tamm-Dancoff roots, returned 0.366009 Ha for a fourth
# root at 0.363695 Ha, every residual below 1e-9. A tracked extra pair is
# corrected until it converges or its residual interval lies above the highest
# requested root: theta - |r| for the Hermitian A, theta - r_S for the Casida
# problem, r_S the residual of J S in the metric S = [[A, B], [B, A]].
DAVIDSON_EXTRA_ROOTS_FLOOR = 2

DAVIDSON_EXTRA_ROOTS_DIVISOR = 2

# How a BSE state is followed between geometries beyond its index: by the
# overlap of its Casida vector with the last accepted one ('overlap'), or with
# the one chosen at the walk's first evaluation ('anchor').
ROOT_FOLLOWING = ('overlap', 'anchor')

# Auxiliary gauge of a static W handed to the ISDF BSE: the separable fit's
# symmetric V^-1/2 metric root. pyscf's cderi is L^-1-whitened, an orthogonal
# rotation of the same index, so a W in that gauge has the right shape and is wrong.
SEPARABLE_AUX_GAUGE = 'separable'


# Relative truncation of the IR singular values (Shinaoka et al., Phys. Rev. B
# 96, 035147 (2017)) for the molecular imaginary-axis grids: the IR transforms
# of `TimeFrequencyGrid.ir`, the default `IRBasis` and the finite-temperature
# Pade cap `ir_continuation_order`. Fits land near this accuracy.
IR_EPS = 1e-10

# Relative to max |a|: the skew part V^T A V - (A V)^T V (and B's) of the
# Casida Davidson's projected blocks that a symmetric block action leaves.
# Measured at most 8.8e-16 on water and benzene/cc-pVDZ (ISDF and DF, BSE,
# TDHF, RPA, one and three ranks); a grid reduction one row off its block
# leaves 1.2e-2 to 0.46 and roots converged 0.19 Ha low.
DAVIDSON_ACTION_SYMMETRY_TOL = 1e-8

# What a pin recorded under one BLAS may miss by under another, per quantity
# class (tests/pins.py; bitwise under the recording BLAS). Measured between MKL
# 2025.3, MKL 2021.4 (SSE4.2) and Accelerate.
# Energies, Ha: up to 1.4e-12 (water RPABSESurface[singlet]; mean fields 6e-14
# to 4e-13); a pole strength not read off a continuation holds to the same
# number, dimensionless.
PIN_CROSS_BLAS_BAR = 2e-12

# Forces and gradients, Ha/Bohr: 1.15e-9 to 2.2e-9 on MKL
# (surface_comm 1.15e-9 to 1.82e-9, outside_scissor R0 2.0e-9 to 2.2e-9), and
# 1.04e-8 on OpenBLAS (outside_scissor water, R0 + 0.05 Bohr on atom 0): the fit
# adjoint turns last-bit differences into this, so the bar is twice the
# same-machine ISDF gradient floor.
PIN_CROSS_BLAS_GRADIENT_BAR = 2e-8

# Quantities of an analytic continuation, which amplifies the fit's last
# bits: the Pade route's quasiparticle energy, Ha, and its pole strength Z,
# dimensionless (Z the continuation's derivative; st-pade HOMO Z missed by
# 5.6e-11 water, 2.1e-11 formaldehyde, 5.6e-10 thioformaldehyde).
PIN_CROSS_BLAS_CONTINUED_BAR = 1e-9

# Vectors and orbital coefficients, after sign alignment, under another BLAS
# than the one a pin was recorded on; dimensionless.
PIN_CROSS_BLAS_VECTOR_BAR = 1e-10

# Roots and matrix elements under another BLAS, Ha; it holds the GWGammaInf
# vertex self-energy's 1.2e-10 miss.
PIN_CROSS_BLAS_ROOT_BAR = 2e-10

# Two computations of one number on the recording machine (two solves, two
# routes, a run and an archived tree's run) are not bitwise: a BLAS reduction
# taken in another order reproduces only to an ulp (1.1e-16 Ha, one ulp of a
# 0.689 Ha operand, measured in one run in five). They are held
# to this many ulp of the larger of their magnitude and one unit (`same_bar`
# of tests/pins.py): the unit floor because a
# difference of O(1) operands keeps their ulps, not its own. 8 ulp: a few
# roundings of a reduction, far below every class bar (2e-12 Ha at its least).
PIN_SAME_ULPS = 8

# Two Davidson solves of one problem (two rank splits) each sit within their
# residual |r| <= conv_tol of an eigenvalue (Weyl: some eigenvalue lies within
# |r| of a Ritz value), so their roots differ by at most this many conv_tol.
PIN_DAVIDSON_ROOT_FACTOR = 2


# ---- the gradient and property layer: one Numerics object, the conventions,
# the refreeze outer loop and the rate table

# The three sublevels M = -1, 0, +1 of a triplet. A crossing that STARTS in a
# triplet (RISC, T1 -> S0) averages its rate over them, thermalized when the
# zero-field splitting is far below kT, so it carries |V|^2 / 3 where the sum
# over the final sublevels gives ISC the whole |V|^2.
TRIPLET_SUBLEVELS = 3

# The ISDF fit's choices (`IsdfNumerics`): the angular cutoff of the second
# index of its test co-densities, its pair screening and its Tikhonov shift.
ISDF_FIT_L_MAX_SECOND = 2

# Pair-screening threshold: a test co-density is dropped when its peak
# amplitude anywhere on the interpolation grid falls below this times the
# global maximum. It is what makes the pair count linear in system size.
#
# NOT a Schwarz bound, and it does not read as an accuracy target. A screened
# pair is not set to zero in the result -- the factorization is dense in the
# pair index, so it still returns a value there, just one no equation
# constrained. So the threshold is a statement about which CONSTRAINTS are
# redundant, and the failure is a cliff rather than a slope. Measured on
# benzene and naphthalene at cc-pVTZ, fit error relative to 1e-10:
#
#     1e-06   1.00x        76% / 58% of columns kept
#     1e-05   1.37x/1.97x  65% / 47%
#     1e-04    102x/136x   45% / 29%
#
# 1e-06 is free -- identical to four figures, and the BSE roots move under
# 0.03 meV at cc-pVDZ against the ~5 meV the grid itself contributes. There is
# nothing to harvest past it, so do not tune this looking for more.
ISDF_FIT_PAIR_TOL = 1e-6

# Their eq 9 regularization, "a reasonable parameter for double precision".
# Delesma, Golze and Rinke, reimplementing this in FHI-aims, report that "the
# inversion is numerically stable without L2 regularization" -- so derive 0.0
# (`Numerics.derive`) if the balanced Gram matrix is well conditioned for your
# grid, and compare.
ISDF_FIT_REGULARIZATION = 4e-7

# Geometries whose evaluation a surface retains (`gradients.evaluation`): the
# mean field, the forward pass, the roots and, once asked, the force. A walk
# holds its accepted geometry and the trial step beside it, and every later
# question about either -- the record's energy, the ground state there, a
# root-following match -- reads the same SCF and the same roots. Only the
# newest geometry keeps its forward pass whole; the older keeps its roots.
EVALUATION_CACHE_SIZE = 2

# What a mean field along a GEOMETRY OPTIMIZATION is converged to: the energy
# test at its rounding floor, and an orbital gradient whose bias on the force
# (about ten times |g| through the orbital response) is four decades under
# GEOM_OPT_CONV's residual. A quantity that feeds a finite difference
# (a numerical Hessian, a displaced spin-orbit element) keeps
# SCF_DIFFERENTIABLE_GRAD_TOL.
SCF_OPTIMIZATION_CONV_TOL = SCF_ENERGY_CONV_TOL
SCF_OPTIMIZATION_GRAD_TOL = 1e-8

# What the mean field of an S0 Hessian is converged to -- the analytic
# Hessian's density-fitted twin, the displaced forces of a numerical one: the
# run's own orbital-gradient threshold where it is tighter, else this, the
# force ceiling SCF_GRAD_TOL. SCF_DIFFERENTIABLE_GRAD_TOL lies below what DIIS
# reaches on augmented double-zeta bases with density-fitted J and K on XC
# grid 4 (the orbital gradient stalls between 4e-11 and 8e-11, in a continuum
# alike, where the reaction field's re-convergence is then refused), so a
# Hessian held to it could not be taken there at all.
HESSIAN_SCF_GRAD_TOL = SCF_GRAD_TOL

# Cycle cap of a production mean field (`photophysics.chain`); the PCM
# re-convergence copies it.
SCF_MAX_CYCLE = 200

# (conv_tol, conv_tol_grad) of a mean field converged only to start another:
# the gas-phase SCF whose density starts the continuum's SCF
# (`distributed_df.scf_prelude`). Only its density is used, and the continuum's
# SCF converges to its own thresholds from it. Measured on CzBN1 (71 atoms,
# LRC-wPBEh/aug-cc-pVDZ, density fitted, XC grid 4, IEF-PCM toluene, 8 ranks):
# the gas SCF takes 9 cycles instead of 43 and the continuum's 37 instead of
# 36, with E0 and S1 within 6e-12 Ha. Without a gas SCF (the continuum's from
# the minimal-basis guess) the continuum's took 43.
SCF_PRELUDE_TOL = (1e-6, 1e-3)

# pyscf's exchange-correlation integration grid level of every production
# Kohn-Sham mean field (`ScfNumerics.xc_grid`). On pyscf's default level 3, LRC-wPBEh
# steps the Kohn-Sham orbital energies by up to 1.2e-7 Ha between geometries
# 2.5e-4 Bohr apart (not E_KS), which G0W0 carries into every quasiparticle
# energy and excitation energy; level 4 is smooth there (third differences of
# eps_QP 1.7e-11 Ha, as level 5's) and costs DMABN/cc-pVDZ +1% per SCF and +6%
# per force, against 2.1e-5 Ha/Bohr and 3.3e-6 Ha off level 5 on level 3,
# 6.5e-6 and 1.3e-7 on level 4. A record written before the field existed
# was on level 3 (`Numerics.from_record`).
XC_GRID_LEVEL = 4
# The level of a record that names none: pyscf's default, which every mean
# field was built on until the field existed.
XC_GRID_LEVEL_UNRECORDED = 3

# How many of the largest |H_ixjy - H_jyix| a refused finite-difference
# Hessian lists, with their atom/axis pairs, in the asymmetry.json it leaves.
HESSIAN_ASYMMETRY_WORST = 10

# A followed state whose best overlap falls below ROOT_FOLLOW_WEIGHT_MIN is
# searched for again among this many times the roots (at most the whole pair
# space); found nowhere, the step is refused rather than continued on another
# state.
ROOT_FOLLOW_RESOLVE_FACTOR = 2

# Orbital-energy separation (Ha) below which neighbouring orbitals count as one
# degenerate block (one separation for both uses). A quasiparticle
# window is widened so it never cuts one, since inside a degenerate subspace a
# single orbital is no smooth function of the geometry. And, at the geometry the
# explicit set is decided at, neighbouring members of the set closer than this
# form a block carrying ONE correction, the mean of its members'
# eps^QP_p - eps_p, frozen with the set -- for true degeneracies only
# (QP_BLOCK_CORRECTION_TOL): orbitals merely close in energy have corrections of
# their own, and averaging them moves each by half their difference
# (formaldehyde/cc-pVDZ HF orbitals 12/13, 4.2e-3 Ha apart, corrections 370 meV
# apart: SOP - AC -188/+185 meV averaged, -3.0/+0.3 meV each on its own).
QP_DEGENERACY_TOL = 1e-4

# A BAR, not a choice: the spread (Ha) of the
# members' own corrections eps^QP_q - eps_q, at the reference geometry, within
# which a QP_DEGENERACY_TOL block is a true degeneracy and shares one
# correction; an accidental near-degeneracy has corrections of its own
# (PXZ-TRZ/aug-cc-pVDZ virtual pairs 1e-4 Ha apart, corrections 30-170 meV
# apart: averaged, SOP T1 moves by -22 meV).
QP_BLOCK_CORRECTION_TOL = 1e-4

# The frozen conventions keyed by orbital identity (`gradients.gwbse.conventions`):
# the least weight an orbital of a displaced geometry must hold in the span of
# the frozen unit (a near-degenerate group, one explicit orbital, or the holes
# and outside orbitals sharing one frozen shift) it is matched to. Between a
# quarter and three quarters mixed with another unit an orbital belongs to
# neither, and its convention is refused, not guessed; with any bar at one half
# two crossing orbitals would only ever swap labels, a step in the surface.
CONVENTION_SPAN_MIN = 0.75

# Kaltak-Klimes-Kresse residual that buys ~0.1 meV on the quasiparticle
# energy. Calibrated on naphthalene/cc-pVDZ at R_Sigma = 486, against the
# ntau -> infinity limit of the space-time HOMO:
#     eta 1.2e-08 -> 1.96 meV     eta 6.0e-10 -> 0.32 meV
#     eta 4.8e-11 -> 0.08 meV     eta 3.7e-12 -> 0.03 meV
# The mapping is empirical -- eta bounds the quadrature, not the self-energy
# it is used to integrate -- so this is a calibrated default, not a bound.
#
# The default of `QuadratureNumerics.tau_target`, the ONE minimax target every
# route sizes an 'auto' tau grid at (`minimax_points_for_accuracy`
# has no second default of its own); the molecular and periodic space-time
# routes read it through `utils.time_frequency`.
DEFAULT_TAU_TARGET = 1e-10

# The space-time self-energy's Pade continuation: its points on the
# Gauss-Legendre frequency grid of scale GL_FREQUENCY_SCALE (Ha), which the
# frequency axis of chi0 shares where its size is given explicitly.
DEFAULT_NPADE = 16

GL_FREQUENCY_SCALE = 1.0

# How the frozen scissor beyond the explicit window is shaped
# (`GW.qp_states.OutsideCurve`): 'tiers' lends each orbital the shift of the
# explicit orbital nearest in energy, a constant; 'curve' gives it Delta(eps_p)
# of a natural cubic spline (C2) through energy-binned analytic-continuation
# corrections of every orbital, anchored on the window edge's own root. On
# PXZ-TRZ/aug-cc-pVDZ
# the virtual corrections above the window run from -0.5 to +7.6 eV and the deep
# occupied average -4.6 eV, where the tiers lend -0.70 and -0.03 eV.
OUTSIDE_SCISSOR_MODES = ('tiers', 'curve')

# Where a member of the explicit set goes when the pole condition
# does not admit it at a fresh reference: 'explicit' keeps it in the set on
# the explicit residues (`qp_space_time.fallback_route`); 'outside' moves it
# out of the set to the frozen scissor beyond the window (`outside_scissor`),
# so no member is ever solved on the real axis. On a 50-atom emitter on
# aug-cc-pVDZ in a continuum the explicit route costs about 1-40 h a member;
# the set carried over a run's surfaces leaves the pole condition by 10-30
# orbitals at the window's two edges (reach 1.01-1.2).
QP_BEYOND_REACH_MODES = ('explicit', 'outside')

# The Casida eigensolvers a surface may ask for; 'auto' is the memory rule
# (`LinearResponse.casida.solver_choice`).
BSE_SOLVERS = ('auto', 'dense', 'davidson')

# Unit-vector guesses per requested root. One each is what a diagonal-dominant
# argument suggests, and it silently returns the WRONG STATES whenever the
# smallest orbital-energy differences are degenerate. A unit vector in the
# occupied-virtual pair basis carries a definite pair symmetry and both A and B
# are block diagonal over it, so the Davidson subspace never leaves the irreps
# its guess started in: it converges, to `nroots` roots that are not the lowest
# ones. benzene/cc-pVDZ RPA at nroots=5 puts a degenerate quartet plus half of
# the next degenerate pair in the guess and returns
#     0.483476 0.519125 0.523487 0.570116 0.570117
# against a true lowest five of
#     0.483476 0.519125 0.519134 0.523487 0.553819
# -- with converged True on all five. So `converged` does not catch this; only
# a better-spanning guess does, and the two fixes are independent.
#
# Over-requesting is a heuristic, not a guarantee -- it buys directions in more
# irreps, and nothing here knows which irreps the true lowest roots live in.
# Completing the degenerate set alone is NOT enough (measured: six guesses on
# that benzene case still miss the fifth root); 2x plus completion is. A result
# worth trusting is worth repeating at a raised `guess_factor`.
DAVIDSON_GUESS_FACTOR = 2

# A Marcus-Levich-Jortner rate splits a crossing's reorganization energy
# lambda, taken from the accepting state's energies at the two minima, into the
# Huang-Rhys sum rule sum_k S_k omega_k of the displaced modes and a classical
# remainder lambda - sum_k S_k omega_k. Where the sum rule reaches or exceeds
# the energy-based lambda the harmonic displacement model has failed (a
# torsion projected on Cartesian normal modes inflates S), and the Marcus and
# MLJ rates are refused with both lambdas recorded, never run on a clamped
# remainder. lambda is a difference of two excited-state energies, each
# carrying up to REFREEZE_TOL_MEV of convention drift, so a remainder within
# twice that is not resolved and is refused as well.
RATE_LAMBDA_REMAINDER_MIN_MEV = 2.0 * REFREEZE_TOL_MEV

# Quanta of the effective mode the rate table's Marcus-Levich-Jortner sum
# keeps; the Poisson weight it drops is refused above sqrt(eps) by the rate.
RATE_MLJ_N_MAX = 400

# Default eigenvalue tolerance (Hartree) of an excitation-energy ADC solve
# (`eeADC.solve.solve_ee_adc` and the ADC(2) state model)
EE_ADC_CONV_TOL = 1e-8

# The vertical ee-ADC command line (`eeADC.vertical`): the fold's residual and
# frequency tolerance (Hartree), and its density-fitted SCF's energy and
# gradient tolerances and memory (MB).
EE_ADC_VERTICAL_CONV_TOL = 1e-6
EE_ADC_VERTICAL_SCF_CONV_TOL = 1e-10
EE_ADC_VERTICAL_SCF_CONV_TOL_GRAD = 1e-6
EE_ADC_VERTICAL_MAX_MEMORY_MB = 4000

# The Davidson residual norm of a Dyson-ADC solve with tol=None (`ADC.base`):
# the hand-written operators' and the generated ones'.
ADC_HANDWRITTEN_TOL = 1e-6
ADC_GENERATED_TOL = 1e-8

# FLEX-ADC (`ADC.adc_r_flex`): a resolvent Lanczos grows by FLEX_LANCZOS_BLOCK
# steps, up to FLEX_LANCZOS_MAX_STEPS, until Sigma(w) changes by less than
# FLEX_SIGMA_CF_TOL Hartree over one block; the quasiparticle Newton stops at
# FLEX_QP_NEWTON_TOL Hartree or after FLEX_QP_NEWTON_MAX_ITER steps.
FLEX_LANCZOS_BLOCK = 20
FLEX_LANCZOS_MAX_STEPS = 2000
FLEX_SIGMA_CF_TOL = 1e-10
FLEX_QP_NEWTON_TOL = 1e-8
FLEX_QP_NEWTON_MAX_ITER = 30

# Columns of the identity applied per matmat call when an ISR map is densified
# (`ADC.isr_operator`).
ISR_DENSE_COLUMN_BLOCK = 512

# Elements of one batched spatial trial tensor of the batched ADC apply
# (`ADC.batched_apply`, columns x spatial size): 2**25 doubles = 256 MB, so the
# einsum intermediates, a few times that, stay well inside a task.
ADC_BATCH_ELEMENTS = 2 ** 25

# A channel of up to EE_DBSE2_DENSE_LIMIT singles builds A_eff densely in the
# second-order dynamical BSE pieces (`eeADC.ee_dbse2_pieces`), as the GW
# builder does.
EE_DBSE2_DENSE_LIMIT = 40

# |<S^2> - 3/4| below which an eigenvector of S^2 in a configuration class
# counts as a doublet (`ADC.spin_adapt`).
SPIN_ADAPT_S2_TOL = 1e-8

# |Im omega| above which an EOM-CC eigenvalue is reported as complex (`CC.eom`).
EOM_IMAG_TOL = 1e-6

# GB of MP1 amplitudes (one spin channel, this rank's occupied tiles) that the
# folded ADC(2) operator keeps for the second-order singles block instead of
# rebuilding (kc|ld) in every product; tiles past it are rebuilt each time.
EE_RI_AMPLITUDE_CACHE_GB = 32.0

# Auxiliary functions per chunk of the exchange terms of one folded ADC(2)
# product (`eeADC.ee_ri_fold`), the chunks dealt over the MPI ranks and summed
# in chunk order; never set by the rank count, so neither are the bits.
EE_RI_EXCHANGE_CHUNK = 128
# (chunk, nv, nv) arrays alive in one exchange chunk of a folded product
EE_RI_EXCHANGE_ARRAYS = 3
# (kt, nv, no, nv) arrays alive in one occupied tile of a folded product
EE_RI_FOLD_TILE_ARRAYS = 5
# ... in one occupied tile of the RI transition densities
# (`eeADC.ee_ri_transition`) besides the two doubles of every root, in one of
# their virtual tiles, and in one tile of their ground row's second-order pass
EE_RI_TRANSITION_TILE_ARRAYS = 6
EE_RI_TRANSITION_VIRT_TILE_ARRAYS = 6
EE_RI_TRANSITION_GROUND_TILE_ARRAYS = 16

# The configuration-dependent part of the folded doubles' diagonal, for the
# block solver's seeds: a configuration (i, a) is pulled down by the
# relaxation of its particle, sum_cld (ac|ld)^2 / (w + e_i + e_l - e_c - e_d),
# and of its hole, sum_kld (ki|ld)^2 / (w - e_a + e_k + e_l - e_d). The weights
# are fitted to the exact diagonal of small molecules, singlets and triplets:
# exchange cancels most of the particle term, the hole term holds its weight.
EE_RI_FOLD_DIAG_PARTICLE = 0.5
EE_RI_FOLD_DIAG_HOLE = 1.5
# 1/x = sum_j W_j exp(-t_j x) by the trapezoid rule in ln t (step below, error
# ~exp(-pi^2 / step)), for x from EE_RI_FOLD_DIAG_GAP Hartree to the largest
# doubles energy: the small-t tail is cut where it holds EE_RI_FOLD_DIAG_TAIL
# of 1/x at the largest x, the large-t end where exp(-t x) at the smallest x
# has fallen to exp(-EE_RI_FOLD_DIAG_EXPONENT)
EE_RI_FOLD_DIAG_STEP = 0.75
EE_RI_FOLD_DIAG_GAP = 1e-2
EE_RI_FOLD_DIAG_TAIL = 1e-4
EE_RI_FOLD_DIAG_EXPONENT = 30.0

# The block solver of the folded ADC(2) roots (`eeADC.ee_fold`, method
# 'block'): each trial vector's folded doubles are made at Chebyshev
# frequencies spanning the roots, and A_eff(w) between them is their Lagrange
# interpolant. For a doubles pole D above the window the interpolant's
# relative error is |node_poly(w) / node_poly(D)| <= 2 (h/2)^p / (d - h)^p
# (h the window's half-width, d the distance of its centre to min D); the
# node count is the smallest that puts this times the fold |y A_fold y| under
# EE_FOLD_BLOCK_NODE_TARGET times tol_omega, the fold taken as
# EE_FOLD_BLOCK_FOLD_BOUND times the largest of the start vectors'. The bound
# puts all doubles weight at min D and lies far above the actual error, so the
# target is tol_omega itself; only an exact product at a root's own frequency
# converges it, and that product sees any shortfall.
EE_FOLD_BLOCK_FOLD_BOUND = 2.0
EE_FOLD_BLOCK_NODE_TARGET = 1.0
EE_FOLD_BLOCK_MAX_NODES = 12
# Hartree added on both sides of the roots' first estimates to make the window
EE_FOLD_BLOCK_MARGIN = 1e-2
# Ritz pairs carried above nroots, so the highest asked root is not the edge
EE_FOLD_BLOCK_BUFFER = 2
# residual to which a cold block start solves A_eff at one frequency from the
# seeds before the block (one product per vector): only the states, not the roots
EE_FOLD_BLOCK_AEFF_SEED_RESIDUAL = 1e-2
# times the window may move to roots that left it, each a restart
EE_FOLD_BLOCK_MAX_MOVES = 3
# block iterations before the unconverged roots go to the per-root Newton
EE_FOLD_BLOCK_MAX_ITER = 60
# fraction of tol_residual the subspace model converges to; the rest is left
# to the interpolation error that the exact product at the root sees
EE_FOLD_BLOCK_MODEL_RESIDUAL = 0.5
# A root's error goes as |r|^2 / delta, delta its distance to the eigenvalues
# outside the subspace; the RI driver asks residual sqrt(tol_omega delta) of
# the roots with this delta (Hartree), so their error stays under tol_omega
EE_FOLD_RESIDUAL_GAP = 0.1
# window half-widths beyond the nodes within which a model root is sought
EE_FOLD_BLOCK_BRACKET = 3.0
# norm below which an orthogonalized correction adds nothing to the subspace
EE_FOLD_BLOCK_LINDEP = 1e-10
# Newton/bisection on a model root: steps, and the relative step that ends it
EE_FOLD_MODEL_ROOT_MAX_ITER = 100
EE_FOLD_MODEL_ROOT_STEP = 1e-15

# Herzberg-Teller dipole derivatives (`properties.herzberg_teller`).
# Dimensionless normal-coordinate step of the central difference of the
# transition dipole: Q_k = q_k sqrt(omega_k), so 0.05 is a twentieth of the
# zero-point amplitude 1/sqrt(2) of every mode alike.
HT_FD_STEP = 0.05
# Floor, relative to the largest |mu| at the stencil, below which the
# even/odd test of `dipole_derivative` does not judge a mode: a mode along
# which the dipole does not change at all has nothing to get wrong.
HT_PHASE_FLOOR = 1e-6
# Hartree. Reference roots this close to the followed one are matched with
# it as one subspace by `PhaseTrackedDipole`: over an HT_FD_STEP displacement
# two roots closer than ~27 meV can exchange character, and only their span
# is the same at both geometries.
HT_DEGENERACY_WINDOW = 1e-3

# The Franck-Condon rows (multimode Condon and Herzberg-Teller) share one
# density built from the S1-T1 displacement, whose harmonic reorganization is
# the sum rule sum_k S_k omega_k. A crossing's FC rows are refused when that
# sum rule and the crossing's energy-based lambda (its accepting state's, the
# one the Marcus rows use) differ by more than this factor either way: the
# displacement model then does not describe the crossing. The bar catches a
# failed model (a Cartesian projection of a torsion is off by 3-15x), not a
# quantitative one: in the inverted region a 30% change of lambda already
# moves the classical rate by orders of magnitude.
RATE_FC_LAMBDA_RATIO_MAX = 2.0

# Thermal reach of the state manifold in the rate table, in k_B T: every
# initial state within this of the lowest one at its minimum is Boltzmann
# populated, and every final state up to this above the higher of the initial
# and the lowest final state is a channel (exp(-10) = 4.5e-5).
RATE_THERMAL_WINDOW_KT = 10.0

# How many promoting modes the rate table names for each vibronically
# promoted rate (the Herzberg-Teller part of ISC and RISC, internal
# conversion), largest part first: what a reader needs to see why it runs.
RATE_PROMOTING_MODES_SHOWN = 3

# The largest imaginary frequency, cm^-1, a declared excited-state Hessian may
# carry and still be read as a minimum, at its modulus: one soft rotor or
# torsion (a methyl group, a twisted donor) whose harmonic curvature is noise.
# A larger one, or two, is not a minimum and refuses the file.
HESSIAN_SOFT_IMAGINARY_MAX_CM = 50.0

# meV: how far the zero-point difference ZPE(S1) - ZPE(T1) of time-dependent
# DFT Hessians at their own minima lay from GW-BSE's on DMABN, whose T1 low
# modes disagree between the two; stated with every rate on such T1 modes.
TDDFT_T1_ZPE_UNCERTAINTY_MEV = 12.0

# A Duschinsky Franck-Condon density is a real-time integral (no contour
# shift), whose roundoff floor sits near eps times the band's peak density
# 1/sqrt(2 pi variance). A rate density below this fraction of that peak is
# not resolved: it is kept, warned about (`FCDensityAtRoundoff`) and named in
# the rate chain's numerical flags. 1e-13 is about 450 eps.
RATE_FC_DENSITY_FLOOR_REL = 1e-13

# The Duschinsky guard (`properties.duschinsky.duschinsky_guard`): a pair of
# Hessians and a displacement whose harmonic Duschinsky model does not
# describe the crossing is refused, not run. Three tests per direction:
# - mixing: a soft mode (below DUSCHINSKY_SOFT_MODE_CM, a torsion or a ring
#   pucker) of the initial state may put at most
#   DUSCHINSKY_SOFT_STIFF_WEIGHT_MAX of its J^2 weight on the final state's
#   stiff modes (above
#   DUSCHINSKY_STIFF_MODE_CM, the skeletal and C-H stretches). A rectilinear J
#   between two minima a large torsion apart turns the torsion into the
#   stretches (0.21 on 4-(dimethylamino)benzonitrile S1/T1, TDA-wB97X-D3/
#   def2-SVP). A soft mode at 10 cm^-1 with 1% of its weight on a 3000 cm^-1
#   stretch adds ~12 eV to the band's first moment at 300 K.
# - sum rule: the model's reorganization of the accepting state, K^T W_f^2 K/2,
#   against the accepting state's energy difference between the two minima,
#   within RATE_FC_LAMBDA_RATIO_MAX either way (`photophysics.rates`).
# - first moment: the band's mean vibrational energy <x> (closed form) less
#   the zero-point difference is lambda plus the distortion energy of the
#   frequency change and rotation, sum J_lk^2 (w_f,l - w_i,k)^2 / 4 w_i,k at
#   T = 0. It must lie within DUSCHINSKY_FIRST_MOMENT_RATIO_MAX of the energy
#   lambda either way, so the band is centred near the adiabatic gap plus
#   lambda. The rectilinear model of 4-(dimethylamino)benzonitrile S1/T1
#   puts the distortion energy at 46 eV at 300 K (lambda 0.45 eV).
DUSCHINSKY_SOFT_MODE_CM = 200.0
DUSCHINSKY_STIFF_MODE_CM = 1000.0
DUSCHINSKY_SOFT_STIFF_WEIGHT_MAX = 1e-2
DUSCHINSKY_FIRST_MOMENT_RATIO_MAX = 2.0
# A curvilinear Duschinsky matrix (`properties.curvilinear.
# curvilinear_duschinsky`) is not orthogonal: its singular values measure how
# far the two states' linearizations of the internals disagree (0.70..1.43 for
# 4-(dimethylamino)benzonitrile S1/T1, 0.89..1.12 for ethane with a methyl
# turned by 60 degrees). One outside [bar, 1/bar] is refused: the two minima
# are too far apart for a linear map between their normal coordinates.
DUSCHINSKY_CURVILINEAR_SV_MIN = 0.5
# Modes of the Duschinsky bath below this many cm^-1 are taken out of the
# quantum correlation function and treated as one classical, frequency-
# unchanged displaced block (`properties.duschinsky.split_soft_modes`): their
# reorganization joins the classical broadening, as the low-frequency modes of
# Ulstrup and Jortner, J. Chem. Phys. 63, 4358 (1975) and Jortner, J. Chem.
# Phys. 64, 4860 (1976). Two reasons fix the value. (1) Classical: at 300 K
# (kT = 208.5 cm^-1) a mode at 100 cm^-1 is at kT/2, where the quantum
# correction to its thermal energy, (hbar w / kT)^2 / 12, is 2%. (2) Not
# harmonic: torsions and pyramidalizations below ~100 cm^-1 have barriers
# within a few kT and thermal amplitudes sqrt(kT) / w of tens of degrees, so
# their harmonic frequency CHANGE between two states (a T1 mode at 10 cm^-1
# becoming an S1 mode at 90 cm^-1 in 4-(dimethylamino)benzonitrile, ~1 eV
# of harmonic thermal energy at 300 K) is not data. On that molecule the RISC
# band's first moment less the zero-point shift is 0.76 / 0.53 / 0.52 eV at
# 50 / 100 / 200 cm^-1 (lambda 0.45 eV; 2.21 eV with no classical block). The
# bar is for room temperature: at 77 K (kT = 53.5 cm^-1) a 100 cm^-1 mode is
# not classical and the cutoff is the caller's to lower.
DUSCHINSKY_CLASSICAL_BELOW_CM = 100.0
# The first two cumulants of a Duschinsky band are read off ln G at two short
# times (Richardson, `properties.duschinsky.cumulants_of`). The first step is
# a fixed fraction of the slowest period; a wide band needs a shorter one (its
# expansion parameter is h sqrt(kappa_2), not h omega_min: 4-(dimethylamino)
# benzonitrile's rectilinear RISC band, kappa_1 46.7 eV, reads 4.2 eV at the
# first step). The step is halved until the estimates at h and h/2 agree:
# kappa_1 to this fraction of sqrt(kappa_2), kappa_2 to this fraction of
# itself. A band that agrees at the first step keeps its bits. The bar sits
# above the roundoff of kappa_2, which grows as 1/h^2 (7.6e-8 between the
# first two steps of a narrow 800-3050 cm^-1 band), and far below what the
# grid and the roundoff floor of the rate chain need.
DUSCHINSKY_CUMULANT_TOL = 1e-6
# Halvings of the cumulant step before the estimate is refused.
DUSCHINSKY_CUMULANT_MAX_HALVINGS = 40

# The classical reorganization energies, eV, the effective-mode literature
# assumes instead of computing one (the last rung of the rate chain's
# ablation ladder, `photophysics.rate_chain.ablation_ladder`).
RATE_ASSUMED_LAMBDAS_EV = (0.1, 0.2)

# Coupling-to-gap ratio r of a second-order spin-vibronic path above which the
# rate chain mixes the path state in exactly (the diabatic two-state model)
# rather than to first order: the exact thermal weight of the path state falls
# below second order's r^2 by about 9 r^2, 8% at 0.1
# (`spin_vibronic.mixed_weight`).
RATE_MIXING_RATIO_MAX = 0.1

# Curvilinear displacements (`properties.curvilinear`): a valence angle
# above this many degrees is linear and neither it nor a dihedral through it is
# a primitive (both are undefined at 180 degrees); the directions they would
# span are carried by the Cartesian displacement instead.
CURVILINEAR_LINEAR_ANGLE_DEG = 175.0
# Relative singular-value cut of the mass-weighted Wilson B matrix's
# pseudo-inverse. Its redundant and rigid-body singular values are zero to
# round-off and the smallest physical one is ~1e-2 of the largest.
CURVILINEAR_PINV_RCOND = 1e-8

# Derivative couplings (`gradients.gwbse.derivative_coupling`): two roots closer
# than this (Hartree) have no well-defined pair of eigenvectors, and the
# amplitude term divides by their gap. Refused, as `DIABAT_GAP_MIN` refuses a
# diabat with a neighbour this close.
COUPLING_GAP_MIN = 1e-4
# The amplitude response of a bilinear element between two Casida roots
# (gradients.gwbse.element_derivative): preconditioned conjugate gradients on the
# complement of the roots a solve holds, run to a residual of ELEMENT_RESPONSE_TOL
# times the projected right-hand side's norm in at most ELEMENT_RESPONSE_MAX_ITER
# steps; the preconditioner divides by |d - omega|, d the pair diagonal, floored at
# ELEMENT_RESPONSE_PRECONDITIONER_FLOOR Hartree where omega crosses a pair energy.
ELEMENT_RESPONSE_TOL = 1e-10
ELEMENT_RESPONSE_MAX_ITER = 500
ELEMENT_RESPONSE_PRECONDITIONER_FLOOR = 5e-2

# Vibronic and rate models (`properties.vibronic`, `rates`, `spin_vibronic`):
# every normal mode they read must be a vibration at least this many cm^-1.
# An imaginary mode is a saddle, which has no Franck-Condon density of
# states; a mode below the floor is a rigid-body remnant or a flat direction,
# whose Huang-Rhys factor g^2 / (2 omega^3) has no bound.
VIBRONIC_MODE_FLOOR_CM = 1.0

# The per-root Newton, its seeds and its count check (`eeADC.ee_fold`)
# Hartree: seeds spread by at most this are one level
EE_FOLD_DEGENERATE = 1e-8
# tight seeds: Ritz error |r|^2/gap far below EE_FOLD_DEGENERATE
EE_FOLD_SEED_RESIDUAL = 1e-9
# seeds of M: they only place the seed frequency
EE_FOLD_M_SEED_RESIDUAL = 1e-3
# seeds of A_eff at the seed frequency
EE_FOLD_AEFF_SEED_RESIDUAL = 1e-4
# Hartree: seeds closer than this are re-solved tight
EE_FOLD_SEED_SPLIT = 1e-5
# loosest residual of a Newton step's eigensolve
EE_FOLD_INNER_CAP = 1e-3
# its residual: this times the previous |lambda - omega|
EE_FOLD_INNER_RATIO = 0.1
# Hartree: the count check's correction r / (d - e + shift)
EE_FOLD_CHECK_SHIFT = 0.1
# the count check decides mu against a window, no tighter
EE_FOLD_CHECK_RESIDUAL = 1e-4
# unit vectors on the lowest lifted diagonal beside the random one
EE_FOLD_CHECK_SEEDS = 8
# a state model's warm solves: every this many runs the check's random-vector
# walk as cold (solve_folded full_check), so a crossing state the fold model
# misses is caught within this many calls
EE_FOLD_FULL_CHECK_EVERY = 5
# relative norm left off a span below which a start vector is in it
EE_FOLD_SPAN = 1e-8
# full-vector overlap above which two roots are one
EE_FOLD_DUPLICATE = 0.5
# rounds of the count check before it warns
EE_FOLD_COUNT_ROUNDS = 3
# seconds: an eigensolve reports at most this often meanwhile
EE_FOLD_HEARTBEAT = 600.0
# Hartree: a root this far from the centre rebuilds the images
EE_FOLD_RECENTRE = 0.01
# roots past nroots the Davidson may follow and seeds whole
EE_FOLD_FOLLOW = 2

# The tiled nuclear force of a density-fitted correlated energy
# (`gradients.df_correlation_force_tiled`): GB of one unit of the
# derivative-integral pass (an AO shell block against an auxiliary chunk, a
# few (n_aux_chunk, nao, n_block) arrays), and the auxiliary functions per
# chunk of that pass and of the JK fit's exchange intermediates. Both fix the
# summation order, so neither is ever set by the rank count.
DF_FORCE_BLOCK_GB = 1.0
DF_FORCE_AUX_CHUNK = 256
# Auxiliary functions per block of the orbital-response kernel's J and K
# (Base.pyscf.cphf.ResponseKernel): the blocks are dealt over the
# ranks and summed in block order, so the block, never the rank count, fixes
# the bits.
SCF_KERNEL_AUX_BLOCK = 128
# Basis functions above which the ADC(2)/MP2 state models take the tiled force
# instead of the dense reference (every MO factor and doubles tensor whole).
EE_FORCE_DENSE_MAX_NAO = 150
# Residual (Hartree) to which a root is converged before its force: the force
# is first order in the singles vector's error, the energy second.
EE_FORCE_ROOT_RESIDUAL = 1e-11

# Self-consistent solvation loop (src.environments.solvation_loop)
# largest change of an induced charge between cycles (e)
SOLVATION_LOOP_TOL_Q = 1e-7
# change of the free energy G between cycles (Hartree)
SOLVATION_LOOP_TOL_ENERGY = 1e-8
# cycle cap of one loop
SOLVATION_LOOP_MAX_CYCLE = 30
# Hartree: converged loops of one state from different start charges whose G
# spread more than this are two self-consistent solutions (warned, flagged
# 'solvation_starts_disagree'); far above the loop's own tol_energy, far below
# the tens of meV between two such solutions
LOOP_START_SPREAD = 1e-5
# vectors kept by the DIIS extrapolation of the charges
SOLVATION_LOOP_DIIS_SPACE = 8
# A loop that cannot converge inside its cycle cap stops before it: over its
# last SOLVATION_LOOP_STALL_CYCLES cycles (since its surface was last rebuilt)
# its smallest max|dq| does not fall, or falls at a rate that reaches the
# loop's charge tolerance only after the cap (`solvation_loop.loop_stalled`).
# A scheme-B loop near a 1e-9 e tolerance creeps at 0.8 a cycle (water in
# toluene) and is let run; one held by a discontinuous map (two orbitals
# trading a slot at a tie) does not fall at all, and each of its cycles is a
# GW-BSE evaluation.
SOLVATION_LOOP_STALL_CYCLES = 8
# A loop that stalls so under DIIS goes on with damped steps, q + this times
# (q_new - q), in a fresh DIIS (the old steps dropped), to its cap; it stops unconverged only where it
# stalls again. Half a step takes the oscillation DIIS cycles on (a map
# whose answer overshoots, eigenvalue near -1) to zero and keeps a
# contracting map contracting.
SOLVATION_LOOP_DAMPING = 0.5
# The response of a ground state's solvation loop to a fixed operator h,
# Tr[h dD_0/dR] (src.environments.solvation_loop.loop_response_by_difference,
# any ground state without an analytic response), is the five-point
# difference in lambda of the force of G_eq(S0) with lambda h added to the
# core Hamiltonian, at +-lambda and +-2 lambda, lambda set so that
# max |lambda h| is this (Ha). Water cc-pVDZ in toluene, HF S0 against its
# analytic response: the central difference misses by 3.2e-6 at 1e-3 and
# 8.1e-7 at 5e-4 (relative 5e-5, 1.2e-5, falling as lambda^2), the
# five-point at 5e-4 by 1.6e-9. The loops' residual enters divided by it.
LOOP_RESPONSE_FIELD_STEP = 5e-4
# a walk's G_eq at its minimum and the vertical's at the same geometry, each
# on its own frozen conventions, differing by more than this many loop
# tol_energy is flagged in the photophysics record (walk_vs_vertical_flag)
WALK_VERTICAL_G_FLAG_FACTOR = 10
# The photophysics drivers' loop tolerances (`python -m src.photophysics
# solvated` and the stage pipeline's scheme B, --loop-tol-q / --loop-tol-energy):
# a force of G_eq differenced against its energy at 1e-8 Ha/Bohr needs G to
# 1e-11 Ha
PHOTOPHYSICS_LOOP_TOL_Q = 1e-9
PHOTOPHYSICS_LOOP_TOL_ENERGY = 1e-11
# A walk's loop tied to its gradient (--loop-tolerance gradient-tied,
# SolventNumerics.loop_force_fraction): it stops once its estimated force
# error is at most this fraction of the current gradient.
LOOP_FORCE_FRACTION = 1.0 / 3.0
# A loop tied to its gradient stops only at a cycle whose largest charge change
# max|dq| is at most this (e): its G then lies within ~1e-7 Ha of the loop
# converged from the same start. On the DMABN S1 walk in toluene
# (aug-cc-pVDZ, GW-BSE) an early stop at max|dq| 3.5e-5 / 9.5e-5 / 2.0e-4 /
# 7.9e-4 left G 1.2e-7 / 3.1e-7 / 1.2e-6 / 2.85e-5 Ha above the converged
# loop's, the last the fixed offset the walk stalled on.
LOOP_TIED_Q_FLOOR = 5e-5
# The state solvers a solvation loop drives (an ADC state's roots, the BSE's)
# converge their residual to this fraction of the loop's charge tolerance
# loop_tol_q (`Numerics.solved_for_the_loop`): the charges answer the state's
# density, whose error is linear in the roots' residual, so a looser solve
# leaves the charges moving above loop_tol_q with G long converged.
LOOP_SOLVER_TOL_FRACTION = 0.1
# Largest distance (Bohr) of an atom of an external Hessian file's geometry
# from R0 (`photophysics.stages.ground_modes`): the file prints its
# coordinates to 1e-6 Bohr
EXTERNAL_HESSIAN_GEOMETRY_TOL_BOHR = 1e-5
# Loosest orbital gradient (pyscf conv_tol_grad) a state model's SCF may be
# converged to (src.gradients.state_models): the relaxed density and the
# Hellmann-Feynman force assume stationary orbitals, and both are first order
# in the orbital gradient -- the one ceiling SCF_GRAD_TOL. pyscf's default,
# sqrt(conv_tol), is refused.
STATE_MODEL_SCF_GRAD_TOL = SCF_GRAD_TOL
# Largest max |dm - dm^T| / max(1, max |dm|) of an AO density whose PCM force
# is taken (src.environments.pcm_derivatives.potential_integral_gradient, which
# differentiates the first AO index only and doubles it): a symmetric density
# built in floating point stays some 1e-15 off; a transition density that
# was never symmetrized is off at order 1.
PCM_FORCE_DENSITY_SYMMETRY_TOL = 1e-10
# Norm of the difference below which a PCM object's cached density (and its
# charges) is reused for a force (pcm_derivatives.potential_integral_gradient)
PCM_DM_CACHE_TOL = 1e-10
# The fewest tiles the continuum's surface potential is cut into once it needs
# more than one (src.environments.pcm_factorization.cavity_tiles), whatever the
# rank count:
# the tiles are a function of the cavity and the basis alone, so the reaction
# field is the same bits at every rank count, and up to this many ranks share
# its integrals in a cycle.
PCM_CAVITY_MIN_TILES = 32
# The largest block (GB) of a cavity grid's three-centre integrals, (comp, nao,
# nao, nk) (src.environments.pcm_derivatives.cavity_blocks): every rank holds one
# at a time, in the SCF's surface potential (comp 1, `cavity_tiles`) and in a
# force's continuum terms (comp 3). Fixed, never derived from the free memory,
# so the blocks and the bits are a function of the cavity and the basis alone.
# The flop count does not depend on it; at nao 1090 a force block is 46 cavity
# points.
PCM_CAVITY_BLOCK_GB = 0.5
# The memory (GB) a rank may keep its cavity tiles' potential integrals in
# between the continuum's calls at one geometry
# (src.environments.pcm_factorization): the SCF cycles and the response
# solves evaluate the same (nao, nao, k) tiles in every call, twice per
# cycle. Tiles past the budget are evaluated again each time, so the
# integrals and the bits do not depend on it.
PCM_CAVITY_CACHE_GB = 2.0

# Folded ADC(2) nuclear force (src.gradients.adc.ee_gradient)
# eigenvalue tolerance (Hartree) of the root whose force is taken
EE_FORCE_ROOT_TOL = 1e-12
# Newton steps a force may take to polish a root the call solved more loosely
# on the same operator (ee_gradient.polish_root) before it solves the roots
# afresh instead; from a call's root at 1e-8 two to three are taken.
EE_FORCE_POLISH_STEPS = 8
# A state model's force re-solves its root at EE_FORCE_ROOT_TOL; at the call's
# own field its omega must equal the call's to this many times the call's
# conv_tol, or the force is another state's (ee_state_model, follow='index').
# Water and formaldehyde 6-31G, roots 0-2: at most 1.9e-10 Ha apart at 1e-8.
EE_FORCE_OMEGA_MATCH = 10.0

# Tiled correlation force (src.gradients.df_correlation_force_tiled)
# (kt, nv, no, nv) arrays alive in one MP2 tile: I, D, tau, lambda, a product
DF_FORCE_MP2_TILE_ARRAYS = 5
# ... and in one tile of ee_relaxed_density.tiled_pieces
DF_FORCE_PIECES_TILE_ARRAYS = 14
# ... and in one tile of ee_pair_density.tiled_pair_doubles: two roots' H, w and R,
# their (Z, W) in the doubles' Fock block, the denominator and the temporaries
DF_FORCE_PAIR_TILE_ARRAYS = 16
# ... and in one tile of ee_transition_adjoint.amplitude_adjoint, beside two per weight:
# tau, ts, the two roots' (Z, W), (ts + tau), the denominator, lambda, another tile's
# tau and ts and the temporaries of the index products
EE_TRANSITION_ADJOINT_TILE_ARRAYS = 14
# (chunk, nao, block) arrays alive per unit of an AO shell block
DF_FORCE_BLOCK_ARRAYS = 5

# pdaggerq prints term coefficients rounded to seven decimals (1/576 -> 0.0017361);
# the exact rational is recovered within half a unit of the last printed digit
# (src/CodeGeneration/pdaggerq_interface.exact_coefficient).
PDAGGERQ_COEFFICIENT_PRINT_TOLERANCE = 5.5e-8

# Seed of the random directions solve_symmetric's lowest-k completion adds to
# the start of its solve on the complement of the converged roots.
DAVIDSON_COMPLETION_SEED = 0

# Root following (Solvers.davidson.overlap_pick): two Ritz vectors whose
# overlaps on the followed reference differ by less than this are a tie,
# broken by energy (the roots beyond the reference's rank have overlap ~0).
DAVIDSON_FOLLOW_OVERLAP_TIE = 1e-6

# Generated charged-ADC solves (SingleReference.ADC.sigma_driver): the exact
# k=2 downfold's outer omega iterations, the residual cap of its inner
# Davidson, and the floor on |omega - K2| that keeps a Schur pole off the
# current omega (Ha; the guard keeps the pole's side, warns and flags).
ADC_DOWNFOLD_MAX_OUTER = 50
ADC_DOWNFOLD_DAVIDSON_TOL_CAP = 1e-8
ADC_SCHUR_POLE_GUARD = 1e-10

# Largest raw block of the non-Dyson intermediate-state representation, in
# matrix elements, that `isr_operator.OperatorISR` holds as an array (applied by
# BLAS instead of the generated applies, once per order); classes whose
# diagonal block fits also get their effective states precomputed. 2**27
# elements is 1 GiB of float64: at CO2/aug-cc-pVDZ the 1h and 2h1p classes fit,
# the 3h2p class and its couplings to 2h1p do not.
ISR_DENSE_BLOCK_ELEMENTS = 2 ** 27

# The quasi-boson Z-vector solve (`gradients.gwbse.targets.solve_Z`): its conjugate
# gradient stops at |r| <= QB_Z_SOLVE_TOL max(1, |rhs|) within QB_Z_MAX_ITER
# iterations and is accepted while |mv(z) - rhs| / max(1, |rhs|) stays below
# QB_Z_RESIDUAL_REL; two eigenvalues closer than QB_Z_DEGENERATE_REL times
# their scale are one in its divided differences, and a diagonal below
# QB_Z_PRECONDITIONER_FLOOR preconditions with 1.
QB_Z_SOLVE_TOL = 1e-10
QB_Z_MAX_ITER = 4000
QB_Z_RESIDUAL_REL = 1e-6
QB_Z_DEGENERATE_REL = 1e-12
QB_Z_PRECONDITIONER_FLOOR = 1e-10

# The fragment partition (`src.fragments.partition`): the cycle cap of its Davidsons,
# the iteration cap of its batched conjugate gradient, the Newton steps of its
# pole guard, and the Feshbach oracle's root tolerance (Ha) and step cap.
FRAGMENT_DAVIDSON_MAX_CYCLE = 500
FRAGMENT_CG_MAX_ITER = 2000
FRAGMENT_POLE_NEWTON_STEPS = 30
FESHBACH_ROOT_TOL = 1e-13
FESHBACH_ROOT_MAX_ITER = 100

# The one floor of a finite-difference step ladder's ratio of successive
# differences (Richardson), below which the ratio is not formed.
FD_LADDER_RATIO_FLOOR = 1e-12

# Every route by which a quasiparticle energy of the cubic chain reaches the
# real axis; each consumer takes a named subset of this one vocabulary. The
# contour's residue backends ('explicit', 'laplace'), the pole model ('sop'),
# 'none' (refuse a residue) and 'auto' (a backend decided per geometry), and
# CONTINUATION_ROUTE, the Pade continuation of the space-time Sigma_c(i.omega)
# (`GW.qp_energy.MODE_CONTINUATIONS`), which takes no residues and has no
# adjoint: energies at one geometry only.
CONTINUATION_ROUTE = 'pade'
RESIDUE_ROUTES_ALL = ('explicit', 'laplace', 'sop', 'none', 'auto',
                      CONTINUATION_ROUTE)

# The spin-coupling factors of a spin-orbit element: with |S_ia>, |T^M_ia> the
# orthonormal spin-adapted singles and h the coefficient of sigma,
# <S_I|H_SO,z|T_J,0> = VV - OO and <0|H_SO,z|T_J,0> = sqrt(2) sum h_ia X_ia.
# They play the role sqrt(2) plays in `oscillator_strengths`: the spin
# adaptation's own factor, in the same spatial-orbital normalization. Halving
# them is the sigma/s confusion, and it is invisible to every ratio,
# invariance and route-agreement test.
EXCITED_SPIN_FACTOR = 1.0
GROUND_SPIN_FACTOR = math.sqrt(2.0)

# Davidson guess: two orbital-energy differences closer than this (Ha) count
# as one degenerate set, which the guess then takes whole. pyscf's tdscf uses
# the same value and the same window (`deg_eia_thresh`); the splittings it has
# to absorb are the DF and SCF noise on a true degeneracy, ~1e-5 Ha on benzene.
DAVIDSON_GUESS_DEG_TOL = 1e-3
# Ha. The smallest |d - omega| a Davidson correction or Jacobi-Davidson
# preconditioner divides by: a pair on the Ritz value is not divided by zero.
DAVIDSON_DENOMINATOR_FLOOR = 1e-8

# Polarizable sites: Thole's exponential-damping factor (dimensionless), and
# the separation (Bohr) below which two sites are coincident, which no damping
# can rescue -- a site list with a genuine duplicate is an input error.
THOLE_FACTOR = 2.5874
MIN_SITE_SEPARATION = 1e-6

# Bohr. The box of the single-descent ISDF radius search; every cached and
# shipped grid was searched in it, so their keys depend on it
# (`separable_ri.ELEMENT_R_MAX` is the multi-start box).
SINGLE_DESCENT_R_MAX = 5.0

# Laplace quadrature points of the fused rank>=3 amplitudes in the MP3/MP4
# densities (DensityMatrix drivers, ADC static corrections).
MPN_DENSITY_LAPLACE_NTAU = 6

# Excitation-energy ADC (eeADC): channel sizes up to which a solve is a dense
# diagonalization instead of a Davidson. Below EE_ADC_DENSE_LIMIT, Davidson's
# subspace goes linearly dependent long before it converges (a 59-dimensional
# open-shell sector did); every route honours it. With the fold, the singles
# channel up to EE_FOLD_DENSE_LIMIT builds A_eff densely: n products per Newton
# step against a Davidson's dozen, so only where Davidson would run out of space.
EE_ADC_DENSE_LIMIT = 2000
EE_FOLD_DENSE_LIMIT = 64
# (no, nj, nv, nv) slab blocks one slab of the restricted DF ADC(2) coupling
# kernel holds at once (ee_r_sigma_df; the traced peak of a slab), what
# slab_plan budgets the slab width with.
EE_COUPLING_SLAB_BLOCKS = 11
# (nk, nv, nm) slab blocks one slab of the GW fold's eq 66 kernel holds at once
# (ee_gw_pieces; the traced peak of a slab), what slab_plan budgets the slab
# width with.
EE_GW_SLAB_BLOCKS = 3
# The Laplace grid target of the GW and dBSE2 folds' kernel_laplace:
# max |1 - x sum_t w_t exp(-τ_t x)| on its range scaled to [1, R]
# (time_frequency.laplace_test_error, relative=True), the relative error of every
# p = 1 term; the absolute residual lets terms far above min D drift as R grows.
# The grid is fitted to 1/x only: the p = 2 terms (the derivative image, weights
# w_t τ_t) are not bounded by it, pointwise 2e-9 on [0.3, 8], 8e-9 on [0.3, 40],
# 3.4e-8 on [0.01, 100]; water 6-31G, every vector: <= 1.2e-10
EE_GW_LAPLACE_TARGET = 1e-9

# ---------------------------------------------------------------------------
# src/SingleReference/Parquet/: the parquet approximation of Marie and Loos
# (J. Chem. Phys. 163, 194115 (2025)) as Quack runs it
# ---------------------------------------------------------------------------

# The damping of the two-body loops as evGW means it (GW/evGW.py): the weight
# d of the PREVIOUS reducible vertices, Phi <- (1 - d) Phi_new + d Phi_old, so
# Quack's mixing weight of the NEW vertices, alpha, is 1 - d (exactly, for both
# values here). 0.75 in R_evParquet, R_qsParquet and G_qsParquet (alpha 0.25).
PARQUET_VERTEX_DAMPING = 0.75
# G_evParquet takes the new vertices whole (alpha 1; it still evaluates
# 1 Phi_new + 0 Phi_old).
PARQUET_SO_EV_VERTEX_DAMPING = 0.0
# LAPACK driver of the qsPA diagonalizations of the Fock matrix and of the
# overlap (Quack's diagonalize_matrix: dsyev).
PARQUET_QS_EIGH_DRIVER = 'ev'
# Quack's default DIIS lengths of the one-body and two-body loops (read_options:
# 1, no DIIS at all).
PARQUET_MAX_DIIS_1B = 1
PARQUET_MAX_DIIS_2B = 1
# The flow parameters s_1b = s_2b of the paper's Table III, Hartree^-2.
PARQUET_REGULARIZATION = 50.0
# The paper's thresholds tau_1b = tau_2b on the one-body and two-body changes
# (Sec. VII C).
PARQUET_CONVERGENCE = 1e-4
# Two-body iteration cap: Quack's water and ammonia osPA (TDA, s_2b 1 and 10)
# took 150 to 200 iterations to converge to 1e-9.
PARQUET_MAX_IT_2B = 200
# One-body iteration cap of evPA and qsPA: Quack's water and ammonia evPA took
# 8 and 10 iterations to converge to 1e-7.
PARQUET_MAX_IT_1B = 50
# Quack's starting err_1b and err_2b (1d0): a threshold at or above it would
# not let its loops start, so a threshold must lie below.
PARQUET_QUACK_INITIAL_ERROR = 1.0
# Quack's orthogonalization_matrix: overlap eigenvalues at or below this are
# dropped from the canonical orthogonalization X = U s^-1/2 of qsPA.
PARQUET_ORTHOGONALIZATION_THRESHOLD = 1e-6
# Largest |element| (Hartree) by which the beta block of a GHF's core
# Hamiltonian may differ from its alpha block, and its spin-off-diagonal blocks
# from zero, for the spin-orbital qsPA to take the alpha block: Quack's
# G_qsParquet puts one Hc on both spin blocks, and pyscf's GHF.get_hcore is
# block_diag(h, h) to the bit without spin-orbit or Zeeman terms (a Zeeman-like
# term of 1e-3 Ha is refused).
PARQUET_SO_HCORE_SPIN_TOL = 1e-10
# How close to 1 the alpha weight c_a^T S c_a (beta weight c_b^T S c_b) of a
# final spin-orbital qsPA orbital must be for run_parquet_so to label it alpha
# (beta) in result.spin; one further from both is -1, mixed (the degenerate
# alpha/beta pairs of a closed shell, which the eigensolver rotates at will:
# weight defects up to 0.105 on water/6-31G). A collinear open shell's orbitals
# are pure to roundoff: |c^T S c - 1| of the dominant spin about 1e-15 (OH
# UHF/6-31G qsPA: 2.7e-15), the other spin's weight 1e-23 to 1e-29.
PARQUET_SO_SPIN_WEIGHT_TOL = 1e-8
# LAPACK driver of the symmetric BSE diagonalizations (Quack: dsyev).
# Divide and conquer gives the same eigenvalues and eigenspaces to rounding,
# six times faster at n = 3000; the paper's pp problems reach n ~ 9000.
PARQUET_EIGH_DRIVER = 'evd'
# Quack's orthogonalize_matrix thresh: a pp branch's metric-overlap eigenvalue
# below it is reported as a near-singular Loewdin step.
PARQUET_LOWDIN_SMALL_EIGENVALUE = 1e-6
# Largest gap (Hartree) ppRLR and ppGLR let pass between EcRPA and the
# correlation energies of the 2p and 2h branches before they print
# 'RPA1 != RPA2'.
PARQUET_PP_EC_CONSISTENCY_TOL = 1e-6
# sort_ppRPA's split of the full pp spectrum (Quack's chemical potential
# eF = 0): eigenvalues above it are the 2p (ee) branch, the rest 2h (hh).
PARQUET_PP_BRANCH_SPLIT = 0.0
# |Im| / max(1, max |Re|) of a spin-orbital pp root below which a complex pair
# is a degenerate real pair split by roundoff (seen at 6e-17): only gates the
# flag, since Quack drops the imaginary parts regardless.
PARQUET_PP_COMPLEX_TOL = 1e-10
# An eh excitation energy (Hartree) of the full eh BSE, in either parquet driver,
# below which it flags a zero mode ('parquet_eh_zero_mode'; the root is kept, as
# Quack keeps it): the spin rotation a collinear open shell breaks sits at the
# SCF residual, where X + Y ~ Om^-1/2 takes over the vertices (bare UHF/6-31G:
# Om of 1e-7 to 5e-7 Ha for NH2, CH3 and O2 at conv_tol 1e-7 to 1e-12, 1.4e-4 Ha
# for CN at conv_tol 1e-7), and so does a closed shell's lowest root at the edge
# of an instability (H2/6-31G: Om of 3.6e-4 Ha, Sigma_c of the HOMO -5346 eV);
# molecular eh excitations lie far above (the next root of CN 0.044 Ha, of NH2
# 0.07 Ha; the lowest of water/6-31G 0.31 Ha). Under the spin-orbital TDA a root
# is a negative excitation ('parquet_eh_tda_negative_excitations') only below
# minus this: a one-electron system's spin flip is an exact zero that roundoff
# puts on either side (the H atom in 6-31G: -1.4e-15 Ha).
PARQUET_EH_ZERO_MODE_TOL = 1e-3
# Fewest blocks a pass over one vertex is cut into, whatever its byte constant
# below allows: each scratch block of the closed-shell vertex change, damping
# and non-finite count and vertex products, of the closed-shell pp effective
# integrals' gathered irreducible vertex, of the spin-orbital vertex change,
# damping and non-finite count, and of the parquet DIIS accumulation holds at
# most 1/8 of the vertex (by the byte constants alone the change, eh and DIIS
# blocks would be the whole vertex up to norb 53 or 76, and every block more
# than 1/8 of it up to norb 90 or 127).
PARQUET_MIN_BLOCKS_PER_VERTEX = 8
# Bytes of the blocks over the first orbital index in which the restricted
# driver passes over a vertex (at most 1/PARQUET_MIN_BLOCKS_PER_VERTEX of it):
# the change max |Phi_old - Phi_new|, the damping without DIIS, written into
# the old vertex in place, and the count of a custom vertex builder's NaN and
# inf; no norb^4 temporary.
PARQUET_CHANGE_BLOCK_BYTES = 64 * 2**20
# Bytes of each block temporary of the spin-orbital driver's passes over nso^4
# arrays: the vertex change, the damping and the count of a custom vertex
# builder's NaN and inf, each block also at most
# 1/PARQUET_MIN_BLOCKS_PER_VERTEX of a vertex, and the integral transformation.
PARQUET_SO_DRIVER_BLOCK_BYTES = 2**27
# Bytes of each block temporary of the spin-orbital N^4 builds (vertices, pp
# effective integrals): every block is still a large GEMM, small beside the output.
PARQUET_SO_BLOCK_BYTES = 2**28
# Bytes of the scratch block of the crossed closed-shell eh vertex product,
# [(p, r), (q, s)] a block of p at a time: twelve GEMMs of 1656 rows at
# norb 138, where the vertex itself is 2.9 GB; below norb 128 the cap of
# 1/PARQUET_MIN_BLOCKS_PER_VERTEX of the vertex takes over (5 values of p at
# norb 41).
PARQUET_EH_VERTEX_BLOCK_BYTES = 2**28
# Bytes of the weighted M^ee rows r_ee * w_ee the closed-shell pp vertex
# product takes at a time, in equal blocks: at norb 138 six GEMMs of 3174 rows
# for the singlet (nVV 8911) and five of 3809 for the triplet (nVV 8778), where
# the whole product would be 1.36 GB; below norb 128 at most
# 1/PARQUET_MIN_BLOCKS_PER_VERTEX of the vertex.
PARQUET_PP_VERTEX_BLOCK_BYTES = 2**28
# Bytes of the block of the closed-shell pp irreducible vertex K_{pq,(rs)} that
# the pp effective integrals gather onto the pairs and contract at a time, a
# block of p (below norb 128 at most 1/PARQUET_MIN_BLOCKS_PER_VERTEX of a
# vertex): at norb 138 six blocks of up to 27 values of p (9.9 MB per p for the
# singlet), where the whole gathered vertex is 1.36 GB.
PARQUET_PP_INTEGRAL_BLOCK_BYTES = 2**28
# Bytes of one block of the regularized ee amplitudes and of the <pc|ab> slabs
# the diagonal closed-shell self-energy streams: about 1 GB of working memory at
# norb 138, each block's GEMM still at BLAS speed.
PARQUET_SELF_ENERGY_BLOCK_BYTES = 64 * 2**20
# Elements of each of the six per-thread buffers of the closed-shell SRG pair
# kernel (256 KiB): a thread's block stays in its core's L2 cache while all its
# rows run over it (2.9-3.0 ns/element at 2^14-2^15 against 6.1 at 2^18).
PARQUET_SRG_PAIR_BLOCK_ELEMS = 2**15
# Elements of each block of the 2p amplitudes rho^ee[a, b, n] times their
# denominator in the static closed-shell self-energy (64 MiB): whole, they are
# 1.3 GB at CH4/aug-cc-pVTZ.
PARQUET_STATIC_PP_BLOCK_ELEMS = 2**23
# Elements of one working array of the spin-orbital self-energy (32 MB): its
# orbital blocks and pole chunks are cut to it.
PARQUET_SO_WORK_BLOCK_ELEMENTS = 2**22
# Elements of one block of the spin-orbital product-term contraction (128 MB):
# more rows per GEMM over rho_ee's (a, b) block (16 GF/s at 1380 rows against 12
# at 120, norb 138).
PARQUET_SO_PRODUCT_BLOCK_ELEMENTS = 2**24
# Numbers of one pole chunk of the spin-orbital static kernel sums (8 MB): its
# columns stay in a core's cache while each orbital takes its row (1.7 to 3
# times faster than whole rows at norb 138).
PARQUET_SO_KERNEL_CACHE_ELEMENTS = 2**20
# Elements of precomputed residues and integrals one orbital block of the
# spin-orbital diagonal self-energy holds (512 MB), so the diagonal of every
# orbital never holds all of them at once.
PARQUET_SO_DIAGONAL_BLOCK_ELEMENTS = 2**26
# Bytes of the blocks in which the parquet DIIS accumulates its extrapolated
# iterate sum_k w_k x_k into the caller's arrays, one scratch block for every
# block of the vector and at most 1/PARQUET_MIN_BLOCKS_PER_VERTEX of the
# largest: no temporary of the size of one vertex (2.9 GB at norb 138).
PARQUET_DIIS_BLOCK_BYTES = 64 * 2**20
# The frequency-averaged vertices (Parquet.averaged_vertices). Width x0 (Hartree)
# of the zero-mode taper 1 - exp(-(x/x0)^2) that multiplies every
# imaginary-axis weight, whose average jumps by 2 L(0) at x = 0 (the
# Matsubara average of a pole pair is 0 at Omega = 0 exactly and -2 L(0) just
# above). Evaluated as Quack's 1 - exp, the taper is exactly 0 for
# |x| < 2^-27 x0 = 7.45e-16 Ha, so a zero mode that rounding puts a few ulps
# off adds nothing, as the SRG weight (1 - exp(-2 s x^2)) / x is exactly 0
# there (H/STO-3G's spin flip comes out at 2.2e-16 or exactly 0 by machine;
# -expm1 would leave it (x/x0)^2 L(0) = 4.9e-18 L(0) at x0 = 1e-7, and 1 - exp
# or -expm1 at x0 = 1e-8 about 4.5e-16 L(0)); and exactly 1 above
# sqrt(54 ln 2) x0 = 6.12e-7 Ha, three decades below the 1e-3 Ha zero-mode
# gate (PARQUET_EH_ZERO_MODE_TOL) and five below molecular eh excitations
# (0.04 Ha and up).
PARQUET_AVERAGED_TAPER_X0 = 1e-7
# The averaged vertices' smallest explicit half-weight point (Hartree): a
# narrower window's parameter (T = ln 2 / x_half, s = ln 2 / (2 x_half^2)) and
# its arguments (x / sigma) would overflow or divide by zero; 1e-150 Ha is
# far below any denominator a molecule rounds to (1e-16 Ha), so every window
# is the bare pole there. A half-weight point that eta_2b gives (x_half None)
# is sqrt(ln 2 / 2) / sqrt(eta_2b), never 0 for a finite eta_2b.
PARQUET_AVERAGED_MIN_X_HALF = 1e-150
# The averaged vertices' triangle (imaginary) and Fejer (real) windows: below
# u = x T = 1/2 their closed forms, (u + expm1(-u)) / (x u) and
# (1 - sin(u) / u) / x, cancel to a few digits, and they are summed as their
# series instead, 16 and 8 terms, the first term left out below 1e-17 of the
# sum at u = 1/2.
PARQUET_AVERAGED_SERIES_BELOW = 0.5
PARQUET_AVERAGED_TRIANGLE_TERMS = 16
PARQUET_AVERAGED_FEJER_TERMS = 8
# Rule H of the averaged vertices: the half-weight point x_half where
# x R(x) = 1/2 fixes each window's parameter. These are the roots of the
# windows without a closed form, each the double nearest the root (mpmath,
# 60 digits; tests/test_parquet_averaged_vertex.py finds them again by
# bracketing): imaginary Gaussian sqrt(pi) v erfcx(v) = 1/2 with
# v = x_half / (sqrt(2) sigma); imaginary triangle (1 - exp(-u)) / u = 1/2
# with u = x_half T (u = 2 + W_0(-2 exp(-2))); real Gaussian
# 2 u F(u) = 1/2 with u = x_half / (sqrt(2) sigma), F Dawson's function;
# real Fejer sin(u) / u = 1/2 with u = x_half T.
PARQUET_RULE_H_IMAGINARY_GAUSSIAN = 0.4327515993663079
PARQUET_RULE_H_IMAGINARY_TRIANGLE = 1.59362426004004
PARQUET_RULE_H_REAL_GAUSSIAN = 0.5523608613479809
PARQUET_RULE_H_REAL_FEJER = 1.895494267033981

# ---------------------------------------------------------------------------
# src/SingleReference/LinearResponse/soft_mode.py: the soft-mode treatment of
# a closed shell's TDHF triplet instability (and GW/soft_mode_qp.py)
# ---------------------------------------------------------------------------
# Which triplet modes leave the harmonic ladder (`LinearResponse.soft_mode.soft_split`):
# the lowest always, every mode with Omega^2 below SOFT_MODE_OMEGA_CUT^2 (Ha^2;
# 0.05 Ha = 1.36 eV, negative Omega^2 included), and every mode whose Omega^2
# lies within SOFT_MODE_DEGENERACY_TOL (Ha^2) of a mode already chosen, so that
# a degenerate set is replaced whole (CO's 3Pi pair agrees to 1e-15 Ha^2). The
# cut keeps O3's second triplet (0.24 eV, three soft modes in cc-pVDZ) and
# leaves out every second triplet of the other molecules checked: 3.4 eV for
# H2CO and above (N2 5.0, ethylene and its twists 6.4 eV and up).
SOFT_MODE_OMEGA_CUT = 0.05
SOFT_MODE_DEGENERACY_TOL = 1e-6
# A soft direction d, read as the nocc x nvirt matrix d_ia, turns pair k of its
# singular-value decomposition by sigma_k Q / 2 along the RHF->UHF path, and
# the 1D model is periodic on [-pi / sigma_1, pi / sigma_1), where the leading
# pair has turned by +-90 degrees (the same determinant). The levels are solved
# again with walls there, and a first excitation that moves by more than
# SOFT_MODE_BOUNDARY_SHIFT_MAX (Ha) is flagged ('soft_mode_edge_weight'):
# the closure then matters. N2/cc-pVDZ (sigma_1 = sigma_2 = 0.703, its two pi
# pairs) gives 6.678 eV either way, and walls at 1.5 pi or 2 pi give 6.678 too,
# while a period of 2 pi (the prototype's) gave 6.854. Measured shifts: 0.3 to
# 1.0 mHa for H2/cc-pVDZ from 0.75 to 3.0 A, 0.3 to 0.8 mHa for H2O, H2CO,
# ethylene and O3 at equilibrium.
SOFT_MODE_BOUNDARY_SHIFT_MAX = 5e-3
# Samples of V(Q) and D(Q) on [0, pi / sigma_1] (mirrored by parity): each sample is
# one UHF energy of the rotated determinant, and a cubic spline through 41 of
# them gives H2/cc-pVDZ's 1D excitation at 1.0 A within 1e-6 eV of the
# Fourier-exact one (its V is a trigonometric polynomial of degree 2).
SOFT_MODE_PATH_POINTS = 41
# Grid points of the collective solves: 4th-order finite differences in 1D
# (a harmonic V gives Omega and <1|Q|0>^2 = 1/(2 M Omega) to 1e-6 relative)
# and 2nd-order ones in the 3D model's radial equation (5e-6 relative).
SOFT_MODE_GRID_1D = 1200
SOFT_MODE_GRID_3D = 3000
# Odd (1D) or l = 1 (3D) levels kept per soft mode; levels whose transition
# matrix element squared is below SOFT_MODE_WEIGHT_CUT carry no weight and
# are dropped from the ladder.
SOFT_MODE_LEVELS = 40
SOFT_MODE_WEIGHT_CUT = 1e-14
# The collective ground state's weight on the outer SOFT_MODE_EDGE_FRACTION of
# its domain; above SOFT_MODE_EDGE_WEIGHT_MAX the levels depend on where the
# path is cut, and the run is flagged ('soft_mode_edge_weight'). Measured:
# 3e-4 to 1.3e-3 for H2/cc-pVDZ from 0.75 to 3.0 A, 3e-4 to 9e-4 for H2O, H2CO,
# ethylene and O3 at equilibrium, 1e-6 for N2.
SOFT_MODE_EDGE_FRACTION = 0.1
SOFT_MODE_EDGE_WEIGHT_MAX = 1e-2
# The relaxed collective path (path='relaxed', `LinearResponse.soft_mode.relaxed_path`): at each
# Q the UHF energy minimised over the full real triplet rotation kappa with e^T kappa = Q and the
# other soft modes held at zero. SOFT_MODE_RELAXED_POINTS samples per half-period L = pi / sigma_1
# (spacing L / 80, half the straight path's): the path inertia rises steeply just before the
# antipode of ethylene twisted by 10 to 20 degrees (M = 4.8 M0 at Q*), where L / 40 leaves its
# level 0.004 to 0.008 eV low (ethylene@20: 4.2506, 4.2542 and 4.2541 eV with L / 40, L / 80 and
# L / 160); on the 14 small systems of the tweak study L / 40 and L / 80 agree to 2e-5 eV (N2,
# whose relaxation is frozen where its branch is lost, to 2e-4 eV).
SOFT_MODE_RELAXED_POINTS = 81
# The path runs SOFT_MODE_RELAXED_PAST samples past the first sample beyond its antipode Q* (the
# leading pair of kappa turned by 90 degrees; Q* / L = 0.997 to 1.047 on the small systems), so
# SOFT_MODE_RELAXED_PAST + 1 beyond Q* (H2/cc-pVDZ at 1.0 and 1.5 A: 4 of its 85 samples), and
# the cubic spline of kappa is two-sided there. The inertia at a sample comes from that spline when
# SOFT_MODE_RELAXED_TRUST relaxed samples lie beyond it; at a Q* closer to the end of the path
# (one that leaves its branch just past the antipode, as ethylene twisted by 5 to 25 degrees
# does) it comes from fresh minima at Q* -+ delta, delta = SOFT_MODE_RELAXED_TANGENT_STEP times
# the spacing, minimised to SOFT_MODE_RELAXED_TANGENT_GRADIENT so that their rounding over
# 2 delta stays near 1e-6 of the tangent (ethylene@20: 4.2542 eV, where the one-sided spline
# gives 4.2537 and L / 160 4.2541). A path that has not reached its antipode by
# SOFT_MODE_RELAXED_REACH half-periods is frozen there (none came near: 1.05 L at most).
SOFT_MODE_RELAXED_PAST = 3
SOFT_MODE_RELAXED_TRUST = 2
SOFT_MODE_RELAXED_TANGENT_STEP = 0.125
SOFT_MODE_RELAXED_TANGENT_GRADIENT = 1e-9
SOFT_MODE_RELAXED_REACH = 2.0
# The constrained minimisation: L-BFGS (SOFT_MODE_RELAXED_MEMORY step pairs) in variables
# whitened by the RHF Hessian Z^T (A + B) Z, converged when the whitened gradient is below
# SOFT_MODE_RELAXED_GRADIENT (Ha^1/2; the energy then lies about 1e-12 Ha above the minimum)
# within SOFT_MODE_RELAXED_ITERATIONS steps (else flagged 'soft_mode_path_not_converged'). Every
# step is cut to SOFT_MODE_RELAXED_STEP_CAP in |kappa|, so that a warm start keeps to its branch:
# the plane e^T kappa = Q also holds wrap-around points, where pair angles reach 180 degrees and
# V = 0, and an uncapped continuation fell onto them in N2 from 0.9 L on. A step is backtracked
# to Armijo's condition (SOFT_MODE_RELAXED_ARMIJO, with SOFT_MODE_RELAXED_ENERGY_SLACK Ha of
# rounding allowed; SOFT_MODE_RELAXED_LINE_FLOOR the shortest fraction tried), and a step pair
# enters the memory when s^T y > SOFT_MODE_RELAXED_CURVATURE_FLOOR |s| |y|. These are the values
# of the prototype the tweak study's audit reproduced; 2 to 10 steps per sample on the small
# systems.
SOFT_MODE_RELAXED_GRADIENT = 1e-6
SOFT_MODE_RELAXED_ITERATIONS = 300
SOFT_MODE_RELAXED_MEMORY = 20
SOFT_MODE_RELAXED_STEP_CAP = 0.1
SOFT_MODE_RELAXED_ARMIJO = 1e-4
SOFT_MODE_RELAXED_ENERGY_SLACK = 1e-11
SOFT_MODE_RELAXED_LINE_FLOOR = 1e-6
SOFT_MODE_RELAXED_CURVATURE_FLOOR = 1e-12
# A constrained minimum has left the path's branch when its step from the last minimum exceeds
# SOFT_MODE_RELAXED_JUMP_RATIO times the larger of the step before and the extrapolated step,
# plus SOFT_MODE_RELAXED_JUMP_SLACK (in |kappa|): along a branch that ratio is 1.37 at most (it
# grows near the antipode of ethylene twisted by 5 to 30 degrees), while a fall onto a wrap-around
# point gives 22 to 137 (N2, H2CO and those ethylenes; the 14 small systems and 8 ethylene
# points at L / 80). `LinearResponse.soft_mode._relaxed_samples` is the only reader.
SOFT_MODE_RELAXED_JUMP_RATIO = 2.0
SOFT_MODE_RELAXED_JUMP_SLACK = 0.05
# The relaxed samples are constrained stationary points, and minima only where the Hessian across
# the plane is positive: H2CO/cc-pVDZ's path is a constrained saddle from 0.9 L (the lowest
# eigenvalue of Z^T H Z is -0.006 Ha there, -0.071 Ha at L), along its second triplet (3.37 eV),
# and N2's from 0.69 L along its 3Delta_u pair (5.01 eV; -0.11 Ha at 0.70 L). A warm start falls
# from there toward a wrap-around point, and the fresh start from kappa = Q d, which keeps the
# symmetry of d, stays on the saddle. So `LinearResponse.soft_mode.relaxed_path` probes the lowest
# curvature at every sample accepted from a fresh start and at the last relaxed sample up to the
# antipode (`LinearResponse.soft_mode._curvature_probe`): Lanczos with full reorthogonalization
# over SOFT_MODE_RELAXED_PROBE_VECTORS vectors, from a start drawn with
# SOFT_MODE_RELAXED_PROBE_SEED, on the Hessian whitened by the RHF's (1 in those units), each
# Hessian-vector product a central difference of the whitened gradient over
# SOFT_MODE_RELAXED_PROBE_STEP. With 20 vectors the lowest Ritz value is the dense Hessian's lowest
# eigenvalue to 1e-5 (H2CO at 0.9 and 1.0 L, N2 at 0.70 L, ethylene and O3 at their antipodes),
# with 10 it can miss by 5e-3 (H2CO at 0.9 L: -0.029 against -0.035); steps of 1e-3 to 1e-6 and
# four seeds agree to 1e-6, and the differenced Hessian is symmetric to 5e-8. A probe costs 40
# energies and gradients (H2CO: 280 of its 1191).
SOFT_MODE_RELAXED_PROBE_VECTORS = 20
SOFT_MODE_RELAXED_PROBE_STEP = 1e-4
SOFT_MODE_RELAXED_PROBE_SEED = 0
# A Ritz value below -SOFT_MODE_RELAXED_SADDLE_BAR (in units of the RHF curvature) is a negative
# curvature: the ones found are -0.035 (H2CO at 0.9 L, its onset) to -0.66 (H2CO past its
# antipode) and -0.94 to -2.9 (N2 at 0.70 to 0.76 L). The TDHF triplet modes outside the soft set
# that carry SOFT_MODE_RELAXED_HOLD_FRACTION of a negative direction (Omega_n c_n^2 in the RHF
# Hessian's metric, where the fractions add up to 1), with their degenerate partners, are held at
# zero besides the other soft modes and the path is followed again, up to
# SOFT_MODE_RELAXED_HOLD_ROUNDS times (`LinearResponse.soft_mode._saddle_modes`). H2CO holds its
# mode 1 (3.37 eV, 0.72 to 0.88 of the negative directions) and its modes 2 and 4 (0.66 and 0.80
# of a second one past the antipode); N2 holds its 3Delta_u pair (0.86) in the first round and
# its modes 3 to 5 (7.1 to 7.2 eV, past the antipode) in the second. Then neither has a fresh
# start or a negative curvature, H2CO's level is unchanged (6.44781 eV) and N2's is the
# symmetric branch's, 6.57186 eV (frozen at 0.76 L without the holds: 6.57225), at 1 to 4
# threads (the same held modes at each). None of the other small systems, the 29 other ethylene
# rows of tests/test_soft_mode_variants_full.py (twisted by 5 to 65 degrees, stretched from 1.22
# to 1.46 A) and BF (cc-pVDZ, aug-cc-pVDZ) holds anything: the lowest Ritz value at their probes
# is +0.020 to +0.46. A fresh start or a negative curvature left after the last round is flagged
# ('soft_mode_path_branch').
SOFT_MODE_RELAXED_SADDLE_BAR = 1e-3
SOFT_MODE_RELAXED_HOLD_FRACTION = 0.2
SOFT_MODE_RELAXED_HOLD_ROUNDS = 3
# The relaxed loop closes at its antipode: the alpha determinants at -Q* and Q* are one (1 minus
# their overlap at most 2.4e-10, ethylene twisted by 10 degrees) and D(Q*) = 0 (|D(Q*)| at most
# 5.7e-7, ethylene twisted by 5 degrees) on the systems above. An overlap below
# SOFT_MODE_RELAXED_CLOSURE_MIN or |D(Q*)| above SOFT_MODE_RELAXED_COUPLING_MAX is flagged
# ('soft_mode_path_closure'): N2's path frozen at 0.76 L (without the holds) gave 0.972 and
# +0.026, and the straight path's determinants at +-L overlap by 0.875 to 0.974 for the molecules.
SOFT_MODE_RELAXED_CLOSURE_MIN = 0.999
SOFT_MODE_RELAXED_COUPLING_MAX = 1e-3
# The fresh minima at Q* -+ delta that give the inertia at an antipode the path ends just past are
# on its branch when each lies within SOFT_MODE_RELAXED_TANGENT_SLACK (in |kappa|) of the spline's
# guess (`LinearResponse.soft_mode.relaxed_path`; otherwise the spline's tangent is kept and the
# run flagged 'soft_mode_path_not_converged'): 7e-5 to 1.1e-3 measured, ethylene twisted by 5 to
# 25 degrees, the only small systems that end there.
SOFT_MODE_RELAXED_TANGENT_SLACK = 0.05
# A relaxed path whose TV coordinate Q turns back before the antipode (the fixed plane e^T kappa = Q
# tangent to the path: M(Q) grows without bound and the constrained minimum leaves its branch) is
# continued in its arc length in the TV metric (`LinearResponse.soft_mode._continued_samples`):
# the fixed-plane samples are kept while each step stays within SOFT_MODE_RELAXED_ARC_START
# arc-length steps h (M(Q) below 2.25 M), and the path is followed from the last one kept. The
# steps grow from h to 3.1 h over the last six samples before hexatriene/STO-3G's first mode
# freezes (1.28, 1.37, 1.48, 1.68, 2.04, 3.13 h), and the continuation takes over at 0.7375 L there
# (butadiene/STO-3G 0.7625 and 0.7250 L). The kept samples are the same curve's, so the level does
# not depend on where the continuation takes over: 1.25, 1.5 and 2.0 move butadiene's and
# hexatriene's STO-3G levels by 4e-5 eV at most, as does halving the spacing (8e-5 eV).
SOFT_MODE_RELAXED_ARC_START = 1.5
# Each continued sample is the minimum on the slice of its normal hyperplane at e^T kappa = Q, to
# SOFT_MODE_RELAXED_ARC_GRADIENT (Ha^1/2, a tenth of the fixed planes' bar, so that the hyperplane's
# multiplier nu is resolved), with Q found by a secant search of at most
# SOFT_MODE_RELAXED_ARC_SECANT minimisations, its first step SOFT_MODE_RELAXED_ARC_SLOPE_STEP times
# the spacing h when no slope is known yet (the first continued sample; the others start from the
# last slope). At 1e-6 the secant stalled at |nu| ~ 5e-6, the slice minimum's own rounding, just
# past hexatriene/STO-3G's second mode's antipode, which then stayed frozen; 1e-7 and 1e-8 give
# the same levels to 1e-6 eV on butadiene and hexatriene/STO-3G, 1e-8 at 10 % more energies. The
# searches took 2 to 5 minimisations (2.7 to 3.2 on average) on those paths and octatetraene's.
# The slope step only seeds the first secant step: 1e-3, 1e-4 and 1e-5 give the same levels to
# 1e-6 eV on butadiene/STO-3G (3.570698, 5.085984 eV) and hexatriene/STO-3G (2.546786, 4.153217
# eV), continued from the same samples, with 2.85 and 3.10 minimisations per continued sample (168
# or 169 over butadiene's 59, 214 over hexatriene's 69).
# `_continued_samples` also reads four constants of the fixed-plane path, on the arc length x
# (so `_relaxed_samples` is no longer their only reader): SOFT_MODE_RELAXED_REACH bounds x before
# the antipode (x* / L = 1.00 to 1.29 measured on butadiene and hexatriene/STO-3G, 0.9997,
# 1.1768, 1.0509 and 1.2873, octatetraene/STO-3G's first mode 1.1112; the last sample at 1.33 L at
# most, against the bar's 2 L); SOFT_MODE_RELAXED_PAST plays its role at x*, a two-sided spline
# there; and SOFT_MODE_RELAXED_JUMP_RATIO and SOFT_MODE_RELAXED_JUMP_SLACK are its branch test,
# the step ratio along the continued branches 0.69 to 1.02 (butadiene and hexatriene/STO-3G),
# below the fixed planes' 1.37 at most.
SOFT_MODE_RELAXED_ARC_GRADIENT = 1e-7
SOFT_MODE_RELAXED_ARC_SECANT = 12
SOFT_MODE_RELAXED_ARC_SLOPE_STEP = 1e-4
# The generator-coordinate model (model='gcm', `LinearResponse.soft_mode.gcm_levels`): Hill-Wheeler
# on the straight path's determinants at SOFT_MODE_GCM_POINTS midpoints of [-L, L], solved in the
# even and the odd block of Q -> -Q by canonical orthogonalization, which keeps, block by block, the
# overlap eigenvalues above SOFT_MODE_GCM_OVERLAP_CUT times the largest (the tweak study's audited
# values: its 14 small systems, MSE / MAE / max -0.047 / 0.288 / 1.557 eV, are reproduced). One
# pair (H2) spans exactly two even and one odd state on any grid of three points or more, so its
# levels move with neither (n = 16 to 64: 1e-14 eV). For the molecules n = 16, 24, 48 and 64 move
# the first level by at most 2e-3, 5e-4, 4e-4 and 5e-4 eV against n = 32 (N2; H2CO, H2O, ethylene,
# O3 and the twisted ethylenes 7e-4, 2e-4, 1e-4 and 2e-4), with the same ranks. The overlap's
# eigenvalues fall off geometrically with no gap for the cut to sit in (H2CO's even block: 1, 5e-1,
# 2e-3, 1e-6, 3e-10), so the cut, not the grid, sets the multi-pair levels: from 1e-6 to 1e-10 they
# move by up to 0.07 eV (H2CO 5.650 to 5.721 eV), while the mean absolute error of the 14 systems
# stays 0.287 to 0.295 eV (MSE -0.047 to -0.029). The excitation and the ranks at each cut of
# SOFT_MODE_GCM_CUT_SCAN are recorded beside the levels, for that comparison.
SOFT_MODE_GCM_POINTS = 32
SOFT_MODE_GCM_OVERLAP_CUT = 1e-8
SOFT_MODE_GCM_CUT_SCAN = (1e-6, 1e-7, 1e-9, 1e-10)
# A direction whose second singular value reaches SOFT_MODE_GCM_PAIR_RATIO times its first has
# degenerate leading pairs, which the straight path turns together: the generator-coordinate model
# is then neither size-consistent nor spin-pure there, and it is flagged
# ('soft_mode_gcm_degenerate_pairs'). N2's two pi pairs are degenerate to 1e-11 (its first level
# 1.56 eV below EOM-CCSD, <S^2> = 0.18 in its even ground state). Two H2 at 1.5 A, 30 A apart
# (cc-pVDZ), along cos b d_1 + sin b d_2 with d_k on molecule k (sigma = cos b, sin b): 1.845 eV
# with degenerate pairs against the single molecule's 2.882, still 1.847 and 1.872 eV at sigma_2 /
# sigma_1 = 0.97 and 0.9 (<S^2> = 0.50 and 0.49), 2.138 at 0.7. The lowest soft modes of the other
# molecules checked are dominated by one pair: sigma_2 / sigma_1 = 0.07 to 0.10 (H2O 0.07, O3 0.09,
# H2CO 0.09, ethylene and its twists 0.10).
SOFT_MODE_GCM_PAIR_RATIO = 0.9
# The sign-aware (Krein) split (reference='excited', `LinearResponse.soft_mode.krein_split`),
# which admits a closed shell that is a saddle of the Hartree-Fock energy (an excited, non-aufbau
# reference). `LinearResponse.soft_mode.excited_reference` refuses an occupation whose own Fock
# matrix has an occupied-virtual element of SOFT_MODE_EXCITED_GRADIENT_MAX (Ha) or more: not
# stationary (an occupation changed after the SCF), where the split's expansion does not hold.
# Measured: 1e-13 to 2e-8 for H2/6-31G sigma_u^2 from a symmetry-constrained SCF (conv_tol 1e-12,
# 0.2 to 3.0 A), 6e-9 to 8e-8 by maximum overlap (conv_tol 1e-9 and 1e-6), 6e-9 and 7e-8 for the
# aufbau N2 and H2O, against 6.5e-2 and 7.8e-2 for H2's ground-state orbitals at 1.5 A with
# sigma_u doubly occupied instead (6-31G, cc-pVDZ); pyscf's default convergence (orbital gradient
# norm below 1e-9^1/2) leaves 1.6e-5 at most.
SOFT_MODE_EXCITED_GRADIENT_MAX = 1e-4
# (A - B)(A + B) d = Omega^2 d is solved as a non-symmetric eigenproblem; an eigenvalue whose
# imaginary part exceeds SOFT_MODE_KREIN_IMAG_TOL times the largest |Omega^2| belongs to a complex
# quartet (two modes of opposite Krein signature collided) and is refused. Measured on H2/6-31G
# sigma_u^2 from 0.15 to 3.0 A: exactly 0 wherever the spectrum is real (LAPACK returns a lone real
# eigenvalue as real; a degenerate real one can come back as a conjugate pair whose imaginary parts
# are rounding, up to 7e-15 Ha^2 on N2/6-31G's excited closed shell, 3e-17 to 9e-17 on doubled H2
# blocks, which the bar takes as real and SOFT_MODE_KREIN_RESIDUAL_MAX below makes real set by
# set), 1.9e-3 to 4.5e-2 on the rows inside the collision windows (the singlet from 0.7625 to
# 0.77 A, the triplet from 0.945 to 1.01 A; 4.5e-2 at 0.98 A, 1.9e-3 at 0.77 A); a real pair split
# by rounding next to an exceptional point carries about 1e-8 (the square root of the rounding).
SOFT_MODE_KREIN_IMAG_TOL = 1e-8
# A mode of null norm, |M| = |d^T (A - B)^-1 d| below SOFT_MODE_KREIN_NORM_MIN times the largest
# eigenvalue of |(A - B)^-1| (|d| = 1), sits at an exceptional point, where such a collision
# begins, and is refused. Measured on H2/6-31G sigma_u^2: 1.5e-2 at the least (0.15 A), 0.3 to 0.6
# next to the collision windows, so the bar catches the point itself only.
SOFT_MODE_KREIN_NORM_MIN = 1e-6
# The modes of (A - B)(A + B) are made real set by set (`LinearResponse.soft_mode._real_modes`):
# each set of eigenvalues within SOFT_MODE_DEGENERACY_TOL gets a real basis of the span of its
# eigenvectors' real and imaginary parts, since the two vectors of a degenerate real eigenvalue
# returned as a conjugate pair share one real part (made real one at a time, one of the two came
# out of rounding). Every mode returned must solve (A - B)(A + B) d = Omega^2 d to
# SOFT_MODE_KREIN_RESIDUAL_MAX times the largest |Omega^2| (|d| = 1), else it is refused (a set
# whose eigenvectors do not span it: a defective eigenvalue). Measured: 2.3e-14 at most with the
# sets (N2/6-31G's excited closed shell 3sigma_g^2 -> 3sigma_u^2, singlet block; the localized N2+
# 1s hole in 6-31G and cc-pVDZ, both blocks; cyclobutadiene/STO-3G at D2h and D4h, both blocks;
# doubled H2/6-31G sigma_u^2 blocks under random rotations), against 2.2e-3 to 0.75 for the
# columns made real one at a time where LAPACK returned such a pair (3 to 6 regular columns then
# missed the RPA equations by 0.15 to 8.2 Ha, and one mode of N2's soft pi pair had M = -1.20
# instead of -12.02).
SOFT_MODE_KREIN_RESIDUAL_MAX = 1e-6
# A soft mode counts as isolated from the modes of the other signature when |Omega_s^2 -
# Omega_n^2| / max(|Omega_s^2|, |Omega_n^2|) is SOFT_MODE_KREIN_GAP or more for each of them;
# below, the one-mode split leaves out the mixing that leads to a collision, and it is flagged
# ('soft_mode_krein_neighbour'). Measured on H2/6-31G sigma_u^2: 0.97 or more along the singlet
# instability (1.2 to 3.0 A) and the short-bond triplet (0.15 to 0.34 A); 0.03 to 0.08 within
# 0.015 A of the collision windows (the singlet at 0.76, 0.7725 and 0.775 A, the triplet at 0.94
# and 1.015 A), 0.11 at 0.75 A.
SOFT_MODE_KREIN_GAP = 0.1
# The singlet path (`LinearResponse.soft_mode.soft_mode_singlets`) is even in Q where a symmetry of
# the reference takes d to -d; the parity-blocked models solve the even part of V, so a soft
# direction with |V(-Q) - V(Q)| above SOFT_MODE_SINGLET_PARITY_MAX times max |V| on [0, L] is
# refused. Measured: 5e-16 to 4e-14 for the soft modes of H2/6-31G sigma_u^2 and for the lowest
# singlets of H2O and H2CO (8e-15, 4e-15); at most 1e-13 (H2O/cc-pVDZ) and 1.2e-11 (H2CO/cc-pVDZ
# at exact C2v) for every direction that is not totally symmetric. The totally symmetric ones form
# a continuum that the bar lies inside, not a gap: H2O's 33 A1 directions over the whole spectrum
# measure 7.9e-4 to 0.61 (the lowest four 0.17 to 0.61, 17 between 1e-3 and 3e-2, two core-level
# ones below the bar), H2CO's 87 at exact C2v 1.4e-4 to 0.45 (the lowest eight 0.04 to 0.45, three
# core-level ones below the bar), so that a nearly even direction below the bar is quantized as
# even. The tests' H2CO geometry breaks C2v by about 1e-5 A, so pyscf finds Cs there and counts
# its in-plane B2 directions as totally symmetric (6e-9 to 9.3e-4; even to 1e-11 at exact C2v).
# The measure divides by max |V| on [0, L] only, so it depends on the sign of d (H2CO's lowest A1
# direction: 0.80 or 0.445); no refusal changed with that sign on H2O or H2CO.
SOFT_MODE_SINGLET_PARITY_MAX = 1e-3
# The generator-coordinate level that continues an excited reference is picked by its overlap with
# the reference determinant (`LinearResponse.soft_mode._reference_level`): for a soft mode of
# positive mass on a block whose A - B is indefinite (level 'overlap') the even ground state is kept
# unless another even state overlaps the determinant more by over SOFT_MODE_GCM_OVERLAP_MARGIN, and
# the two even states a level rule picks between ('top': above the even ground state; 'overlap':
# all) are a near tie, flagged ('soft_mode_reference_tie'), when their overlaps lie within it of
# each other. Measured (6-31G unless named): the states taken over the even ground state beat it by
# 0.38 to 0.99 (H4 excited references: square 1.0 A b2u^2 b3u^2 triplet 0.996 against 0.000, whose
# even ground state, a near-null root of the cut, gave -6.24 eV and now +3.36 eV; rectangular 1.5 x
# 1.0 A b1u^2 b3g^2 0.959 against 0.003, b1u^2 b2u^2 0.817 against 0.115, ag^2 b3g^2 0.615 against
# 0.233; LiH/6-311G 1s^2 1pi_x^2 at 3.0 A, its singlet's second soft mode, 0.856 against 0.144), and
# on the rows kept at the bottom the even ground state leads by 0.36 to 0.99 (square H4 1ag^2 2ag^2
# 0.676 against 0.312; H2 sigma_u^2's triplet at 0.2 to 0.34 and 0.94 A and singlet at 0.755 and
# 0.76 A, linear H4 1sigma_g^2 2sigma_g^2 at 1.5 A, LiH 1s^2 1pi_x^2 in 6-31G at 1.6 A and in 6-311G
# at 3.0 A, rectangular H4's HOMO^2 -> LUMO^2 triplet, square H4's aufbau RHF triplet at 1.5 A,
# O2/STO-3G's triplet UHF in its spin-conserving block). The near tie: rectangular H4 1.5 x W b1u^2
# b3g^2's singlet, whose two states above the even ground state share the determinant (0.41 to 0.51
# each from W = 0.6 to 1.0 A, as FCI's two singlets do, 0.406 / 0.404 at 0.72 A), their overlaps
# 0.0005 to 0.022 apart where the pick flips with W or over the overlap cuts (0.6 to 0.72 A, the
# level -4.6 to -5.0 eV or -0.2 to -0.4 eV) and 0.0007 to 0.086 apart from 0.725 to 1.0 A; N2/STO-3G
# pi_u^4 -> pi_g^4 at 1.3 A, singlet, 0.511 / 0.432; square H4's triplet UHF at 1.2 A, spin-flip
# block, 0.057 / 0.034; and LiH/6-311G's triplet at 3.0 A, 0.026 / 0.000, where neither holds much
# of the determinant (the even ground state holds 0.974, flagged too). The rival states of every
# other row measured lie 0.18 apart at least (square H4's triplet UHF at 1.0 A, spin flip, 0.198 /
# 0.013).
SOFT_MODE_GCM_OVERLAP_MARGIN = 0.1
# Krein collisions with collisions='gcm' (`LinearResponse.soft_mode.krein_pairs`,
# `LinearResponse.soft_mode.collision_levels`): the two modes of a quartet, or a soft mode and its
# Krein neighbour (within SOFT_MODE_KREIN_GAP), are quantized together by Hill-Wheeler on the
# determinants of their real invariant plane, at kappa = r (cos phi_k e_1 + sin phi_k e_2) on
# SOFT_MODE_COLLISION_DIRECTIONS directions phi_k = k pi / n, each carrying the straight path's
# SOFT_MODE_GCM_POINTS midpoints of [-L_k, L_k]. One occupied orbital (H2) spans exactly four even
# and two odd states on any grid of three directions or more: 3, 4, 8 and 16 directions and 16 to
# 48 points give the same levels to 1e-13 eV (H2/6-31G sigma_u^2, both windows). Two occupied
# orbitals (linear H4/6-31G on 1sigma_g^2 2sigma_g^2, its singlet quartet at 0.85 A and triplet one
# at 1.3 A): 3 and 4 directions keep fewer states (ranks 10 to 12 against 15 to 17) and move the two
# strongest odd levels by up to 1.8 eV, 16 directions by 7e-4 eV and 0 (the triplet gains an even
# state there, its reference overlap going from 0.60 to 0.55), and 16, 24 or 48 points by 0.02 eV
# at most. A pair costs 0.2 s (H2), 0.4 s (H4) and 0.6 s (linear H6, three occupied) at 8 x 32
# points on two threads, 16 directions about 3.5 times that.
SOFT_MODE_COLLISION_DIRECTIONS = 8
# The even state kept as the reference's continuation is the one of largest overlap with the
# reference determinant; when it holds less than SOFT_MODE_COLLISION_OVERLAP_MIN of it, the
# reference shares its determinant with a doubly excited configuration of the plane, the pick by
# overlap is near a tie and its levels jump where the kept state switches, and the run is flagged
# ('soft_mode_collision_reference'). Measured on H2 sigma_u^2: 0.956 to 0.961 around 6-31G's
# triplet window (rows 0.94 to 1.015 A, the window 0.945 to 1.01 A), 0.52 to 0.93 around its
# singlet window (rows 0.755 to 0.775 A, the window 0.7625 to 0.77 A; the
# kept state switches between 0.765 and 0.766 A, at 0.529 / 0.520, and the de-excitation jumps by
# 0.34 eV), 0.84 to 0.88 in cc-pVDZ's triplet window (1.25 to 1.4 A), 0.88 to 0.92 and 0.50 to 0.51
# in cc-pVTZ's (0.7 to 0.9 and 1.7 to 1.8 A), 0.51 for its singlet at 0.5 A; linear H4/6-31G 0.48
# to 0.60. On the rows the flag leaves alone the levels miss FCI by 1.1 eV at most (de-excitation)
# and 1.5 eV (excitation; for 6-31G's singlet, whose excitation FCI splits between two states,
# against their centroid); on the flagged ones by up to 9 eV (cc-pVTZ at 1.7 A).
SOFT_MODE_COLLISION_OVERLAP_MIN = 0.75
# The open-shell split (`LinearResponse.soft_mode.soft_mode_open_shell`): a soft direction of a
# UHF's spin-conserving block, and a collision plane there, is quantized by parity-blocked models
# that solve the even part of V, so a path with |V(-Q) - V(Q)| above
# SOFT_MODE_OPEN_SHELL_PARITY_MAX times max |V| on [0, L] (no symmetry of the reference takes d to
# -d) is refused, as SOFT_MODE_SINGLET_PARITY_MAX refuses a closed shell's singlet direction (the
# spin-flip block is even by the spin rotation of pi about z). Measured on the lowest six to ten
# spin-conserving modes of He2+/cc-pVDZ (1.08, 2.0, 4.0 A, sigma_g^2 sigma_u UHF), the core hole of
# N2+/cc-pVDZ localized on one atom, H2O+/6-31G and the high-spin triplet of square H4/6-31G:
# 5e-16 to 4e-13 for every direction a symmetry takes to minus itself (the soft modes among them),
# against 1e-2 to 0.27 for most totally symmetric ones (7.7e-3 for H4's) and 1.6e-4 for one of
# He2+'s at 4.0 A, whose nearly even potential the bar lets through as negligible.
SOFT_MODE_OPEN_SHELL_PARITY_MAX = 1e-3

# ---------------------------------------------------------------------------
# src/SingleReference/GW/fci_vertex_split.py: the exact FCI vertex split of G0W
# quasiparticle energies on a frozen-core active space
# ---------------------------------------------------------------------------
# Lanczos depth D of the FCI rung (`SingleReference.GW.fci_vertex_split.fci_vertex_split`, its
# `depth` default): one spectral measure per orbital q from the density fluctuation O_pq|Psi0>,
# each a Gauss quadrature of the resolvent with D nodes (no reorthogonalization: ghost copies of a
# converged pole share its weight and leave the quadrature as it is; every Lanczos vector is kept
# off |Psi0>, which Q H Q holds at eigenvalue 0, above the active-space spectrum where that is
# negative (N2/STO-3G; Ne, HF and H2O in 6-31G) and inside it where it reaches above 0 (He, H2,
# LiH and Ne in cc-pVDZ); the projection removes the direction either way). Error of
# the G0W_FCI root at D = 30 / 40 against D = 120: N2/STO-3G 2sigma_g 4.4e-9 / 1.5e-12 eV.
# Measured before the Lanczos vectors were kept off |Psi0> (a spurious Ritz value at 0 then took
# Gauss nodes at steps rounding decided, and N2's errors were 2.7e-7 / 6e-10 eV), against D = 48
# to 120 or the dense Lehmann sum: MgO/6-31G sigma 4.7e-7 / 4.0e-9 eV, BeO/6-31G pi 2.3e-7 /
# 5e-10, LiF/6-31G pi 2.3e-8 / 1e-10; 5e-13 eV or less at D = 30 on H2O, Ar, BeH2, LiH and HF. The
# check against D/2 (FCI_SPLIT_HALF_DEPTH_BAR) measures the D/2 error, orders of magnitude larger:
# in that same measurement it flagged BeO pi (1.2e-5 Ha) and MgO sigma (4.4e-5 Ha) at D = 30
# although both were converged, and no panel case at D = 40 (MgO sigma 3.0e-6 Ha the largest, BeO
# pi 1.4e-6), for a third more cost (the FCI rung is about 93 % of the wall time); the panel run
# records these changes again. N2/STO-3G's inner-valence 2sigma_g, a root without a quasiparticle
# (Z 0.42), moves by 4.2e-5 Ha from D = 20 to 40.
FCI_SPLIT_SCREENING_DEPTH = 40
# Lanczos depth of the exact one-hole spectrum a_p,alpha|Psi0> in the (N - 1) sector
# (`SingleReference.GW.fci_vertex_split.fci_vertex_split`; full reorthogonalization in
# `SingleReference.ADC.solve.lanczos_extend`: without it the main pole of HF/6-31G's HOMO splits
# into ghost copies from depth 100 on, its largest weight 0.525 at depth 100 against 0.9353 with).
# Judged by the main pole's residual bound (FCI_SPLIT_HOLE_RESIDUAL_BAR), which at depth 60 is
# 4e-14 Ha or less for HF/6-31G, 6e-9 for H2O/STO-3G and 2.4e-6 for N2/STO-3G's inner-valence
# 2sigma_g (Z 0.56; 3.5e-2 Ha at depth 30; 4.3e-6 in an equally valid run, the same Psi0 on a
# dense H); MgO/6-31G's main poles move by at most 5e-5 eV from 30 to 60. An (N - 1)-sector step
# costs a third of an N-sector one at the panel's largest space (0.20 s against 0.68 s, 1.02M and
# 3.3M determinants), and the hole costs 4 to 15 % of the FCI rung at D = 30 (NH3, Ne, H2O and HF,
# measured).
FCI_SPLIT_HOLE_DEPTH = 60
# The FCI rung's half-depth check (Ha, `SingleReference.GW.fci_vertex_split.fci_vertex_split`):
# the G0W_FCI quasiparticle root at depth D against D/2, both from the leading block of the same
# tridiagonal matrix (bitwise a separate D/2 run). A change above FCI_SPLIT_HALF_DEPTH_BAR is
# flagged ('fci_split_depth_unconverged'). The change bounds the error of the D/2 value; the
# depth-D error is orders of magnitude smaller (N2/STO-3G's 2sigma_g at D = 40: a 1.1e-3 eV change,
# a 1.5e-12 eV error; MgO/6-31G sigma at D = 30, before the Lanczos vectors were kept off |Psi0>:
# 1.2e-3 eV and 4.7e-7 eV), so the flag is conservative. D = 10 against 5 moves the pilot's roots
# by 3.0e-6 (Ne/cc-pVDZ) to 6.8e-4 Ha (LiH/cc-pVDZ); D = 40 against 20 by 1.4e-10 Ha or less
# (H2O/6-31G).
FCI_SPLIT_HALF_DEPTH_BAR = 1e-5
# The exact hole's Ritz pairs (Ha, `SingleReference.GW.fci_vertex_split.fci_vertex_split`): a Ritz
# value lies within its residual bound beta_D |U_D-1,k| of a cation energy, so a pole whose bound
# is below FCI_SPLIT_HOLE_RESIDUAL_BAR is certified as a cation state to within it. A main pole
# whose bound exceeds the bar is flagged ('fci_split_depth_unconverged'). Above the bar a pole is
# not certified: it may be a quadrature node standing for unresolved satellites (HF/6-31G's second
# largest weight sits at 73.9, 72.4 and 72.5 eV at depth 30, 60 and 120, its bound 0.20 Ha at 60)
# or a converged state whose bound overstates its error, which is about bound^2 / gap (N2/STO-3G's
# 2sigma_g: its second pole's bound 1.9e-5 Ha, 3e-10 Ha from the dense cation state). Measured at
# depth 60: main poles 3e-18 to 6e-9 Ha (HF/6-31G, H2O/STO-3G, N2/STO-3G's outer valence), 2.4e-6
# Ha for N2/STO-3G's 2sigma_g, which a dense diagonalization of the cation puts 1e-10 eV from it;
# 0 at an invariant subspace (two-electron spaces). The bounds depend on rounding and on Psi0's
# error, by a factor of 2 at the 1e-6 Ha level (N2's 2.4e-6 is 4.3e-6 in an equally valid run, the
# same Psi0 on a dense H): a margin of 2 to 4 below the bar there.
FCI_SPLIT_HOLE_RESIDUAL_BAR = 1e-5
# The FCI rung's lowest excitation (its `min_omega_ev`,
# `SingleReference.GW.fci_vertex_split.fci_vertex_split`) is the lowest Ritz value whose weight
# exceeds FCI_SPLIT_LOWEST_POLE_WEIGHT of the total weight sum_q |Q O_pq Psi0|^2 of
# Sigma_pp (relative). Without reorthogonalization the states the start vectors do not couple to
# (triplets, other symmetries) are seeded by rounding and converge with relative weights of 6e-21
# or less: Ne/6-31G's HOMO the largest measured (7e-24 at D = 40, 5.5e-21 at D = 60 and 80; 1.8e-17
# at D = 80 before the Lanczos vectors were kept off |Psi0>), 3e-27 or less for LiH/cc-pVDZ (also
# at 3.0 A: 0.90 eV against the lowest coupled 1.57 eV), He/cc-pVTZ, H2/cc-pVTZ, Ar and BeH2 in
# 6-31G at D = 40 to 80; H2/cc-pVDZ's triplet sits at 10.68 eV against the lowest coupled singlet
# at 13.91 eV. The lowest coupled poles measured carry 2.3e-6 of it or more (H2O/STO-3G).
FCI_SPLIT_LOWEST_POLE_WEIGHT = 1e-12
# The exact main pole (the one-hole pole of largest weight) is ambiguous, and flagged
# ('fci_split_main_pole_ambiguous', `SingleReference.GW.fci_vertex_split.fci_vertex_split`), when
# its weight is QP_WINDOW_Z_MIN or less (no quasiparticle by weight) or when the other Ritz values
# within FCI_SPLIT_SECOND_POLE_WINDOW (Ha) of it together carry FCI_SPLIT_SECOND_POLE_RATIO of its
# weight or more: a pole that near could be the one a G0W root lies closest to, the window being
# about twice the largest split the pilot found (the Sigma side of LiF/6-31G, 1.71 eV = 0.063 Ha).
# A sum, so that a quadrature node standing for several satellites counts with their total weight.
# Measured: nothing within the window for the valence orbitals of HF/6-31G, LiH/cc-pVDZ,
# H2O/STO-3G and N2/STO-3G (main weights 0.82 to 0.96); 0.268 against 0.5 x 0.563 for N2/STO-3G's
# inner-valence 2sigma_g (a satellite of weight 0.263 2.48 eV away).
FCI_SPLIT_SECOND_POLE_RATIO = 0.5
FCI_SPLIT_SECOND_POLE_WINDOW = 0.1
# pyscf's direct_spin1 Davidson for the FCI ground state
# (`SingleReference.GW.fci_vertex_split.ground_state`): FCI_CONV_TOL within FCI_SPLIT_MAX_CYCLE
# iterations, else flagged ('fci_split_ground_not_converged'; measured 11 to 32 iterations up to
# the panel's 3.3M determinants, MgO/6-31G the most; pyscf's default is 100). Its max_memory is
# this job's share of a SLURM allocation (`Base.utils.parallel.memory.allocation_max_memory_mb`)
# and off SLURM FCI_SPLIT_MAX_MEMORY_MB (MB of 1e6 bytes), past which pyscf keeps its subspace on
# disk; the same allowance bounds the memory pre-flight below.
FCI_SPLIT_MAX_CYCLE = 300
FCI_SPLIT_MAX_MEMORY_MB = 8000
# The memory pre-flight (`SingleReference.GW.fci_vertex_split.check_memory`) refuses, before any
# work, an active space whose peak exceeds that allowance: the larger of the Davidson's
# FCI_SPLIT_DAVIDSON_VECTORS N-sector vectors (27 to 31 measured up to the panel's 3.3M
# determinants, 0.72 to 0.82 GB there) and the hole's Lanczos basis, FCI_SPLIT_HOLE_COPIES times
# FCI_SPLIT_HOLE_DEPTH (N - 1)-sector vectors (the house Lanczos stacks its stored vectors at every
# step, so the list, the previous stack and the new one are alive at once: NH3/6-31G 504 MB under
# tracemalloc against 3 x 60 x 2.9 MB; 1.47 GB at the panel's 1.02M determinants). The FCI rung
# holds about seven N-sector vectors. LiF or BeO in 6-31G with ncore = 1 (38M determinants in N)
# would need about 21 GB.
FCI_SPLIT_DAVIDSON_VECTORS = 32
FCI_SPLIT_HOLE_COPIES = 3
# The active Fock matrix h1 + 2 J - K of the CASCI integrals must be diag(mo_energy[ncore:]) to
# FCI_SPLIT_FOCK_BAR (Ha, `SingleReference.GW.fci_vertex_split.active_hamiltonian`), else flagged
# ('fci_split_fock_not_diagonal'): the split's G0 and its rungs take the HF energies as canonical.
# pyscf's default SCF convergence (1e-9 Ha) leaves 2.5e-7 to 4.0e-7 Ha (HF, H2O, LiF, BeO in
# 6-31G), conv_tol = 1e-12 9e-10 to 6.9e-8 Ha (the panel, MgO the most).
FCI_SPLIT_FOCK_BAR = 1e-6
# <S^2> of the reference state |Psi0> above FCI_SPLIT_SPIN_SQUARE_BAR is flagged
# ('fci_split_ground_not_singlet', `SingleReference.GW.fci_vertex_split.ground_state`): the
# M_s = 0 space holds the triplets too, and the split assumes the singlet. Measured 6e-17
# (HF/6-31G) to 5e-16 (MgO/6-31G, whose lowest triplets, a degenerate pair, lie 0.34 eV above in
# a three-root M_s = 0 Davidson). It reads |Psi0>'s own spin only. pyscf's default guess is the
# determinant of lowest diagonal energy, the closed-shell HF determinant for every panel system,
# and from it the Davidson keeps the guess's spatial and alpha-beta symmetry, so a lower triplet
# is not reached from the HF determinant and goes unflagged (MgO/STO-3G with ncore = 6: its 3Pi
# lies 0.234 eV below |Psi0>, <S^2> 8e-15). A triplet the solver does reach is flagged: from an
# open-shell guess (C2/STO-3G, ncore = 4, whose lowest level is a degenerate triplet pair) or by
# pyscf's exact diagonalization of 400 determinants or fewer (O2 as an RHF singlet in STO-3G,
# ncore = 4); <S^2> = 2.0 for both.
FCI_SPLIT_SPIN_SQUARE_BAR = 1e-6
# The screened tadpole T_c of G0W0@HF (`SingleReference.GW.screened_tadpole`). Its linearized-GW
# density is summed over the RPA states in blocks whose working set, the block's amplitudes w^s_ia
# and their ratios and the w^s_ik ((2 n_ov + nocc^2) doubles a state), stays within
# SCREENED_TADPOLE_BLOCK_GB (GB of 1e9 bytes), and its virtual-virtual contraction over the
# auxiliary index in chunks of the same budget; the density does not depend on the blocks
# (tests/test_screened_tadpole.py). Without a fit (no df_coeff, no mf.with_df) the factor is the
# exact one of `Base.pyscf.pyscf_interface.get_density_fitting_coefficients`, an eigendecomposition
# of the nmo^2 x nmo^2 ERI matrix, refused before any work where that matrix alone exceeds
# SCREENED_TADPOLE_EXACT_FACTOR_GB (more than 105 orbitals at 1 GB).
SCREENED_TADPOLE_BLOCK_GB = 0.5
SCREENED_TADPOLE_EXACT_FACTOR_GB = 1.0
# Reused by `SingleReference.GW.fci_vertex_split`, each with its reader there: FCI_CONV_TOL (the
# ground state's Davidson, `SingleReference.GW.fci_vertex_split.ground_state`); QP_DEGENERACY_TOL
# (the degenerate level of `SingleReference.GW.fci_vertex_split.level_members`, the house's one
# separation, which picks the default HOMO-1 level, and of
# `SingleReference.GW.fci_vertex_split.check_core`, which refuses an ncore that splits a degenerate
# occupied level); QP_WINDOW_Z_MIN (a G0W rung's root at or
# below it is no quasiparticle, flagged 'fci_split_rung_no_quasiparticle', and an exact main pole
# at or below it is ambiguous: less than half the spectral weight either way);
# ACTIVE_SPACE_VERTEX_TOL (a start vector O_pq|Psi0> whose norm is below it carries no pole of the
# FCI rung, as an absent vertex).

# The Matsubara backend of the Hedin cycles (`SingleReference.HedinCycles.matsubara`).
# HEDIN_FACTOR_TOL: Coulomb factors of a system are the eigenvectors of the (ij),(kl) matrix of its
# two-electron integrals whose eigenvalue is above this fraction of the largest (the matrix is
# positive semidefinite, and the rest is rounding of exact zeros). Numerics.hedin.factor_cut (None by default)
# cuts the factors of every response further (backend.leading_factors) and leaves the start line and the values
# of the Hartree and exchange self-energies on all of them: on the FCI panel's frozen-core active spaces a cut of
# the start too would move its HF levels by up to 4.8 meV at 1e-4 (Ne/6-31G's 2s, He/cc-pVDZ's 1s) and by at most
# 0.08 meV at 1e-6, while the cut on the responses alone moves He/cc-pVDZ's cycle-2 HOMO by +0.34 meV at 1e-4
# (M4, 2026-11-27, m4_scans/factor_cut.py and factor_cut_qp.py in the notes).
HEDIN_FACTOR_TOL = 1e-12
# HEDIN_IRREP_TOL: the point group's blocks (cost lever 4, 2026-12-18). A system with irreps (systems.from_pyscf on a
# molecule that pyscf ran with symmetry) takes its Coulomb factors one pair irrep at a time and drops the two-electron
# integrals' elements between pair irreps, and its start line diagonalizes the Fock matrix one irrep at a time and
# drops the Fock matrix's elements between irreps. Each dropped part, relative to the largest element of its array,
# must stay below this, and the one-body part's elements between irreps too: above it from_pyscf builds the system
# without irreps and the start line takes one eigh, with the flag 'hedin_irreps_broken'. What it lets through is
# rounding in pyscf's integrals, which grows with the diffuse functions of the basis: between pair irreps 0.0 on
# Ar/6-31+G*, 7.3e-12 on N2/6-31+G*, 3.5e-10 on CH4 and 3.1e-9 on SiH4 in aug-cc-pVTZ, whose one-body parts keep the
# group to 3.9e-13 and 1.2e-11 (ADA job 1007729, 2026-12-24). At 1e-10, the value until 2026-12-28, those two
# molecules lost their irreps, and that job's runs of them were killed for their memory. At 1e-7 the bound costs
# little: with random couplings of that size planted in all these elements of the integrals and the one-body part at
# once, leaving them out moves the levels and SG-I/L's cycle-2 IPs by at most 0.1 meV on Ne/6-31G, whose 2p level spans
# three irreps, and by 0.003 meV on H2O/6-31G (2026-12-28). A geometry that breaks the group is caught by
# HEDIN_ORTHONORMAL_TOL, and orbitals labelled wrongly couple irreps by orders of magnitude more.
HEDIN_IRREP_TOL = 1e-7
# HEDIN_ORTHONORMAL_TOL: from_pyscf takes the mean field's orbitals C as an orthonormal basis and, where pyscf ran
# with symmetry, refuses them where max |C^T S C - 1| (S the atomic orbitals' overlap) is above this. pyscf takes a
# point group wherever the geometry holds it to pyscf.symm.geom.TOLERANCE (1e-5 Bohr) and builds its symmetry-adapted
# orbitals without moving the nuclei, so they are off by about the geometry's own deviation from the group: 8.4e-7 on
# H2O/6-31G with one H moved 3e-6 Bohr out of its plane, 7.7e-8 on GW100's uracil and 2.1e-9 on its sodium hexamer
# (STO-3G, the other 100 GW100 structures holding their groups to 1e-13), and 7.0e-5 on CH4/6-31+G* at a tolerance of
# 1e-3 Bohr (lever 4's review B.4 and its port's review B.1, 2026-12-18). A geometry that holds its group to rounding
# gives rounding (2.0e-15 on H2O/6-31G, 1.2e-14 on CH4/6-31+G* at its tier B geometry). Without symmetry pyscf's
# orbitals are orthonormal to rounding (1.2e-11 on C2H2/aug-cc-pVTZ, growing about as the machine epsilon over the
# overlap's smallest eigenvalue), and from_pyscf does not check them.
HEDIN_ORTHONORMAL_TOL = 1e-10
# HEDIN_SCF_TOL, HEDIN_SCF_MAX_ITER: the start line's aufbau SCF (Hartree or Hartree-Fock, with DIIS)
# stops when the commutator max |FD - DF| of the current density and the density change of the next step are both
# below HEDIN_SCF_TOL, and is refused after HEDIN_SCF_MAX_ITER iterations. Until 2026-12-04 the commutator needed
# only to be below the square root of HEDIN_SCF_TOL: on the Hubbard dimer, whose DIIS errors are collinear, a
# singular DIIS solve gave the density back on some ADA nodes and ended the SCF at a commutator of 2e-8 (2e-10 to
# 4.5e-9 in cycle 1's chi / U), and the workstation itself stopped 3.3e-12 Ha short in F. The converged starts
# reach commutators of 6.4e-14 or less on the FCI panel's heaviest system (NaCl/6-31G without a frozen core) and
# 1.3e-14 or less on the dimer up to U = 2t. They take about as many iterations as before (half as many on the
# dimer, at most two more on the molecules: Ne/6-31G's (HF) start from pyscf's density and N2/STO-3G's (H) start in
# spatial orbitals), at most 3.1 s on one thread (MgO/6-31G in spin orbitals from (H), as before), against minutes to
# hours for a cycle (m6_stage_d/gap_jobs_2026-12-04/start_scf_check/check_strict_stop.py in the Hedin notes).
HEDIN_SCF_TOL = 1e-12
HEDIN_SCF_MAX_ITER = 500
# HEDIN_SCF_DIIS: the start's DIIS keeps the last HEDIN_SCF_DIIS pairs of Fock matrix and error vector.
# HEDIN_SCF_DIIS_RCOND: DIIS solves for its coefficients by least squares on the differences of the error vectors
# and drops the singular values below HEDIN_SCF_DIIS_RCOND times the largest. On the dimer at eps (site energies 0
# and 0.4t), with the extrapolated Fock matrix perturbed by 1e-16 relative rounding over 20 seeds, cuts from 1e-12
# to 1e-6 end on the same F to 6e-17 in fixed iterations, while numpy's own cut (machine precision) and 1e-14 keep
# rounding directions and let the iterations vary from 4 to 10 and F by 4e-14 (check_strict_stop.py).
HEDIN_SCF_DIIS = 8
HEDIN_SCF_DIIS_RCOND = 1e-10
# HEDIN_SCF_STALL: a DIIS step of the start's SCF that moves the density by less than HEDIN_SCF_STALL times the
# commutator has stalled, and DIIS restarts from a plain step. A step toward self-consistency moves the density by
# about the commutator over a level spacing, so by at least 1e-3 of it for levels within 1000 Ha, while the stall
# of the ADA nodes gave the density back exactly (a change of 0 at a commutator of 2e-8). A test on the change alone
# (below scf_tol) also caught good steps near convergence: at scf_tol = 1e-14 the dimer's (H) start at U = t moved
# 3.4e-15 at a commutator of 1.3e-14, and the plain steps that replaced it stayed there for 500 iterations.
HEDIN_SCF_STALL = 1e-6
# HEDIN_GAP_MIN (Ha): a start line whose gap between the highest occupied and the lowest empty level
# is below this has no room for the chemical potential, and the Matsubara cycles at low temperature
# are refused (the Hartree line of a one-electron system, whose level is degenerate and half filled).
HEDIN_GAP_MIN = 1e-6
# HEDIN_START_REFERENCE_TOL (Ha): the HF start's levels against those of the closed-shell RHF its system was built
# from (from_pyscf). A larger difference raises 'hedin_start_off_reference': the SCF ended on another solution
# (N2/STO-3G from the core Hamiltonian's aufbau density: 0.37 Ha off) or the mean field was not converged.
# From the RHF's own density the start reproduces its levels to rounding.
HEDIN_START_REFERENCE_TOL = 1e-4
# HEDIN_SPIN_SYMMETRY_TOL (Ha): the largest max(|F_uu - F_dd|, |F_ud|) of the start's Fock matrix F in the system's
# spin orbitals (u the up block, d the down block) for which MatsubaraBackend.spin_response takes a run on the
# Gamma/W route. A larger asymmetry is a spin-polarized start, whose spin and charge responses couple through the
# Coulomb interaction, and the Gamma/W route's vertex leaves that coupling out (the method page's section on spin
# responses). Measured 2026-12-03 (m6_review_fixes/issue1_open_shell.py in the notes): exactly 0 for the closed
# shells (the Hubbard dimer with two electrons from both starts, H2/STO-3G in spin orbitals from both starts), and
# the exchange splitting of the open shells from (HF): 0.50 Ha for the dimer with one or three electrons at U = t = 1,
# 0.63 Ha for H/6-31G and 0.62 Ha for H2+/STO-3G. The bar lies far from both.
HEDIN_SPIN_SYMMETRY_TOL = 1e-8
# HEDIN_BSE_TOL, HEDIN_BSE_MAX_ITER: the vertex (or L) BSE of a kernel that depends on frequency (the
# cycle-based schemes' kernel at fixed form) is solved by GMRES on the vertex's static part and its part on
# the vertex box, every source and transfer at once, to the relative residual HEDIN_BSE_TOL in at most
# HEDIN_BSE_MAX_ITER iterations. A solve that stops short keeps its result and raises the flag
# 'hedin_bse_not_converged'.
HEDIN_BSE_TOL = 1e-10
HEDIN_BSE_MAX_ITER = 300
# HEDIN_BETA_GAP: the default of Numerics.hedin.beta_gap, the inverse temperature of the Hedin cycles' Matsubara
# backend when Numerics.hedin.beta is None, as beta * gap with the start line's gap: the distance to T = 0 is of
# order exp(-beta gap / 2) = 7e-13. The grids are set by energy, their counts following from beta (Grids.from_section):
# HEDIN_NU_CUTOFF (Ha) the one-particle grid, n_fermion the least with (2 n_fermion + 1) pi / beta >= it,
# HEDIN_OMEGA_CUTOFF (Ha) the boson grid, m_boson the least with 2 pi m_boson / beta >= it, and HEDIN_BOX_GAP
# the vertex box, whose transfers reach HEDIN_BOX_GAP times the start's gap (m_vertex = n_vertex =
# round(beta HEDIN_BOX_GAP gap / (2 pi)), 16 at the default beta). Two rules hold the counts: m_boson at least
# HEDIN_BOSON_BOX_RATIO m_vertex, or Numerics.hedin.boson_box_ratio m_vertex when a run sets it (a transfer near
# the boson grid's edge loses the internal frequencies whose partner leaves the grid, and the two routes lose them
# differently: on H2 the SG difference identity misses by 2.3e-4, 1.2e-3 and 2.9e-3 for m_vertex = 4, 8 and 16
# with m_boson = 32. A ratio of 4 moved the cycle-2 quasiparticles by at most 1.4 meV on He/cc-pVDZ and 0.5 meV
# on Ne/6-31G at half the time, and the 15 Ha cutoff alone moved Ne's HOMO-1 by 15 meV, so 4 is the floor
# measured. On the IP panel (the HOMO and HOMO-1 of 26 labels, 49 rows, ADA jobs 1272356 and 1272507 at 54ebb6d) it
# moved the cycle-2 IPs counting at both ratios by a median 0.12 and 0.13 meV and at most 4.1 and 2.5 meV (SG-I/L,
# SG-Gamma/W), and changed the verdict of hedin_qp_unstable on 3 and 2 rows, against 4 and 8 between two commits at
# the panel's own grid), and n_vertex >= m_vertex (mirroring
# a vertex shears its box by up to m_vertex, and the asymmetry of P^(2) this leaves, where P^(2) should be
# symmetric, falls as n_vertex grows: 1.5e-3, 8e-5 and 6e-6 for n_vertex = 4, 8 and 16 with m_vertex = 4), equal by
# default because a wider fermionic box buys nothing for the SG schemes (H2/6-31G from (HF), SG-I/L cycle 2 at
# m_vertex = 8: n_vertex 8 and 16 agree to eight digits).
# Measured in milestone 3 on ADA (jobs 1253434 and 1254720, 2026-11-26, the user's target about 10 meV) on
# dSigma_pp(i nu_0) of the HOMO and LUMO, cycles 1 and 2 of SG-I/L and SG-Gamma/W, spatial orbitals, default beta,
# against each scan's limit from a power-law tail through its three largest cutoffs:
# - the one-particle grid moves only cycle 2, as its cutoff^-2.7 to ^-3, by 10 meV at 10 Ha on He/cc-pVDZ from (HF)
#   (0.4 meV on H2/STO-3G from (H)) and by 1.6 meV at 20 Ha, at almost no cost (n_fermion barely enters the time).
#   The quasiparticle energies of cycle 2 move more (M4, 2026-11-27, m4_scans/nu_cutoff.py, from (HF), SG-I/L): on
#   He/cc-pVDZ with a 2 Ha box the HOMO and LUMO move by 12.7 and 33 meV from 20 Ha to 160, by 0.14 and 0.12 meV
#   from 40 Ha and by 0.015 meV from 80 Ha, at the same run time, and on H2/6-31G by 0.28, 0.03 and 0.003 meV, the
#   run time 25.5, 26.9 and 30.5 s for 20, 40 and 80 Ha. The densities carry the same cut (as nu_cutoff^-3): the
#   linearized density's count is off by -5.2e-5 and -8.0e-7 electrons at 20 and 80 Ha on He, -1.4e-5 and -2.1e-7
#   on H2/6-31G. Raised to 80 Ha (2026-11-27).
# - the boson grid converges as its cutoff^-3 on H2/STO-3G, H2/6-31G and He/cc-pVDZ, and 15 Ha leaves under
#   0.5 meV on the H2 molecules, 5 to 6 meV on He/cc-pVDZ and about 3 meV on H2O/STO-3G, whose core slows its tail
#   (the cost grows linearly with m_boson).
# - the box decides cycle 2 and misses the target: 1.8 times the gap leaves about 20 meV on H2/STO-3G from (HF) and
#   35 to 110 meV on He/cc-pVDZ, H2/6-31G and H2O/STO-3G (H2O from a 2 to a 3 Ha box still moves by 28 meV). The
#   transfer tail is not the cause (without it, cycle 2 of H2/6-31G moves by 2.5 and 0.8 meV at 4 and 8 transfers,
#   where doubling the box moves it by 38 and 22 meV). Most likely the vertex reaches its 1/Omega decay only beyond
#   about twice the span of the levels (H2/STO-3G, span 1.25 Ha, converges as the box^-2.5 from about 3 Ha). The
#   user kept 1.8 (2026-11-27), and milestone 4 started with the box.
#   Measured in milestone 4 on the quasiparticles of the FCI split's frozen-core active spaces (ADA 1261144,
#   2026-11-30, cycle 2 of SG-I/L and SG-Gamma/W from (HF) at beta = 30 over the gap, against each label's largest
#   box, 12 Ha on He, Ne and Ar and 4 Ha on HCl and HF): at the default box (m_vertex 9, 1.88 times the gap after
#   rounding) cycle 2 moves by 2 to 21 meV on the stable rows of He/cc-pVDZ, Ne/6-31G and Ar/6-31G (up to 179 meV
#   on rows flagged unstable), by 47 meV on HCl/6-31G's HOMO and by 136 to 153 meV on HF/6-31G's (both stable), and
#   the scan's 2 Ha boxes, 0.84 times the gap on He and Ne, move it by 90 to 165 and 167 to 537 meV (until the M4
#   review of 2026-12-01 this reason quoted those as the default box's). About twice the span of the start's levels
#   brings most rows within about 10 meV (He 2.5 to 4.4 meV at 8.2 Ha, 2.4 times its span of 3.4 Ha, Ne 4 to 10 meV
#   at 8.1 Ha, 2.1 times its 3.9, Ar's HOMO 4 meV at 4.1 Ha, 2.0 times its 2.0), while Ar's HOMO-1 is still about
#   21 meV off at 4.1 Ha, and the IP benchmark's own boxes leave up to 15 meV on Ne's 2s and about 20 meV on Ar's
#   3s. Small boxes also leave most quasiparticles flagged 'hedin_qp_unstable'. Numerics.hedin.box_span sets the
#   box in units of that span. The benchmark ran beta = 30 over the gap and box_gap from twice the span rounded to
#   0.1 Ha (one transfer off box_span = 2 on six of its 26 labels) with factor_cut = 1e-4. The default stays 1.8
#   times the gap for the tests (the user's choice of 2026-11-27): twice the span cost both SG schemes 2.3 to 15.2
#   hours on 14 forked workers on the panel's 16-orbital ionic active spaces (about 1 to 8 node-hours each).
# The counts grow with beta, so a small start gap makes every cutoff expensive (H2/6-31G from (H): beta 166).
HEDIN_BETA_GAP = 56.0
HEDIN_NU_CUTOFF = 80.0
HEDIN_OMEGA_CUTOFF = 15.0
HEDIN_BOX_GAP = 1.8
HEDIN_BOSON_BOX_RATIO = 8
# HEDIN_THERMAL_TOL, HEDIN_THERMAL_FACTOR: a cycle's line whose level nearest the chemical potential is
# occupied at the run's beta by more than HEDIN_THERMAL_TOL, and by more than HEDIN_THERMAL_FACTOR times the
# start's nearest level, raises 'hedin_line_near_mu': the cycles can bring a level closer to mu than the start
# has it (H2/STO-3G from (H): the cycle-1 line's lowest empty level 0.2 Ha above mu, occupied by 0.019 at
# beta = 20 and 4.6e-7 at the default 74), and the temperature set by the start's gap no longer keeps them at
# T = 0. A larger Numerics.hedin.beta removes it.
HEDIN_THERMAL_TOL = 1e-6
HEDIN_THERMAL_FACTOR = 10.0
# HEDIN_DIAGNOSTICS_MAX_N: the largest number of orbitals of the run (spin orbitals, or spatial orbitals for a closed
# shell in spatial form) for which MatsubaraBackend.cycle_diagnostics forms
# the start's BSEs densely in pair space (an (N^2, N^2) eigenvalue problem, 2.6e6 elements at 40), for the
# smallest eigenvalue of 1 - K chi(0). Above it start_bse_min and start_bse_lowest are (None, None).
HEDIN_DIAGNOSTICS_MAX_N = 40
# HEDIN_QP_PADE_POINTS: the default of Numerics.hedin.qp_pade_points, the Matsubara points with nu > 0, lowest
# first, through which the quasiparticle module of the Hedin cycles (HedinCycles.matsubara.quasiparticles)
# continues the frequency-dependent part of a cycle's dSigma_pp = (Sigma^(n) - Sigma^(0))_pp by the fit
# HEDIN_QP_CONTINUATION names (all of them when the grid has fewer, the name being the Pade's and the count that of
# either fit). With 64 the roots of cycle 1 equal the house pole sums' to the grid's own error (2.4e-6 to 3.6e-5 Ha
# on H2/STO-3G and He/cc-pVDZ, both starts, with either fit). HEDIN_QP_ETA (Ha), HEDIN_QP_WINDOW (Ha),
# HEDIN_QP_CAUSAL_TOL: the continued dSigma_pp is read on w + i HEDIN_QP_ETA at 4001 points within HEDIN_QP_WINDOW
# of the root (5e-4 Ha apart, so that eta spans 20 of them and a pole near the axis is resolved, and a window about
# a valence gap wide, which holds the satellites near the root), and a positive Im whose integral is above
# HEDIN_QP_CAUSAL_TOL of the integral of |Im| raises 'hedin_qp_negative_weight': clean fits gave 0 on the small
# systems it was set on (cycle 1 of H2/STO-3G and He/cc-pVDZ, cycle 2 of H2/6-31G from (HF)) and flagged ones 0.07
# to 0.93 (cycle 2 on H2/STO-3G). On the IP benchmark's panel (2026-12-01) it fires on about half the rows the
# quasiparticle rule keeps, cycle 1's included (18 of its 49 rows), and on Ar/6-31G it comes and goes with beta, so it
# marks the fit as much as the vertex. It is reported, not used to leave rows out. HEDIN_QP_WINDOW is also how far from
# the level a root with Z up to CLOSED_FORMS_Z_MAX may lie to count as the quasiparticle. HEDIN_QP_STABILITY_TOL (Ha):
# a root that moves by more when the fit keeps the lowest half of its points, or a fit without a root, raises
# 'hedin_qp_unstable': stable roots move by 0 (cycle 1) to 5e-6 Ha (cycle 2 on H2/STO-3G and H2/6-31G), an
# unstable one by 4.1e-4 (H2/STO-3G from (H), SG-I/L's HOMO). Measured 2026-11-27 with the Thiele-Pade fit.
HEDIN_QP_PADE_POINTS = 64
HEDIN_QP_ETA = 0.01
HEDIN_QP_WINDOW = 1.0
HEDIN_QP_CAUSAL_TOL = 1e-2
HEDIN_QP_STABILITY_TOL = 1e-4
# HEDIN_QP_CONTINUATION: the default of Numerics.hedin.qp_continuation, the fit by which the quasiparticle module of
# the Hedin cycles continues the frequency-dependent part of a cycle's dSigma_pp (above) from the Matsubara axis, one
# of HEDIN_QP_CONTINUATIONS: 'aaa', the AAA rational fit (AAAFit, stopped at the relative error AAA_RTOL or at half
# the points as support points, 32 of the 64), or 'pade', the Thiele-Pade fit in greedy order (PadeFit), the
# backend's until 2026-12-08, which reproduces the quasiparticles continued before then. Set by ADA job 1273616
# (2026-12-08), both fits through the same 64 saved points of SG-I/L's cycle 2 from the Hartree-Fock start on 16
# molecules of the ionization-energy panel (46 rows: the highest occupied level, the next lower one and the lowest
# empty one). The AAA kept the 44 rows the Pade keeps and one more (Ar/cc-pVDZ's second highest occupied level,
# 0.85 meV from its exact root), its mean absolute error against the exact roots (the closed form of the cycle at
# T = 0) on the 44 rows was 1.7 meV against the Pade's 1.8, and relative noise of 1e-14 on the 64 values moved its
# roots by a median 0.004 meV (at most 0.29) against the Pade's 0.008 (at most 0.46).
HEDIN_QP_CONTINUATIONS = ('aaa', 'pade')
HEDIN_QP_CONTINUATION = 'aaa'
# The excitation module of the Hedin cycles (HedinCycles.matsubara.excitations), which continues the diagonal of a
# cycle's density response chi^(n)(i Omega_m) over the whitened Coulomb factors by one set-valued AAA fit (AAAFit)
# through the transfers -M .. M (Omega_m = 2 m pi / beta) and reads its poles. Measured 2026-12-03 at beta = 100 / Ha
# (H2/6-31G, H2O/6-31G and MgO/6-31G with their cores frozen, H2O/STO-3G at beta = 200 / Ha).
# HEDIN_EXC_TRANSFERS: M at cycle 1 (min(m_boson, it)). With 64 the six lowest TDHF excitations of H2O/6-31G (32 in
# all) come within 3e-6 Ha of the Casida roots, against within 6e-6 Ha at 32 transfers, and 96 or 128 add nothing
# (the fit stops at 36 to 43 support points, rounding being reached): what the imaginary axis does not resolve, more
# transfers do not resolve either. A cycle from 2 on is fitted on its vertex box (M = m_vertex).
# HEDIN_EXC_WEIGHT_MIN: a pole is an excitation when the modulus of its strength (the sum over the factors of its
# residues) is at least this fraction of the fit's largest. The thermal poles of a finite beta hold 3e-7 and 2e-8 of
# it on H2/6-31G from (H) (levels 0.17 Ha from the chemical potential), spurious pole-zero pairs 1e-12 and less, the
# weakest excitation of H2O/STO-3G 0.2. A beta at which thermal poles reach the bar would report them.
# HEDIN_EXC_SIGN_TOL: the sign test (a positive eigenvalue of the Hermitian part of [chi(i Omega_m) +
# chi(-i Omega_m)] / 2 above this fraction of its largest modulus raises 'hedin_exc_sign'): stable responses reach
# 2e-16 to 5e-15 by rounding (cycle 1 of every system above), MgO/6-31G from (HF), whose TDHF has an imaginary
# singlet mode (omega^2 = -4.0e-4 Ha^2, a negative eigenvalue of A - B), 0.10 at m = 1.
# HEDIN_EXC_IMAG_TOL: a determined excitation (below) whose |Im| is above this fraction of its energy raises
# 'hedin_exc_complex'. Cycle 1 gives 1e-13 (H2/6-31G) to 1e-7 (H2O/STO-3G), the lowest excitation of cycle 2 on
# H2/6-31G 9e-7 to 1.3e-5 (the vertex box's truncation and the response's lack of reciprocity), 77 times below the bar
# at the least.
# HEDIN_EXC_STABILITY_TOL (Ha): an excitation that moves by more when the fit keeps |m| <= 3 M / 4 raises
# 'hedin_exc_unstable' and is not determined. The move is the continuation's stability on the data it is given. At
# cycle 1, whose response is exact on the axis, it follows the error: on H2O/6-31G it is 2e-9 to 1e-6 Ha for the six
# lowest excitations (errors 2e-10 to 3e-6) and 1e-3 to 9e-3 for the next four (errors 7e-4 to 1e-2). From cycle 2
# on both fits read the same box-truncated response, so a truncation error smooth in Omega_m shifts both alike and
# the move does not bound the error (that needs the excitation at a larger box). Cycle 2 on H2/6-31G
# (m_vertex = 16) moves the lowest by 8e-6 (cycle-based I/L), 5e-5 (SG-I/L) and 4e-4 (SG-Gamma/W, from (HF)), the
# next ones by 5e-3 and more. As HEDIN_QP_STABILITY_TOL.
HEDIN_EXC_TRANSFERS = 64
HEDIN_EXC_WEIGHT_MIN = 1e-6
HEDIN_EXC_SIGN_TOL = 1e-8
HEDIN_EXC_IMAG_TOL = 1e-3
HEDIN_EXC_STABILITY_TOL = 1e-4
# HEDIN_STATIC_RATIO_RCOND: excitations.static_ratio keeps the modes of -chi^(1)(0) above this fraction of its
# largest |eigenvalue|. The total charge (and the total spin), which no static field moves in a gapped system, keeps a
# thermal remnant of about x exp(-x / 2) of the largest mode, with x = beta gap (beta the inverse temperature, gap the
# start's gap), as the levels lie half a gap from the chemical potential. On the Hubbard dimer at beta = 20 / t,
# where x = 40, it lies at 9.1e-8 (half filling) and 6.8e-8 (site energies 0 and 0.4t) of the staggered mode, against
# the estimate's 8.2e-8 and 5.6e-8. So the bar drops the remnant only for x above about 35, with a margin of ten near
# x = 40 and 4e-11 at the default x = HEDIN_BETA_GAP = 56. Below about 35 the remnant can be kept, and
# excitations.static_ratio_of raises 'hedin_static_thermal' where the estimate exceeds the bar. Not measured on
# molecules, where a factor that barely meets the particle-hole pairs could lie near the bar.
HEDIN_STATIC_RATIO_RCOND = 1e-6
# HEDIN_BSE_RESTART: the GMRES restart length of the BSE of a kernel at fixed form (Numerics.hedin.bse_tol,
# bse_max_iter). At U <= t on the Hubbard dimer GMRES converges in 8 to 21 iterations, well inside one cycle, and 60
# keeps the Krylov basis (61 vectors of the vertex's size, scipy keeping restart + 1) small next to the tangents' own
# arrays. That no longer holds for the inner BSE of the cycle-based schemes' cycle 3 (Tangents._kernel_solve), whose
# vectors have N_aux times the vertex's sources: its basis of 61 vectors takes 0.33 GB a worker on H2/6-31G at
# beta = 20 / Ha, n_fermion = m_boson = 32, n_vertex = 8 and m_vertex = 4 (Tier 2's grids until 2026-12-08), beside
# the second-order arrays' 0.72 GB, and the memory model counts it (MatsubaraBackend._inner_gmres_bytes, since
# milestone 5's review).
HEDIN_BSE_RESTART = 60
# HEDIN_CONFLUENT: two Matsubara poles of the Hedin backend closer than this (in Hartree) are treated as one
# in a divided difference (the triangle weights of tangents.py and the tail of two lines of backend.py).
HEDIN_CONFLUENT = 1e-9
# HEDIN_CONFLUENT_BETA: two Matsubara poles with the same shift whose levels lie closer than HEDIN_CONFLUENT_BETA / beta
# (in Hartree, at least HEDIN_CONFLUENT) are one cluster in the divided differences f[x_0, ..., x_k] (k = 1 to 3) of the
# Fermi function f (tangents.fermi_dd2 and _dd3, second_order._dd4), three or four points when all lie within that width
# of the first (so they can span twice the width). Over the points of one cluster a difference is the Taylor series of f
# about their mean m through the seventh derivative, sum_j f^(k+j)(m) / (k+j)! h_j(x - m), with h_j the complete
# homogeneous symmetric polynomials of the offsets (tangents.fermi_cluster_dd). Over points farther apart it is the
# recursion, its differences of f formed from the side where f is small (1 - f = expit(beta x) for two occupied levels,
# tangents._fdiff). Measured (2026-12-01) against 60-digit differences over 3000 configurations (pairs, triples and
# quadruples, spacings from 1e-10 / beta to 1 / beta around deep occupied levels, mu and virtual levels, some points at
# another shift, 1500 at beta = 5 and 1500 at 60, test_hedin_cycles_cycle3): the worst errors at 4e-2 are 1.1e-15 beta,
# 3.9e-14 beta^2 and 5.8e-13 beta^3 for k = 1, 2, 3, and a scan of the width found these sample maxima within a factor
# of five from 2e-2 to 5e-2. The samples miss the series' worst geometry (the first point in the middle, the others near
# the width on either side, beta m near +-0.5), where its truncation reaches 2.4e-13 beta^2 and 6.2e-12 beta^3 at 4e-2
# (the check measures that geometry too) and would reach 1.9e-11 beta^3 at 5e-2. A larger width lets the series'
# truncation grow (as the width to the fifth power for four points), a smaller one the recursion's rounding, which
# divides by the gaps k times, and milestone 5's second review put their balance at the worst geometry near 3.3e-2 to
# 3.6e-2, so 4e-2 is close to it. Milestone 5's review (issue 3) found third differences of two occupied levels 1e-6 Ha
# apart off by order 1e2. Over the same configurations at beta = 5 the code before it (HEDIN_CONFLUENT alone, the
# differences of f taken near 1) misses by up to 2.0e-8 beta, 4.1 beta^2 and 6.2e8 beta^3 (levels near beta x = -8 about
# 1e-8 / beta apart), and a first fix (a cluster's leading term alone, at 1e-3) by up to 4.4e-9 beta, 1.1e-6 beta^2 and
# 9.1e-4 beta^3, where that term meets a recursion that divides by a gap just above the width.
HEDIN_CONFLUENT_BETA = 4e-2
# HEDIN_TILE_GB: the working set, in GB, of one block of the tangent engine's sums over internal bosonic
# frequencies when Numerics.layout.tile_gb is None (the sums run in blocks of frequencies that fit it).
HEDIN_TILE_GB = 0.25
# HEDIN_TRANSFER_SYMMETRY_TOL: the tangent engine fills the transfers -m of the vertex box from +m by time reversal,
# X(nu_n; Omega_-m) = conj X(nu_{-n-1}; Omega_m), where the factors and the line's one-body part are real and the
# line's self-energy, the coupling, the static vertex, the vertex's part on the vertex box (cycle 3) and the perturbed
# line's direction (its static part and its part on the box) each equal the complex conjugate of their mirror to this
# fraction of their largest element (Tangents._mirrored). The tangents built from them (of the vertices, the
# couplings and the lines) are taken to inherit the relation, as every operation on them commutes with time reversal,
# and are not checked: the mirror checks of test_hedin_cycles_speedups, _cycle3 and _cycle3_kernels compare the
# filled transfers with those computed in full (to 1.4e-15, 6.6e-16 and 2.5e-15 relative). Measured (2026-11-30,
# the cost-reduction plan): the cycle-2 vertex box of SG-Gamma/W obeys the relation to 1.2e-15 to 4.0e-15 relative on
# H2/6-31G and H2O/STO-3G from both starts, and the static vertex on the boson grid exactly, so 1e-12 admits every
# real Hamiltonian's direction with room for rounding and refuses a complex one, which fails by order one (the checks
# that the factors and the one-body part are real compare each with its conjugate since 2026-12-01: until then they
# compared the conjugate with itself and could not fail).
HEDIN_TRANSFER_SYMMETRY_TOL = 1e-12
# HEDIN_PARTIAL_FRACTION_GAP: on the start line the self-energy tangent's static map (Tangents._static_fractions, the
# cost reduction's lever 1, 2026-12-11) writes the product of its two lines as partial fractions,
# g_b(y + O) g_c(y) = [g_c(y) - g_b(y + O)] / (i Omega + x_c - x_b) with g_b(y) = 1/(i y - x_b), so that its sums over
# the boson frequencies run once per call and not once per transfer, wherever the denominator is at least this fraction
# of the boson spacing 2 pi / beta (tangents.fraction_gap). The other pairs keep the direct product: they occur at
# Omega = 0 alone, since a bosonic Omega != 0 is at least the spacing, and are the diagonal b = c and the levels closer
# than the gap (tangents.fraction_pairs). A fraction subtracts two sums and divides by the denominator, so its rounding
# is about (|x| + |nu|) / |i Omega + x_c - x_b| times the direct product's (x the levels, nu the vertex box's fermion
# frequencies). Measured (2026-12-14, the review of lever 1) on a synthetic map at beta = 55.41 / Ha (box n_vertex 30,
# m_boson 120, levels over 4 Ha) against 34-digit sums: 7.1e-15 relative for a pair at 1.0001 times the gap and
# 1.8e-14 for a level at -2.9 Ha with itself at the first transfer (the largest), where the direct product stays at
# 2.7e-16 to 3.9e-16. On HF/6-31G at beta = 35.7 / Ha (n_fermion 100, n_vertex 6, m_boson 24, m_vertex 6: level pairs
# at 1.18 and 1.23 times the gap, and degenerate pairs) the self-energy tangents with the fractions agree with the
# direct product to 4.9e-15 (SG-Gamma/W) and 8.0e-15 (SG-I/L) relative.
# Half the spacing keeps the fractions for every pair at Omega != 0, and at Omega = 0 for the levels at least pi / beta
# apart, whose rounding stays within about 2 (|x| + |nu|) beta / (2 pi) times the direct product's.
HEDIN_PARTIAL_FRACTION_GAP = 0.5
# HEDIN_CLOSED_BOSON_SUMS: whether a run of up to two cycles takes the closed boson sums (cost lever 2,
# Numerics.hedin.closed_boson_sums, the method page's section on them, matsubara/dlr.py): step B's sums S2 and S3 of
# the self-energy tangent on the start line, S1's tail beyond the boson grid and the final self-energy sums' tail, all
# summed over every integer transfer from a discrete Lehmann representation of their summands, all three or none. They
# move results by the part of the boson sum that the grid cuts off (relative 6e-3 to 1.8e-2 of Sigma^(1) and
# Sigma^(2) just beyond omega_M at tier B's grids, 0.16 to 0.32 meV in cycle 1's HOMO IPs). Off by default
# (2026-12-17): the results and the numerics' identities of the code before them stay as they were, and a run asks for
# them (Numerics.hedin.closed_boson_sums = True), which its identity then records.
HEDIN_CLOSED_BOSON_SUMS = False
# HEDIN_WEIGHTED_PAIRS, HEDIN_PAIR_WEIGHT_CUT: whether the static vertex BSE on the start line is solved in the orbital
# pairs that carry weight alone (Numerics.hedin.weighted_pairs, the method page's Weighted pairs under The Matsubara
# backend, a cost lever for aug-cc-pVTZ). There the pair propagator is diagonal, chi = diag(F) with F_ab(Omega) = (f_b - f_a) /
# (i Omega + x_b - x_a), and a pair of two occupied or two empty levels has f_b - f_a of order exp(-beta |x|) (x the
# levels from mu): 3e-7 for a level at half the gap at beta = 30 / gap, and exactly 0 in double precision for the deep
# ones. The pairs P whose |F_ab(Omega)| lies above HEDIN_PAIR_WEIGHT_CUT times the largest at that frequency are kept,
# the rest taken as 0, and the Woodbury identity solves the BSE in P: |P|^3 in place of N^6 per boson frequency, about
# 2N n_occ + the pairs of a level within 28 / beta of mu, against N^2 (in aug-cc-pVTZ at tier B's grids 21 to 47 % of
# them, 4.3e3 of 1.9e4 for CH4, whose diffuse empty levels crowd that window). A
# pair left out has a weight below 1e-12 of the largest, so the BSE moves by about that relative, at the level of
# HEDIN_CONFLUENT_PAIR's rounding. Off by default (2026-12-21): results and identities of the code before it stay as
# they were, and a run asks for it (Numerics.hedin.weighted_pairs = True), which its identity then records. The search
# for the start's response poles off the real axis (MatsubaraBackend.start_off_axis_poles) keeps the pairs with
# |f_b - f_a| itself above the cut.
HEDIN_WEIGHTED_PAIRS = False
HEDIN_PAIR_WEIGHT_CUT = 1e-12
# HEDIN_DLR_EPS, HEDIN_DLR_WINDOW, HEDIN_DLR_PANEL_POINTS, HEDIN_DLR_FINEST: the discrete Lehmann representation of the
# closed boson sums (dlr.frequencies, dlr.candidates). Its candidates are HEDIN_DLR_PANEL_POINTS Chebyshev points on
# each dyadic panel from w_max down to HEDIN_DLR_FINEST / beta, mirrored, with 0, w_max = HEDIN_DLR_WINDOW times the
# span of the start's levels (the poles of cycle 2's summands lie at sums of two level differences at most, so twice
# the span holds them, and the window's factor leaves room for a span that the start's levels set a little short), and
# a pivoted QR keeps the candidates whose columns lie above HEDIN_DLR_EPS of the largest. Measured with these values
# (2026-12-11 to 2026-12-14, the prototypes, Ne/6-31G and He/cc-pVDZ at Lambda = 2 beta span = 89 to 90): Sigma^(1)
# from the tail within 4.8e-13 (He) and 1.6e-12 (Ne) of the closed forms of cycle 1 at m_boson = 4 m_vertex, SG-I/L's
# Sigma^(2) within 8.7e-11 of the Richardson limit of the sums on the grid (He), and 18 to 19 frequencies in the
# tail's basis, 26 to 28 nodes with their mirror images.
HEDIN_DLR_EPS = 1e-12
HEDIN_DLR_WINDOW = 2.0
HEDIN_DLR_PANEL_POINTS = 24
HEDIN_DLR_FINEST = 1e-8
# HEDIN_STEPB_FIT_TOL, HEDIN_STEPB_CHECK_POINTS: step B's grid check (dlr.stepb_fit, ClosedSums.reasons). Every
# candidate frequency of the window, in both families of a transfer, is summed against the start line's levels through
# step B's node weights and in closed form at HEDIN_STEPB_CHECK_POINTS fermionic indices of the vertex box (with its two
# innermost), and the largest difference relative to its column's largest sum must stay below HEDIN_STEPB_FIT_TOL at
# every transfer, else the run takes no closed sum ('hedin_closed_sums_grid'). Calibrated (2026-12-17) against step B's
# own error, S2 and S3 over every transfer relative to their size against the grid at m_boson 224, on He/cc-pVDZ
# (SG-I/L, beta = 30 / gap, Lambda 89, m_vertex 14): at m_boson 28, 34, 40, 46, 52, 58, 64 and 112 the check reads 1.7,
# 1.3e-2, 9.1e-5, 9.8e-7, 7.5e-8, 2.5e-8, 2.7e-9 and 2.4e-11, the error 0.14, 1.4e-3, 5.2e-6, 2.1e-7, 6.8e-9, 1.6e-9,
# 2.0e-10 and 1.0e-11 (Sigma^(2)'s 6.8e-3 at 28, 9.8e-8 at 40, 1.3e-10 at 58), so the check bounds the error from 2 to
# 20 times above. 1e-7 passes He from m_boson 51 (the rule m_boson >= 2 m_vertex + Lambda / pi gives 57), where
# Sigma^(2) is within about 1e-10. At tier B's own grids (6-31+G*, m_boson = 4 m_vertex, Lambda 209 to 438) the check
# reads 6.7e-9 (Ar), 1.2e-8 (HCl), 1.6e-8 (NH3) and 1.3e-8 (CH4), and it fails at the 3-row rule's smaller grids (9e-2
# to 30). The check costs 2 to 3 s at those grids, beside 1 s for step B's bases, which the run needs anyway.
HEDIN_STEPB_FIT_TOL = 1e-7
HEDIN_STEPB_CHECK_POINTS = 8
# HEDIN_OFF_AXIS_POLE: how far off the real axis, in boson spacings 2 pi / beta, a pole of the start's response must lie
# to get a column of its own in step B (MatsubaraBackend.start_off_axis_poles, dlr.off_axis_kernel). A start past an
# instability has such poles, and real frequencies alone miss the sums of a pole at i gamma, relative to their largest,
# by 6e-10 at m* = beta gamma / (2 pi) = 0.1, 4e-9 at 0.3, 2e-8 at 0.5, 3e-7 at 0.9, 8e-7 at 1.1, 7e-6 at 1.5, 6e-4 at
# 2.5, 2e-2 to 4e-2 at 3.5 and by all of them from about 4.5 on (2026-12-22, step B's bases of F2 and BN in 6-31+G* at
# tier B's grids and of BN/STO-3G, the three within a factor of 2). A pole nearer than 0.1 is held as well as a real one
# (1e-11 to 4e-9). F2, BN and C2 in 6-31+G* at beta = 30 / gap have their furthest poles, the exchange ladder's, at
# m* = 1.3, 2.1 and 2.4.
HEDIN_OFF_AXIS_POLE = 0.1
# HEDIN_RANKS_TOL: how far the self-energy that one MPI rank finished may lie from rank 0's, relative to its largest
# element, before a run shared by the ranks is refused (MatsubaraBackend.agreed). Below it the ranks take rank 0's.
# Ranks that make parts of one calculation differ by rounding alone, which the closed boson sums amplify the most
# (2026-12-22): factors changed in their last digit move SG-I/L's Sigma^(2) by up to 1.3e-12 (H2O/STO-3G), and two orders
# of the same sums gave SG-Gamma/W's Sigma^(2) up to 4.8e-12 apart (N2/STO-3G, two frozen orbitals, factor cut 1e-3).
# Ranks that hold orbitals of other signs differ by order one. 1e-8 leaves a factor 2000 above the rounding for larger
# molecules and for starts near an instability.
HEDIN_RANKS_TOL = 1e-8
# HEDIN_DLR_TAIL_FIT_TOL, HEDIN_DLR_TAIL_HELD_OUT, HEDIN_DLR_TAIL_PROBES: the held-out residual of the final sums' DLR
# tail (dlr.TailResidual): the summand beyond the vertex box seen through HEDIN_DLR_TAIL_PROBES fixed rank-one probes,
# fitted at the tail's nodes and compared at the other transfers beyond the box, of which a grid must leave at least
# HEDIN_DLR_TAIL_HELD_OUT. Above HEDIN_DLR_TAIL_FIT_TOL a final sum raises 'hedin_dlr_tail_fit'. Calibrated
# (2026-12-17, He/cc-pVDZ at the counts 165,14,56,14 unless said, beta = 30 / gap): the residual is rounding (1.1e-13)
# in SG-I/L, whose summands are pole sums, and in SG-Gamma/W's sums without W^(2). With W^(2) it reads 1.1e-6 at
# n_fermion 165 (nu_max 80 Ha against omega_M 27 Ha), where Sigma^(2) is within 4.2e-7 of today's Richardson limit at
# the lowest ten points and 2.8e-5 at the fermion grid's end, and 2.6e-3 at n_fermion 40 (nu_max 19 Ha, below omega_M).
# 1e-5 (the review's value) separates the two. At m_boson 112 (omega_M 54 Ha, nu_max / omega_M = 1.5) it reads 2.7e-5
# and flags the run, though Sigma^(2) lies no further from the limit there (2.2e-5 over all points against 2.8e-5 at
# 56): the flag marks a fermion grid that ends too near the boson grid's end, where W^(2) stops being a pole sum.
HEDIN_DLR_TAIL_FIT_TOL = 1e-5
HEDIN_DLR_TAIL_HELD_OUT = 8
HEDIN_DLR_TAIL_PROBES = 4
# HEDIN_CONFLUENT_PAIR: two model levels closer than this (Hartree) take the slope of the Fermi function in place of its
# divided difference in a pair weight (Line.model_pair_weights, and the DLR tail's pair sums at the transfer 0,
# dlr.pair_tau). backend.fermi_difference / (x_b - x_a) is exact to 5.9e-15 relative down to splits of 1e-14 Ha at beta
# up to 166 / Ha, and the slope in its place is off by beta |x_b - x_a| / 2 relative, 4.2e-11 at a split of 5e-13 Ha and
# beta 166 (the review of lever 2, 2026-12-16, check_closed_sums.py part 3), so 1e-12 costs at most beta 5e-13
# relative on the one term. CLOSED_FORMS_CONFLUENT_PAIR mirrors it.
HEDIN_CONFLUENT_PAIR = 1e-12
# HEDIN_MEMORY_ARRAYS, HEDIN_MAX_MEMORY_MB: the memory pre-flight of a run of two or more cycles
# (MatsubaraBackend.check_memory, called by run_cycles before any work) and the threads it allows
# (transfer_workers, one transfer per thread). The tangent engine builds a transfer's tangents one block of boson
# frequencies at a time (tangents.transfer_block_size: the most positions whose array of N_aux^2 N^2 complex numbers
# per position fits Numerics.layout.tile_gb, HEDIN_TILE_GB when it is None), and per transfer it holds up to
# HEDIN_MEMORY_ARRAYS arrays of one block (the vertex tangent, the triangle, the shifted pair sum, their sum, the
# solve's output, the screened coupling's tangent, and the products that meet the lines), and the lines keep pair
# maps of N^4 for every boson frequency. Measured (2026-11-30, peak resident memory of SG-Gamma/W's cycles 1 and 2 on
# Ne/6-31G, N = 8, 29 factors, 225 boson frequencies, 0.86 MB an array per position): 0.69 GB with blocks of 24
# positions and 0.54 GB with blocks of 6, 8.3 MB a position, about ten arrays. Before the blocks (one array per
# boson frequency of the whole grid) SG-Gamma/W on Ne/6-31G at the default grids (33 factors, 145 boson frequencies)
# held 1.32 GB a transfer, eight arrays, and with three in the model the scan on ADA (job 1261144) let two
# 12-orbital lanes take more threads than their memory held, and both were killed. At the default tile a transfer's
# tangent arrays take at most about 2.7 GB (2.5 GiB), HEDIN_MEMORY_ARRAYS times the larger of the tile and one boson
# position's array, which exceeds the tile once N_aux N > 4096 (8.3 GB a transfer at N = 40 and N_aux = 180), where
# the whole grid at once took 231 GB a transfer on MgO/6-31G at a box of twice its level span. The model adds the
# working arrays of the self-energy sums on the vertex box, which these ten do not count (tangents.sigma_working_bytes,
# since the M4 review of 2026-12-01: two maps of 2 n_vertex N^4 complex numbers and the products of one block of boson
# frequencies, 0.85 GB a transfer on MgO/6-31G at that box), and to the fixed part the self-energy tangent's partial
# fractions on the start line, which every transfer reads (tangents.fraction_bytes, since lever 1's port of 2026-12-14:
# (4 n_vertex + 2 m_vertex) N^4 complex numbers and the rows kept for the pairs of HEDIN_PARTIAL_FRACTION_GAP).
# Above this job's share of a SLURM allocation (allocation_max_memory_mb), and off SLURM above HEDIN_MAX_MEMORY_MB
# (MB of 1e6 bytes, the workstation's budget), the run is refused.
HEDIN_MEMORY_ARRAYS = 10
HEDIN_MAX_MEMORY_MB = 4000
# HEDIN_TARGET_VERTEX_COPIES: the copies of cycle 1's static vertex, (2 m_boson + 1) N_aux N^2 complex numbers, that a
# run with targets (run_cycles' targets, SG-I/L's cycle 2 in target columns) without Numerics.hedin.weighted_pairs holds
# while cycle 2's engine works: the start's L^(1) (CycleHistory.l1), cycle 1's own solve of the same BSE and its X^(1),
# both kept by Sigma^(1) as its recipe, and the seed that MatsubaraBackend.along_maps stacks. Without pair maps they are
# such a run's largest fixed arrays (4 x 308 GB for CH4 in aug-cc-pVTZ at tier B's S2 grid), so
# MatsubaraBackend._target_memory_parts counts all four (the review of 2026-12-21 found the model counting one). With
# weighted_pairs the run holds one pair density on the pairs that carry weight in their place (backend.PairVertex, 36 GB
# there, 2026-12-22). tests/test_hedin_cycles_targets.py counts the arrays a run holds.
HEDIN_TARGET_VERTEX_COPIES = 4

# The closed forms of the Hedin cycles (`SingleReference.HedinCycles.closed_forms`).
# CLOSED_FORMS_CONFLUENT_PAIR: a pair of start levels whose Matsubara denominator i Omega_m + x_b - x_a is smaller than
# this (in Hartree) takes the confluent weight -beta f (1 - f), as the backend's model line does
# (`matsubara.backend.Line.model_pair_weights`, HEDIN_CONFLUENT_PAIR). The closed forms must use the same rule to agree
# with the backend to rounding: the term lives at Omega_m = 0 alone and is about 1e-5 of P there at the IP panel's
# beta (beta gap / 2 = 15, kickoff check of 2026-12-07).
CLOSED_FORMS_CONFLUENT_PAIR = 1e-12
# CLOSED_FORMS_CONFLUENT_GAP: SG-I/L's cycle 2 in closed form (`closed_forms.sg_il_cycle2`) splits products of two
# simple poles into partial fractions, 1 / ((w - a)(w - b)) = [1 / (w - a) - 1 / (w - b)] / (a - b). Where two such
# poles lie closer than this (Hartree) the pair needs its confluent limit, a double pole, which the full residue
# matrices do not carry, so they refuse the system (ConfluentPoles) whatever the weight of the pair. The residues of a
# pair a distance d apart are of the size of the numerators over d and cancel in the sum, so 1e-6 Ha bounds that loss
# of precision by about 1e-10 relative. The one-orbital path of the IP panel (`SGILCycle2.sigma_c_diagonal`) keeps
# such a pair whole instead, as A / ((z - a)(z - b)). On the panel's labels such pairs come in sets that symmetry
# repeats, not as single accidents (2026-12-08): H2O/6-31G one per row 9.35e-7 Ha apart with |A| below 2.4e-34,
# HCl/6-31G eight per row 4.8e-7 Ha apart with |A| below 2.6e-36, PH3/6-31G twelve per row 2.9e-8 to 3.6e-7 Ha apart
# with |A / (a - b)| up to 1.1e-3 Ha^2, about 1 % of the row's largest residue. The weightless ones are those the
# derivation's confluent case 2 drops, but the full residue matrices refuse them too: their check is of the gap alone.
CLOSED_FORMS_CONFLUENT_GAP = 1e-6
# CLOSED_FORMS_TRIPLE_GAP: the smallest distance (Ha) of a TDHF energy Omega_S from a sum Omega_V + Omega_T that the
# one-orbital path of SG-I/L's cycle 2 (`SGILCycle2.sigma_c_diagonal`) carries, in place of the constant above. The
# number of triples grows like n_S^3, so from n_S of about 400 (diatomics in aug-cc-pVTZ) every molecule has one or a
# few within 1e-6 Ha by accident, and the constant above refused CO, CS, BeO and LiCl there (review of 2026-12-22).
# The residues of the two poles are of opposite sign and about 1 / distance in size, and cancel in the sum: the list is
# right to 2e-11 Ha at 1e-9 Ha (HF/6-31G). Below CLOSED_FORMS_POLE_MERGE the two would be merged.
CLOSED_FORMS_TRIPLE_GAP = 1e-9
# CLOSED_FORMS_PAIR_DISTANCE: the one-orbital quasiparticle root (`sg_il_cycle2.paired_root`) writes a pair term of
# the constant above as partial fractions where their residues stay within the largest simple residue (every pair on
# the panel), and keeps a stiffer pair, and the poles off the real axis, as a smooth part of the self-energy on the
# real axis. A pole of that smooth part closer than this (Hartree) to the axis bounds the intervals of the root's
# search, and a stiff pair closer than this to the root raises ConfluentPoles, unless its own term at the root is at
# most CLOSED_FORMS_COMPRESS_TOL. The pairs found on the panel lie at least 0.78 Ha from the roots (PH3/6-31G LUMO,
# 2026-12-08). That distance is measured, not bounded: a root in the satellite region itself (Ar's 3s rows) could lie
# near a pair.
CLOSED_FORMS_PAIR_DISTANCE = 1e-2
# CLOSED_FORMS_SCAN_INTERVALS and CLOSED_FORMS_SCAN_NODES: where the self-energy of a closed form has a smooth part on
# the real axis (complex poles or stiff pair terms, `sg_il_cycle2.paired_root`), its quasiparticle root is searched
# beside Newton's method in the intervals between the real poles and the smooth part's singular points within
# HEDIN_QP_WINDOW of the real poles' root, at most CLOSED_FORMS_SCAN_INTERVALS of them on each side, each sampled at
# CLOSED_FORMS_SCAN_NODES Chebyshev points (the outermost 0.85 % of the interval from its ends) and at five points 1e-10
# to 1e-3 of it from each end. The cap bounds the scan at about 2 x 64 x (26 + 30) evaluations of the pole sum (26
# sampled points per interval and about 30 for each refined root), in place of a search of every interval: 6 s on one
# thread for a list of 7.5e5 poles with 12540 of them within the window (2026-12-08).
CLOSED_FORMS_SCAN_INTERVALS = 64
CLOSED_FORMS_SCAN_NODES = 16
# CLOSED_FORMS_SCAN_RATIO: an interval of these searches wider than this many times the distance g (Hartree) from the
# axis of a complex pole x +- i g above it is split at x - g, x and x + g (`sg_il_cycle2._split`). The equation's
# function changes there within g, and the sampled points of a wide interval can lie on both sides of such a change
# without showing it. Of 10139 constructed lists, most of them with one to three such poles in an interval of 0.4 to 2.6
# Ha without a real pole, 42 lost their quasiparticle root without the split and none with it, at every ratio from 2 to
# 20, against the eigenvalues of the upfolded matrix. 101 rows of eight molecules keep their root to the last digit, and
# the search its time (2026-12-23).
CLOSED_FORMS_SCAN_RATIO = 5.0
# CLOSED_FORMS_SCAN_CELL and CLOSED_FORMS_SCAN_DEGREE: with weights above one allowed (the next constant) the root's
# search looks at every interval within HEDIN_QP_WINDOW of the level, sampled at the points of the two constants above
# but without their cap (`sg_il_cycle2._roots_near`). CLOSED_FORMS_SCAN_CELL neighbouring intervals share one short sum:
# the poles within the cell's length of its middle as they are, and the sum of the farther ones as its Chebyshev
# interpolant of degree CLOSED_FORMS_SCAN_DEGREE, whose error for the nearest of them is about (2 + sqrt(3))^-24 = 2e-14
# of its term. Of a long list the poles more than twice HEDIN_QP_WINDOW from the level enter in the same way, through
# the interpolant of their sum about the level (`sg_il_cycle2._FarSum`, 2026-12-23). One thread searches 4000, 16000 and
# 65000 poles within 2 Ha of the level in 0.09, 0.39 and 1.8 s (2026-12-22). Against the eigenvalues of the upfolded
# matrix the search missed none of the 1111 roots with Z in [0.5, 2] of 1500 random lists and found no other, nor any of
# the 3754 of 4000 lists with complex poles, pair terms and far poles (2026-12-23). Every root is polished on the whole
# sum, so the two constants set the time and which brackets are seen, not the roots.
CLOSED_FORMS_SCAN_CELL = 256
CLOSED_FORMS_SCAN_DEGREE = 24
# CLOSED_FORMS_OCCUPIED_GAP, CLOSED_FORMS_SATELLITE_GAP and CLOSED_FORMS_ON_POLE: SG-I/L's chi^(2) at one frequency w is
# summed over the occupied poles E_m of G^(1) alone (`SGILCycle2.chi_at`, 2026-12-23), the partner's sum over all poles
# being a resolvent (`resolvent.Resolvent`). The pairs (m, n) of two occupied poles enter it twice with opposite signs,
# each about 1 / |w - E_m + E_n| large, and the errors of about 1e-13 Ha in the E_m keep them from cancelling, by that
# error over the distance squared: 4e-5 of chi^(2) at w = 1e-4 i. Pairs closer than CLOSED_FORMS_OCCUPIED_GAP (Ha) are
# left out of both sums. On H4, LiH and H2O/STO-3G and Ne, HF and H2O/6-31G the largest error of chi^(2) against the sum
# over pairs of poles is 4e-5 without the gap, 4e-9 at 0.01, 2e-10 at 0.03 and 7e-12 at 0.1 Ha, where that of the slope
# is 7e-8, and a wider gap gains nothing but costs more (2026-12-23). CLOSED_FORMS_SATELLITE_GAP (Ha) is the distance
# from the resolvent's frequency within which a satellite stays an unknown of the linear system, so that the inverse
# distances elsewhere stay below 1e3. CLOSED_FORMS_ON_POLE (Ha) is the distance by which a frequency on a satellite or
# on a pole left out is moved, where the linear system would be singular.
CLOSED_FORMS_OCCUPIED_GAP = 0.1
CLOSED_FORMS_SATELLITE_GAP = 1e-3
CLOSED_FORMS_ON_POLE = 1e-12
# CLOSED_FORMS_Z_MAX: the largest weight Z = 1/F'(w) that a one-orbital root of the closed forms may carry
# (`sg_il_cycle2.paired_root` with z_max): cycle 1's (`realaxis.qp_root`, and `cb_b2_cycle2.cycle1_levels` for CB-B2),
# SG-I/L's (`SGILCycle2.quasiparticle`), SG-Gamma/W's from its pole list (`SGGWCycle2.quasiparticles`) and CB-B2's
# (`CBB2Cycle2.quasiparticle`), all since 2026-12-23. The backend's continued self-energies follow the same rule with
# the same limit since that day (`matsubara.quasiparticles`), so that the two can be compared root by root. These
# self-energies have negative residues, since the two ends of their terms differ, so the quasiparticle root can lie at Z
# > 1, where the house rule (`quasiparticle_weight`, the largest Z in (0, 1]) rejects it for a satellite. On the IP
# panel (ADA job 1004883, 2026-12-21) six rows of NaF and LiF lost roots at Z 1.012 to 1.205 to satellites at Z 0.022 to
# 0.106, 17 to 21 eV away, and cycle 1's level of CH2O's 1b2 orbital in aug-cc-pVTZ lost one at Z 1.146 to one at Z
# 0.102, 4.2 eV away (2026-12-22). The root kept is the one nearest the level among those with Z in [QP_WINDOW_Z_MIN,
# CLOSED_FORMS_Z_MAX]. Nearest and not largest, because F can nearly touch zero anywhere on the axis: two roots of
# opposite weights, which grow without bound as the two meet. The largest Z up to one fails the same way: HF/3-21G's 2
# sigma level at 42.28 eV has roots at 40.79 eV (Z 0.857) and 27.14 eV (Z 0.867 with factor_cut 1e-4 and 0.799 without a
# cut, so the cut alone moved SG-I/L's row by 13.7 eV). The largest Z above one gave up LiCl/6-31G's quasiparticle at Z
# 0.935 for one of two such roots at Z 1.244 and -1.228, 0.46 Ha below the level (ADA job 1005850, 2026-12-22). The cap
# keeps out the closest pairs. 2 is a choice: twice the largest weight of a positive self-energy, and above every
# quasiparticle weight on the panel.
CLOSED_FORMS_Z_MAX = 2.0
# CLOSED_FORMS_COMPRESS_MIN, CLOSED_FORMS_COMPRESS_WINDOW, CLOSED_FORMS_COMPRESS_RATIO, CLOSED_FORMS_COMPRESS_NODES and
# CLOSED_FORMS_COMPRESS_TOL: the one-orbital quasiparticle root (`sg_il_cycle2.paired_root`) of a self-energy with more
# than CLOSED_FORMS_COMPRESS_MIN real poles searches a compressed sum, and with weights above one allowed (z_max > 1)
# the poles near the level alone (CLOSED_FORMS_SCAN_CELL above). The poles within CLOSED_FORMS_COMPRESS_WINDOW (Ha) of
# the level stay exact. The farther ones are grouped per side, per sign of the residue and per geometric bin of the
# distance from the level, each bin CLOSED_FORMS_COMPRESS_RATIO times as far out as the last, and a bin with more than
# CLOSED_FORMS_COMPRESS_NODES poles becomes the Gauss rule of that many nodes of its residues. The complex poles within
# CLOSED_FORMS_PAIR_DISTANCE of the axis enter the search's starting value the same way, and those beyond the window
# bound no interval of it (2026-12-22): the search over all intervals takes a time that grows as their number to the
# power 1.8, 22 minutes for HF's HOMO in aug-cc-pVTZ with a million of them and 5.9 hours for N2's (ADA job 1006006). A
# root found within half the window is polished by Newton's method on the whole sum. The search falls back to the whole
# sum when the polish moves the root by more than CLOSED_FORMS_COMPRESS_TOL (Ha), leaves its interval or finds no root.
# Measured on NH3/6-31G (2026-12-08): the compressed sum differs from the whole by at most 4.5e-13 Ha within 1 Ha of the
# level, and both rows' roots equal the whole sum's in every digit, in 0.07 s against 112 s.
CLOSED_FORMS_COMPRESS_MIN = 10000
CLOSED_FORMS_COMPRESS_WINDOW = 2.0
CLOSED_FORMS_COMPRESS_RATIO = 1.5
CLOSED_FORMS_COMPRESS_NODES = 12
CLOSED_FORMS_COMPRESS_TOL = 1e-8

# CLOSED_FORMS_CHUNK_MB: the closed forms' exact cost lever L3 (CLOSED_FORMS_COST_2026-12-21.md of the
# Christmas sizing, 2026-12-21), in MB per process, since each forked worker holds chunks of its own. These go in
# chunks of about this many MB of arrays each, and only the order of the sums changes:
# - the ends of the vertex's blocks (`point_group.RowIrreps.vertex_bytes`) in the pole list. Those of chi_at and of
#   route C are the tasks of forked workers and take CLOSED_FORMS_ENDS_MB below where that is less,
# - the poles m of the unit poles' left products and of the two-boson arrays in SG-I/L's pole list
#   (`SGILCycle2.sigma_c_diagonal`),
# - the occupied poles of G^(1) whose products with the vertex give the density response (`SGILCycle2.chi_at`),
# - the re-screened Coulomb ends of route C (`sg_gw_cycle2.SGGWContour._closed`).
# 256 MB keeps the chunks of 32 workers near 8 GB and still gives 150 to 360 rows of the pole list per chunk in
# aug-cc-pVTZ (N1 = 7425 for Ne to 17476 for HF and HCl), where the matrix products run near the BLAS rate (on one
# thread of the workstation a complex product of 150 rows or more ran within 5 % of its rate at 1000 rows in two runs,
# 2026-12-21).
CLOSED_FORMS_CHUNK_MB = 256
# CLOSED_FORMS_ENDS_MB: the chunks of ends of SG-I/L's chi^(2) at one frequency (`SGILCycle2.chi_at`) and of route C's
# closures (`sg_gw_cycle2.SGGWContour._closed`) take at most this many MB of vertex
# (`point_group.RowIrreps.vertex_bytes`) where CLOSED_FORMS_CHUNK_MB allows more, since the chunks are the tasks of the
# forked workers. At 256 MB HF, N2 and CH2O in aug-cc-pVTZ had 6 to 10, 5 to 7 and 155 to 206 of them for a pair irrep,
# too few for 32 workers on the lighter ones, and Ne had one. With 8 MB each end is a chunk of its own from about HF on.
# On one thread chi^(2) at one frequency took H2O/aug-cc-pVDZ 3.6 s in chunks of two ends, about 8 MB, against 3.4 s in
# one chunk of 44, and N2/cc-pVDZ, whose ends are below 1 MB, keeps chunks of more than ten (2026-12-23).
CLOSED_FORMS_ENDS_MB = 8
# CLOSED_FORMS_FORK_BLOCKS: SG-I/L's pole list takes its 2 n_S unit poles in this many blocks (fewer where there are
# fewer unit poles), each block's sums in a row of its own (n n_S complex numbers, 18 MB for all 64 rows for HF in
# aug-cc-pVTZ), so that the forked workers of lever L2 (SGILCycle2.workers, processes.fork_ranges over the blocks)
# give the serial numbers bitwise. The order of the sums depends on this number and not on the workers, so it is
# fixed. 64 blocks keep up to 64 workers busy and split evenly over 32 workers at two CPUs each, the most an ADA tc node
# (64 CPUs) takes.
CLOSED_FORMS_FORK_BLOCKS = 64
# CLOSED_FORMS_LIST_MAX: SG-I/L's quasiparticle search (`SGILCycle2.quasiparticle`) holds the whole pole list of an
# orbital up to this many poles (32 bytes each), and of a longer one the poles near the level alone (`sigma_near`): one
# row takes 1.4e8 poles for HF, 2.5e9 for NH3 and 8.9e9 for CO2 in aug-cc-pVTZ, 4.6, 80 and 284 GB. 1e7 keeps the rows
# of the 6-31G family whole.
CLOSED_FORMS_LIST_MAX = 10 ** 7
# CLOSED_FORMS_ROW_CUT: the pole lists of CB-B2's diagonal elements (`closed_forms.cb_b2_rows`) leave out the residues
# below this fraction of their largest, the symmetry-forbidden ones, which are rounding.
CLOSED_FORMS_ROW_CUT = 1e-18
# CLOSED_FORMS_ROW_BATCH: the bosons of the response whose two-boson couplings `closed_forms.cb_b2_rows` gathers before
# it adds them up in one matrix product, n_S (n_S + 1) / 2 numbers each.
CLOSED_FORMS_ROW_BATCH = 16
# CLOSED_FORMS_TRIPLE_LOSS: where a pair of poles that `closed_forms.cb_b2_rows` keeps whole meets a third one, splitting
# the third from the pair leaves two residues of opposite sign that cancel to rounding times their size, in Ha^2. Above
# this the element is refused (ConfluentPoles). 1e-12 Ha^2 moves the self-energy by 1e-10 Ha at 0.01 Ha from the poles.
CLOSED_FORMS_TRIPLE_LOSS = 1e-12
# CLOSED_FORMS_DENSITY_GRIDS, CLOSED_FORMS_DENSITY_TOL: the density of cycle 1's whole line G^(1) for CB-B2's static
# term (`closed_forms.cb_b2_cycle2.cycle1_density`, 'whole', 2026-12-28) is an integral over z = mu + i w. It is taken
# on Gauss-Legendre grids of these numbers of nodes in turn (`gauss_legendre_grid` at the scale 1 Ha) until two in a row
# agree to CLOSED_FORMS_DENSITY_TOL in every element, and the finer one is kept. Against 320 nodes that one was off by
# at most 2e-12 for atoms up to Ar and by 1e-9 for HBr/STO-3G. Frozen cores took 40 or 80 nodes (6-31+G* and
# aug-cc-pVTZ, gaps from 5 to 30 eV) and all electrons 80 or 160, since the deep levels need more. A real pole of G^(1)
# closer than about 4e-4 Ha to the line Re z = mu uses up the grids, which raises RuntimeError.
CLOSED_FORMS_DENSITY_GRIDS = (20, 40, 80, 160, 320, 640)
CLOSED_FORMS_DENSITY_TOL = 1e-8
# CLOSED_FORMS_DENSITY_TRACE: a change of the density whose trace per spin is larger, half an electron in all, is
# refused for that static term (2026-12-28). Cycle 1 changes it by 0.013 at most on 23 molecules in aug-cc-pVTZ. The
# density itself, given in place of its change, has the trace n_o >= 1. A quasiparticle pole of G^(1) that has crossed
# mu adds its weight to the whole line's (half of it where it lies on mu, which the grids do not notice). Of 1751 random
# starts with three and four levels the bar refuses 195 of the 196 whose number of poles left of mu has changed, and 2
# of the others.
CLOSED_FORMS_DENSITY_TRACE = 0.25
# CLOSED_FORMS_POLE_MERGE: the real axis of a closed form (`closed_forms.realaxis`: the diagonal quasiparticle
# equation and `line_pole`) takes poles closer than this (Hartree) as one, with their residues summed. Degenerate levels
# and degenerate excitations (closed shells of atoms) give poles equal to rounding, up to 5e-14 apart on Ne/6-31G and
# Ar/6-31G, so 1e-10 merges them and keeps apart any two that a root or a residue can tell apart.
CLOSED_FORMS_POLE_MERGE = 1e-10
# CLOSED_FORMS_RANK_TOL: upfolding factorizes each residue matrix by its singular values and keeps those above this
# fraction of the largest. The residues of Sigma^(1) have rank one at each pole e_k - Omega_S (notes Eq. 261: the right
# bracket of V_S is (pk|t_S), the GW term's own factor, so s G_S - V_S = (pk|t_S) [s (t_S|kq) - V_S's left bracket]),
# the rest of their singular values rounding. The confluent residues at finite beta have rank 2 or 4 (H2/6-31G).
# The same fraction marks a dark pole of the response (`Cycle1.T_poles`): one whose residue in M - 1 is below it
# relative to the largest, an excitation whose transition density has no overlap with the factors.
CLOSED_FORMS_RANK_TOL = 1e-13
# CLOSED_FORMS_REAL_TOL: a pole or a pp residue of a closed-form self-energy counts as real when its imaginary part is
# below this (Hartree). A stable start's poles come out of the non-Hermitian pair-space eigensolver real to rounding
# (below 1e-14 Ha on the dimer, H2/6-31G and He/cc-pVDZ), a TDHF instability (MgO/6-31G) gives a purely imaginary pair
# at +-0.0201i Ha. The quasiparticle root needs real poles and residues (Ha^2 for these), so a self-energy with any
# above this has none, and at T = 0 such a response pole stops Delta Sigma^(1) (`Cycle1.sigma`). In Ha^2 it also bounds
# the imaginary part of a squared excitation energy of a start with excitations of negative norm, and what its equation
# may leave (`casida.signed_casida`, 2e-13 at most on C2 and BN, in 6-31+G* and aug-cc-pVTZ).
CLOSED_FORMS_REAL_TOL = 1e-8
# CLOSED_FORMS_RESIDUE_TOL: the real axis of a closed form drops the pp residues below this fraction of the largest
# before a root search. Symmetry-forbidden poles carry residues of rounding (1e-30 on H2O/6-31G's HOMO), and below each
# lies a true root within 1e-32 Ha of the pole whose weight Z (about 1e-33) floating point cannot resolve: the pole-sum
# solver read one as Z = 0.95 and kept it over the quasiparticle (2026-12-07). Dropped residues move a root by less than
# their size over its distance to their poles, below 1e-10 Ha on the panel and in lists of 4e6 poles (HF/aug-cc-pVDZ),
# and by 1.2e-10 Ha in one of 1.3e8 poles (HF/aug-cc-pVTZ, 2026-12-23), a length that is no longer held whole.
# The largest residue counts as CLOSED_FORMS_RESIDUE_MAX (Ha^2) at most: two poles a distance d apart whose residues
# cancel carry about 1 / d, and a cut relative to these dropped enough small residues to move a row by 3e-7 Ha at d =
# 1e-8 Ha (HF/aug-cc-pVDZ, 2026-12-22).
CLOSED_FORMS_RESIDUE_TOL = 1e-12
CLOSED_FORMS_RESIDUE_MAX = 1.0
# CLOSED_FORMS_DEFECTIVE_COND: SG-Gamma/W's cycle 2 in closed form (`closed_forms.sg_gw_cycle2`) diagonalizes the boson
# matrix of its re-screening, which is not symmetric. A condition number of its eigenvectors V in the 1-norm,
# ||V||_1 ||V^-1||_1, above this marks a defective matrix, two coincident eigenvalues with one eigenvector between
# them, whose double pole of W^(2) is not carried. Below it a condition number c costs about c times 1e-16 of relative
# accuracy in the residues of M_D, so about 1e-6 at the bar. Measured in the 1-norm (2026-12-09, review finding A4):
# 285 on H4/STO-3G and 934 on H2O/STO-3G, which are 38 and 120 in the 2-norm (2026-12-08).
CLOSED_FORMS_DEFECTIVE_COND = 1e10
# CLOSED_FORMS_SPAN_TOL: the re-screening of SG-Gamma/W's cycle 2 cancels the poles of milestone 2's vertex in the
# self-energy (the family (iii) of the derivation) when the vertex's residue at each of its poles depends on the end
# only through the right factors of the response change's residue there. The part of the vertex's residues outside
# that span, relative to the largest of them, above this refuses the system. Measured (2026-12-08): at most 3.1e-12 on
# H4, LiH and H2O/STO-3G. A pole of the vertex where the response change has no residue gives 1.
CLOSED_FORMS_SPAN_TOL = 1e-8
# CLOSED_FORMS_CD_NEAR, CLOSED_FORMS_CD_PANEL, CLOSED_FORMS_CD_NODES and CLOSED_FORMS_CD_TAIL_NODES: SG-Gamma/W's cycle
# 2 by contour deformation (`closed_forms.sg_gw_cycle2.SGGWContour`, route C) integrates the closure over the imaginary
# transferred frequency i nu on a fixed grid: Gauss-Legendre with
# CLOSED_FORMS_CD_TAIL_NODES nodes on [0, nu_lo], CLOSED_FORMS_CD_NODES nodes on each panel of equal width at most
# CLOSED_FORMS_CD_PANEL in ln(nu) up to nu_hi, and CLOSED_FORMS_CD_TAIL_NODES nodes in hi / nu beyond, with
# nu_lo = CLOSED_FORMS_CD_NEAR / 4 and nu_hi twice the spread of the poles of G^(1) and its satellites. A pole of G^(1)
# whose real part lies within CLOSED_FORMS_CD_NEAR (Ha) of the point's, or within CLOSED_FORMS_CD_NEAR_RATIO times
# their imaginary distance if that is larger, or which the deformation crosses, is subtracted with its numerator at
# the pole, so the grid never resolves its width. Measured on H4, LiH and H2O/STO-3G (2026-12-09, 64 to 88 nodes):
# Sigma_c within 1.3e-10 of the pole list at 11 real points each (median 4e-13 to 6e-12) and the HOMO and LUMO roots
# within 4.0e-13 Ha. With 10 nodes per panel the real points reach 2.4e-10 and with 8 nodes 1.6e-7.
CLOSED_FORMS_CD_NEAR = 0.02
CLOSED_FORMS_CD_PANEL = 2.0
CLOSED_FORMS_CD_NODES = 12
CLOSED_FORMS_CD_TAIL_NODES = 8
# CLOSED_FORMS_CD_NEAR_RATIO: route C also subtracts a pole E_m of G^(1) whose real part lies within this many times
# |Im(z - E_m)| of the point z's. A pole left in the integrand has its singularity at the angle
# arctan(|Re(z - E_m)| / |Im(z - E_m)|) from the grid's line in ln(nu) (pi / 2 for a real pole at a real z), and the
# window keeps that angle above arctan(3) = 1.25. Measured on the default grid (2026-12-09, review finding A1,
# m2b_dev/review_fixes/a1_quadrature.txt beside the closed forms' notes): the grid's value of the integral of
# 1 / (z - E_m + i nu) over nu / 2 pi at the window's edge within 1.8e-12 of its exact value sign(Re(z - E_m)) / 2 for
# |Im E_m| from 0.02 to 3 Ha, against 4.1e-7 at |Im E_m| = 0.04 Ha and 6.6e-3 at 0.1 Ha with CLOSED_FORMS_CD_NEAR
# alone at 0.02 Ha.
CLOSED_FORMS_CD_NEAR_RATIO = 3.0
# CLOSED_FORMS_CD_WINDOW: route C takes the imaginary grid's part of one orbital's element in one pass over the nodes
# for all points within this (Ha) of a real point, the first one asked for (`sg_gw_cycle2.SGGWContour._window`,
# 2026-12-23): from its values at the CLOSED_FORMS_SCAN_DEGREE + 1 interpolation points there, each a sum over all poles
# of G^(1) without their eigenvectors, and the residues of its poles within twice this of that point. A wider window
# holds more poles, each a vector more at every node, and a narrower one may lose a root search, whose steps are at most
# CLOSED_FORMS_CD_NEWTON_REACH, so that a second pass is needed.
CLOSED_FORMS_CD_WINDOW = 0.25
# CLOSED_FORMS_CD_PHASE_STEP: route C counts the poles of W^(2) that have crossed the imaginary axis by the turn of the
# phase of det(1 - dchi(i nu)) over its nodes (`sg_gw_cycle2.crossed_poles`, 2026-12-23). Beside a pole close to the
# axis the phase turns by about pi within the pole's distance from it. A turn between two neighbouring nodes above this,
# in units of pi, raises the named flag 'hedin_contour_grid_coarse', since the grid then does not resolve such a pole.
# Two such turns between the same two nodes that add up to 2 pi go unseen (the method page).
# Measured on 490 random four-level models, the default grid against route A at two points beside each of the two middle
# levels: Sigma_pp to 1.1e-6 Ha at most on the 432 models below 0.1, and off by more than 1e-6 Ha on 56 of the 58
# others, by up to 1e-3 Ha between 0.1 and 0.2 and by up to 2 Ha beyond. The turn is below 0.005 on C2, N2, HF and Ne
# in aug-cc-pVTZ.
CLOSED_FORMS_CD_PHASE_STEP = 0.1
# CLOSED_FORMS_CD_NEWTON_STEP, CLOSED_FORMS_CD_NEWTON_TOL, CLOSED_FORMS_CD_NEWTON_MAX_ITER,
# CLOSED_FORMS_CD_NEWTON_REACH, CLOSED_FORMS_CD_NEWTON_Z_MIN: route C's quasiparticle root
# (`sg_gw_cycle2.newton_root`). One evaluation of Sigma_pp at x + i h, h = CLOSED_FORMS_CD_NEWTON_STEP (Ha), gives the
# value and the slope at x with the errors h^2 / 2 |Sigma_pp''| and h^2 / 6 |Sigma_pp'''|, and the slope carries a
# rounding error of about 1e-18 / h. Where G^(1) has complex poles, whose conjugate terms cancel in the imaginary part,
# it is 1e-15 to 1e-14 Ha / h: two evaluations of Z differ by up to 7e-9 for CO/STO-3G and 1e-7 for HF's second level
# in aug-cc-pVTZ (2026-12-23). Against exact pole lists on H4, LiH, Ne and HF/6-31G (2026-12-22, 13 levels) the value at
# h = 1e-7 is within 5e-15 Ha of the one at x, and 5e-12 Ha for LiH's Li 1s (|Sigma''| = 1e3 / Ha), and the slope within
# 2.4e-10. At h = 1e-6 the value is off by up to 5e-10 Ha there, and at 1e-8 the slope by up to 1e-9. The
# search ends when the last two points' cubic and parabola give the same Z to CLOSED_FORMS_CD_NEWTON_TOL of its value,
# or when a step is below that number in Ha. On 228 searches on the pole lists of seven small systems (from SG-I/L's
# root for SG-Gamma/W, and from 3e-4 to 1e-2 Ha off for SG-I/L) this took 2 to 6 evaluations, 2.2 in the mean, and
# left at most 1e-11 Ha in the root and 5e-10 in Z. On 160,000 random pole sums with every pole 0.01 Ha or more from
# the root, Z was off by at most 2e-9 from guesses within 4e-3 Ha of the root and by 1e-8 from within 0.03 Ha, from
# where 23 of 40,000 searches ended at another root or at none. With ten poles of residue 1e-10 to 1e-5 Ha^2 within
# 0.04 Ha of the root Z was off by up to 1e-4, and by more than 1e-7 in 3 % of the searches. With the tolerance at
# 1e-7 inner levels take up to 0.4 evaluations less in the mean and Z is off by up to 1e-8 on the small systems. Only
# a search that wanders among poles of Sigma comes near CLOSED_FORMS_CD_NEWTON_MAX_ITER evaluations (at most 18 from
# 1000 points around HF/cc-pVDZ's 2 sigma level, which is split into satellites).
# No step is longer than CLOSED_FORMS_CD_NEWTON_REACH (Ha). An evaluation takes one re-screening for each group of
# poles of G^(1) between its point and the gap, and near a level without a real root the slope of w - Sigma_pp(w)
# passes zero, from where a free step goes anywhere. Of 93,000 searches without an end, on random sums with the level
# inside a pole of negative weight, half left the guess by more than 0.5 Ha and 16 % by more than 2 Ha. With the bound
# none leaves it by more than 0.2 Ha, and less than 0.1 % of the roots with Z above 0.5 are lost (90,000 searches).
# Beside a pole of small weight the slope is so large that both tests of the end can hold where w and e_p +
# Sigma_pp(w) differ by Hartrees. An end with |Z| below CLOSED_FORMS_CD_NEWTON_Z_MIN counts as none. The test on the
# absolute change of Z alone (until 2026-12-22) gave such a false root in 147 of 450,000 searches among random weak
# poles and in 4 of 2,000 on the exact lists of HF's 2 sigma level (cc-pVDZ, 6-31+G*). The two together gave none in
# either.
CLOSED_FORMS_CD_NEWTON_STEP = 1e-7
CLOSED_FORMS_CD_NEWTON_TOL = 1e-8
CLOSED_FORMS_CD_NEWTON_MAX_ITER = 20
CLOSED_FORMS_CD_NEWTON_REACH = 0.1
CLOSED_FORMS_CD_NEWTON_Z_MIN = 1e-3
# CLOSED_FORMS_COUNT_TOL, CLOSED_FORMS_CUT_REACH, CLOSED_FORMS_VECTORS_TOL, CLOSED_FORMS_DARK_TOL: the occupied poles of
# cycle 1's G^(1) without the eigenproblem of its whole upfolded matrix (`closed_forms.occupied_poles`, 2026-12-28).
# The projector on the poles left of a vertical line is an integral over imaginary frequencies, and its trace counts
# them. A line is used where the count equals the number of zeroth-order energies (start levels and satellites) left of
# it to within CLOSED_FORMS_COUNT_TOL. Measured on 530 lines in gaps of these energies from mu down to 3 Ha below it
# (eleven molecules, 6-31G to aug-cc-pVTZ): 522 are right to 5.8e-13, and eight count another whole number, since a
# pole has crossed them. Beside a pole the count is no whole number (0.16 off on a line 4e-4 Ha from the real part of a
# complex pair). A pass over the nodes that several processes share through files holds the frequencies, points and
# traces of the re-screening in the files against its own to the same bar, relative above 1
# (`closed_forms.occupied_contour`).
# The poles are held down to a line in the widest of these gaps at most CLOSED_FORMS_CUT_REACH (Ha) below the floor
# asked for. In a wide gap the integral takes fewer frequencies and a crossing is less likely, and a longer reach holds
# more poles.
# The vectors found have to satisfy H1 R = R E, L^T H1 = E L^T (Ha) and L^T R = 1 to CLOSED_FORMS_VECTORS_TOL. Measured:
# 2.6e-14 to 2.8e-13 on N2, NH3, Ne and HF up to aug-cc-pVTZ, and 1.3e-2 to 8 with lines whose count is wrong.
# A pole whose right vector on the orbitals stays below CLOSED_FORMS_DARK_TOL of the irrep's largest counts as dark,
# and the sums with that part as a factor leave it out. CLOSED_FORMS_RANK_TOL = 1e-13, the bar of the whole
# eigenproblem, lies within the rounding here, up to 5.4e-11 on Ne in aug-cc-pVTZ and 4e-9 on N2 in 6-31+G*, where the
# smallest real parts are 5.1e-5 and 1.4e-4. The smallest found is above 1e-7 (NH3 in 6-31+G*). A dark pole that counts
# as bright costs time and changes no number.
CLOSED_FORMS_COUNT_TOL = 1e-8
CLOSED_FORMS_CUT_REACH = 0.25
CLOSED_FORMS_VECTORS_TOL = 1e-8
CLOSED_FORMS_DARK_TOL = 1e-10
# CLOSED_FORMS_CD_WINDOW_ROOM: route C on the occupied poles alone (`closed_forms.occupied_contour`, 2026-12-28) knows
# neither the empty poles nor those below the line down to which the occupied ones are held, so its window of half
# width half around the real point mid must hold none of them. half is at most the distance of mid from mu and from
# that line divided by this. The polynomial through the CLOSED_FORMS_SCAN_DEGREE + 1 points then misses the term of
# such a pole by about (1.5 + sqrt(1.5^2 - 1))^-24 = 9e-11 of it at worst. Measured: 1.4e-9 meV at most for ratios from
# 1 to 2 (Li2, Na2, H4), and 7 and 26 meV on the highest levels of Li2 in 6-31+G* and Na2 in 3-21G with the half width
# CLOSED_FORMS_CD_WINDOW whatever the gap.
CLOSED_FORMS_CD_WINDOW_ROOM = 1.5
# CLOSED_FORMS_ROOT_STEP, CLOSED_FORMS_ROOT_FAR, CLOSED_FORMS_ROOT_SMOOTH, CLOSED_FORMS_ROOT_LEAST and
# CLOSED_FORMS_ROOT_POINTS: the search for SG-I/L's quasiparticle without a pole list
# (`closed_forms.occupied_contour._LevelSearch`, 2026-12-28), which has to show that no root of Z between
# QP_WINDOW_Z_MIN and CLOSED_FORMS_Z_MAX lies nearer the level than the one found. It takes F(w) = w - level -
# Sigma_pp(w) and its slope at points CLOSED_FORMS_ROOT_STEP (Ha) apart. Two neighbouring points have no such root
# between them where F or F' exceeds its bound for positive residues at both points by more than CLOSED_FORMS_ROOT_FAR
# times, since Sigma^(2) has negative residues too. They are read from the values and slopes at the two points where no
# pole lies between them, or where the slopes and the chord agree to CLOSED_FORMS_ROOT_SMOOTH (q in the module's
# docstring) and a pole between them therefore has little weight. Any other pair is halved, and one shorter than
# CLOSED_FORMS_ROOT_LEAST (Ha) that is still undecided makes the root "not certain". A search ends after
# CLOSED_FORMS_ROOT_POINTS evaluations. For each group of poles that it subtracts an evaluation costs 1/300 to 1/76 of a
# pass over the nodes.
# Measured (one BLAS thread, 2026-12-28): of 83,000 random sums of up to 60 poles with residues of both signs one
# answer called certain was wrong, by a chance cancellation, and 0.03 % were not certain. Half of these searches took
# fewer than 40 evaluations and nine tenths fewer than 74. Of 3,700 searches on the exact pole lists of eight molecules
# in 6-31G, from moved levels, none was wrong and 0.8 % were not certain. Half of them took at most 16 evaluations, nine
# tenths at most 107, and none more than 209. With one bar changed, on 23,000 random sums: CLOSED_FORMS_ROOT_FAR at 1
# made two certain answers wrong, at 2, 3 and 4 none, for a median of 22, 28, 33 and 36 evaluations. With
# CLOSED_FORMS_ROOT_LEAST at 1e-3 14 % were not certain and at 1e-4 1.1 %, where 1e-5 leaves fewer than 0.05 % for the
# same number of evaluations. Route C gives F' at 5e-6 Ha from a pole of Sigma^(2)_pp to 4e-9 relative.
# CLOSED_FORMS_ROOT_SMOOTH from 0.01 to 0.2 and CLOSED_FORMS_ROOT_STEP from 0.02 to 0.08 change the median by at most
# 3 evaluations.
CLOSED_FORMS_ROOT_STEP = 0.04
CLOSED_FORMS_ROOT_SMOOTH = 0.05
CLOSED_FORMS_ROOT_FAR = 3.0
CLOSED_FORMS_ROOT_LEAST = 1e-5
CLOSED_FORMS_ROOT_POINTS = 400
# CLOSED_FORMS_START_TOL, CLOSED_FORMS_START_ACCEPT, CLOSED_FORMS_START_STALL, CLOSED_FORMS_START_MAX_ITER,
# CLOSED_FORMS_START_GRID: the iterations of the closed forms' COHSEX, qsGW and PBEh starts
# (`closed_forms.static_starts`, 2026-12-28). The error of one is the largest element (Ha) of its Fock matrix less the
# one that gave its orbitals and levels. They end where it is below CLOSED_FORMS_START_TOL, which leaves the levels of
# H2O, N2, HF, HCl, CO and Ne in 6-31G within 9e-11 Ha of those of one more iteration, after 7 to 14 of them. Rounding
# keeps the error of H2O in STO-3G at 1e-15 Ha. Where it should stay above CLOSED_FORMS_START_TOL, they end once it is
# below CLOSED_FORMS_START_ACCEPT and CLOSED_FORMS_START_STALL iterations have brought no smaller one. After
# CLOSED_FORMS_START_MAX_ITER they raise RuntimeError. CLOSED_FORMS_START_GRID is pyscf's level of the grid for the
# functional: from level 3 to 4 the levels of H2O in 6-31G move by up to 3e-7 Ha (occupied) and 1.6e-6 Ha (empty), and
# from 4 to 5 by up to 2.2e-7 Ha.
CLOSED_FORMS_START_TOL = 1e-10
CLOSED_FORMS_START_ACCEPT = 1e-7
CLOSED_FORMS_START_STALL = 12
CLOSED_FORMS_START_MAX_ITER = 200
CLOSED_FORMS_START_GRID = 4
# CLOSED_FORMS_EXP_CLUSTER, CLOSED_FORMS_EXP_TAYLOR: the evaluator of milestone 3 (`closed_forms.diagrams.evaluator`)
# takes the time integrals of a diagram as divided differences e[x_0, ..., x_k] of e(x) = exp(-beta x) over real points
# x >= 0 (sums of start levels). Over sorted points it uses the recurrence e[x_s..x_t] = (e[x_s+1..x_t] -
# e[x_s..x_t-1]) / (x_t - x_s) where beta (x_t - x_s) is at least CLOSED_FORMS_EXP_CLUSTER, and else the Taylor series
# of the cluster about its mean m, sum_j e^(k+j)(m) h_j(x - m) / (k + j)!, through j = CLOSED_FORMS_EXP_TAYLOR, with
# h_j the complete homogeneous symmetric polynomial of degree j of the offsets. Within a cluster beta |x - m| < 2, so
# the series' terms fall as 2^j / j! relative to the first (2e-18 at j = 25, 4e-24 at j = 30). Above the threshold the
# recurrence's two terms cancel by a factor of order one, for two points at the threshold (1 + e^-2) / (1 - e^-2) = 1.3.
CLOSED_FORMS_EXP_CLUSTER = 2.0
CLOSED_FORMS_EXP_TAYLOR = 30
# Progress lines of a run's long stages (`Base.progress`): a stage prints its
# first line once it has run PROGRESS_FIRST_SECONDS, then one every
# PROGRESS_EVERY_SECONDS, at most PROGRESS_MAX_LINES a stage (its last line
# when it ends included); the heartbeat looks every PROGRESS_POLL_SECONDS.
# A walk step's stages on a small molecule print nothing; a reference build
# of hours on an emitter prints where it is every few minutes.
PROGRESS_FIRST_SECONDS = 60.0
PROGRESS_EVERY_SECONDS = 300.0
PROGRESS_MAX_LINES = 20
PROGRESS_POLL_SECONDS = 5.0

# IP-UCC (`SingleReference.CC.ucc`): the projective ground state stops when
# max |residual| (Hartree) is below UCC_CONV_TOL, by quasi-Newton steps with a
# DIIS space of UCC_DIIS_SPACE vectors in at most UCC_MAX_CYCLE iterations; a
# cation root is converged at residual norm UCC_ROOT_RESIDUAL_TOL and
# eigenvalue change UCC_ROOT_EIG_TOL (Hartree), within UCC_ROOT_MAX_CYCLE
# Davidson iterations on at most UCC_ROOT_MAX_SUBSPACE trial vectors; an M_s
# sector of at most UCC_DENSE_LIMIT determinants is diagonalized densely.
UCC_CONV_TOL = 1e-10
UCC_MAX_CYCLE = 300
UCC_DIIS_SPACE = 8
UCC_ROOT_RESIDUAL_TOL = 1e-7
UCC_ROOT_EIG_TOL = 1e-12
UCC_ROOT_MAX_CYCLE = 200
UCC_ROOT_MAX_SUBSPACE = 40
UCC_DENSE_LIMIT = 40
# Dyson-form UCC: the smallest admissible eigenvalue of the satellite metric 1 - S^T S after the satellites are
# orthogonalized to the orbital vectors (Loewdin); below it an orbital vector lies in the span of the satellites.
UCC_LOWDIN_FLOOR = 1e-10
# Below UCC_LOWDIN_SERIES_S2 the Loewdin factor ((1 - s^2)^(-1/2) - 1) / s^2 is taken from its series 1/2 + 3/8 s^2,
# whose O(s^4) error is far below round-off there (the closed form loses digits as s^2 -> 0).
UCC_LOWDIN_SERIES_S2 = 1e-8
# Dyson-form UCC keeps the orbital-satellite overlaps S and couplings U as dense n x n_satellite rows: above
# UCC_DYSON_ROW_LIMIT elements (8 bytes each, two such matrices plus their unpacked spin blocks while they are built)
# a system is refused, since the matrix-free products that larger satellite spaces need are not built.
UCC_DYSON_ROW_LIMIT = 50_000_000
# Folded UCC self-energy (`SingleReference.CC.ucc.folded`): block Lanczos from the primary unit vectors in at most
# UCC_FOLD_MAX_STEPS blocks; a Krylov direction whose singular value is below UCC_FOLD_DEFLATION_TOL times the
# largest of its block is dropped (an invariant subspace); every UCC_FOLD_CHECK_EVERY blocks the roots with weight
# above UCC_FOLD_WEIGHT_MIN are compared with the Ritz values of the previous check, and the run stops when each lies
# within UCC_FOLD_ROOT_TOL (Ha) of one and H_eff(i nu) on UCC_FOLD_CHECK_NU_HA (first, last, count; Ha,
# log-spaced) moves less than UCC_FOLD_SIGMA_TOL (Ha) per element.
UCC_FOLD_MAX_STEPS = 400
UCC_FOLD_DEFLATION_TOL = 1e-10
UCC_FOLD_CHECK_EVERY = 5
UCC_FOLD_WEIGHT_MIN = 0.1
UCC_FOLD_ROOT_TOL = 1e-10
UCC_FOLD_CHECK_NU_HA = (1e-2, 1e2, 16)
UCC_FOLD_SIGMA_TOL = 1e-9
# Diagonal roots of the fold (PoleForm.diagonal_root): poles whose squared residue on the orbital is below
# UCC_FOLD_RESIDUE_FLOOR times the largest are dropped from the secular equation; every interval between neighbouring
# poles within UCC_FOLD_DIAG_WINDOW_HA of the static energy is bracketed (an inner-valence line in a dense satellite
# band lies many intervals away), by UCC_FOLD_DIAG_BISECT_STEPS halvings with the secular sums in blocks of at most
# UCC_FOLD_DIAG_BLOCK (interval x pole) elements, and the UCC_FOLD_DIAG_REFINE roots of largest weight are refined to
# UCC_FOLD_ROOT_TOL; poles closer than UCC_FOLD_POLE_MERGE_TOL (Ha) are one pole (symmetry partners).
UCC_FOLD_RESIDUE_FLOOR = 1e-14
UCC_FOLD_DIAG_WINDOW_HA = 1.0
UCC_FOLD_DIAG_REFINE = 4
UCC_FOLD_DIAG_BISECT_STEPS = 30
UCC_FOLD_DIAG_BLOCK = 2 ** 22
UCC_FOLD_POLE_MERGE_TOL = 1e-12
# A diagonal root holding less than UCC_FOLD_DIAG_Z_MIN of its orbital after the window is searched sends the search to
# every interval between the poles, and is flagged if no heavier root is found there.
UCC_FOLD_DIAG_Z_MIN = 0.5

# The +T / CC3 vertical layer of the rate table (`photophysics.vertical_layer`): a correction record belongs to a
# CC2 point when the atoms agree and every coordinate agrees within VERTICAL_LAYER_GEOMETRY_TOL_BOHR in the same frame
# (the record's geometry is the point's own, written at 1e-12 Angstrom; no superposition); the record's own CC2
# energies (E_0 and every omega) must equal the point's within VERTICAL_LAYER_CC2_MATCH_TOL Hartree (the runner's CC2
# roots equal the rate layer's CC2 to 3e-10 Ha, its ground state to 1e-13): a record of another basis, frozen core,
# auxiliary basis or root order, or a stale one, misses that by far more. The geometry hash rounds the coordinates to
# VERTICAL_LAYER_HASH_DECIMALS decimals of a Bohr.
VERTICAL_LAYER_GEOMETRY_TOL_BOHR = 1e-8
VERTICAL_LAYER_CC2_MATCH_TOL = 1e-6
VERTICAL_LAYER_HASH_DECIMALS = 8
