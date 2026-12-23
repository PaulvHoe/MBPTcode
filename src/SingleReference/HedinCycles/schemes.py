"""The four vertex schemes, the two starts and the cycle loop of the Hedin cycles.

Written only against the operations of algebra.py, so the same loop runs on every backend. The
equations, with Sigma^(0) the start's self-energy and G^(n) = G^(0) + G^(0) [Sigma^(n) - Sigma^(0)] G^(n):

Gamma/W route:  Sigma^(n) = Sigma_H[G^(n-1)] + i G^(n-1) W^(n) Gamma^(n),
                P^(n) = -i G^(n-1) G^(n-1) Gamma^(n),  W^(n) = v + v P^(n) W^(n),
                Gamma^(n) = 1 + (delta Sigma_xc^(n-1) / delta G^(n-1)) G^(n-1) G^(n-1) Gamma^(n).
I/L route:      Sigma^(n) = Sigma_HF[G^(n-1)] + i v G^(n-1) Xi^(n) L^(n),
                L^(n) = L_0^(n) + L_0^(n) Xi^(n) L^(n),  L_0^(n) = -i G^(n-1) G^(n-1),
                Xi^(n) = i delta Sigma^(n-1) / delta G^(n-1).

The derivative delta Sigma^(n-1) / delta G^(n-1) is read in one of two ways.

At fixed form (the cycle-based schemes) it is the derivative of the previous cycle's formula with
respect to its own line. The formulas are Hedin's level functionals of a generic line G,
S_k[G] = i G W_k[G] Gamma_k[G] with Gamma_k = 1 + (delta S_(k-1) / delta G) G G Gamma_k (Gamma/W
route), or S_k[G] = Sigma_x[G] + i v G Xi_k L_k with Xi_k = i delta(Sigma_H + S_(k-1)) / delta G
(I/L route), and cycle n evaluates Sigma^(n) = Sigma_H[G^(n-1)] + S_n[G^(n-1)]. Since S_(k-1)
rebuilds its screening from its own argument, the kernel of cycle n holds W[G^(n-1)].

Along the map (the SG schemes) it is the derivative through the start line, which every
Sigma^(n-1) depends on explicitly, composed with J^(n-1) = delta G^(0) / delta G^(n-1). Schindlmayr and
Godby's construction then solves the BSE explicitly. Their Eq. (7) is its Gamma/W form with the Hartree
term frozen at that of G^(0). The group note extends it to the Hartree update, through the factor
[1 + Lambda_H]^-1 in J^(n-1) G^(n-1) Gamma^(n) G^(n-1) = G^(0) Gamma^(1) G^(0) [1 + Lambda_H^(n-1)]^-1,
and to the I/L route, through J^(n-1) L^(n) = L^(1):
    SG-I/L:      Sigma^(n) = Sigma_HF[G^(n-1)] + i v G^(n-1) Xi~^(n) L^(1),
                 Xi~^(n) L^(1) = i (delta Sigma^(n-1) / delta G^(0)) L^(1);
    SG-Gamma/W:  Gamma^(n) = 1 + Lambda^(n-1) [1 + Lambda_H^(n-1)]^-1,
                 Lambda^(n-1) = (delta Sigma_xc^(n-1) / delta G^(0)) G^(0) Gamma^(1) G^(0),
                 Lambda_H^(n-1) = (delta (Sigma_H[G^(n-2)] - Sigma_H[G^(0)]) / delta G^(0)) G^(0) Gamma^(1) G^(0),
with Sigma_xc^(n-1) = Sigma^(n-1) - Sigma_H[G^(n-2)]. The Hartree term inside Sigma^(n-1) was built
from G^(n-2), and Lambda_H carries this one-cycle lag. Only the BSE of the start (L^(1), or the
vertex Gamma^(1)) is solved.

Starts: 'H', the self-consistent Hartree line h with Sigma^(0) = Sigma_H[h], L^(1) the RPA and
Gamma^(1) = 1, and 'HF', the self-consistent Hartree-Fock line f with Sigma^(0) = Sigma_HF[f], L^(1)
the TDHF response and Gamma^(1) the exchange ladder. Cycle 1 is the same in all four schemes: G0W0 on
h, or GW with the TDHF vertex and screening on f.
"""
from dataclasses import dataclass, field, replace

from src.Base.numerical_flags import collecting, gathered

from src.SingleReference.HedinCycles.algebra import missing_operations

SCHEMES = ('sg_il', 'sg_gw', 'cb_gw', 'cb_il')
SCHEME_NAMES = {'sg_il': 'SG-I/L', 'sg_gw': 'SG-Gamma/W',
                'cb_gw': 'cycle-based Gamma/W', 'cb_il': 'cycle-based I/L'}
STARTS = ('H', 'HF')
#: the source of the Hartree term of cycle n >= 2: the line G^(n-1), or its linearized density
HARTREE = ('line', 'linearized')
#: the line whose density response builds SG-Gamma/W's screening: G^(n-1), or its linearization in dSigma
SCREENING = ('line', 'linearized')
ROUTE = {'sg_il': 'il', 'cb_il': 'il', 'sg_gw': 'gw', 'cb_gw': 'gw'}


def start_level(alg, start):
    """S_0[G], the exchange-correlation formula of the start: zero from 'H', Sigma_x[G] from 'HF'."""
    if start == 'H':
        return lambda G: alg.zero_self_energy()
    return alg.sigma_x


def gw_level(alg, S_prev):
    """S_k[G] = i G W_k Gamma_k, Gamma_k = 1 + (delta S_(k-1) / delta G) G G Gamma_k,
    P_k = -i G G Gamma_k, W_k = v + v P_k W_k: the level functional of the Gamma/W route."""
    def S(G):
        vertex = alg.solve_vertex(G, alg.kernel(S_prev, G))
        W = alg.screen(alg.polarizability(G, vertex))
        return alg.sigma_gw(G, W, vertex)
    return S


def il_level(alg, S_prev):
    """S_k[G] = Sigma_x[G] + i v G Xi_k L_k, Xi_k = i delta(Sigma_H + S_(k-1)) / delta G,
    L_k = L_0 + L_0 Xi_k L_k: the level functional of the I/L route."""
    def S(G):
        K = alg.kernel(lambda g: alg.sigma_h(g) + S_prev(g), G)
        return alg.sigma_x(G) + alg.sigma_il(G, alg.apply_kernel(K, alg.solve_l(G, K)))
    return S


@dataclass
class CycleHistory:
    """The cycles of one run: lines[n] = G^(n) and sigmas[n] = Sigma^(n) for n = 0 .. cycles.

    For SG-Gamma/W, vertices[n] and screened[n] hold Gamma^(n) and W^(n) from cycle 2 on (None
    before), and legs holds the start's G^(0) Gamma^(1) G^(0). For SG-I/L, l1 holds the start's L^(1).
    For every other scheme these stay None. numerical_flags holds the named flags raised during the run
    (`src.Base.numerical_flags`) and those the backend raised as it was built (its numerical_flags, the start
    line's), each distinct one once. line_flags[n] and sigma_flags[n] hold the entries raised in cycle n, split as
    other_hartree rebuilds them: line_flags[n] those of its Hartree source and its Dyson line G^(n) (empty for
    n = 0), sigma_flags[n] the rest (for n = 0 the start's BSE). diagnostics[n] holds the backend's per-cycle
    diagnostics of cycle n (TEST_PLAN section 8: the excess charge of G^(n), the change of Sigma, the distance
    of each Dyson equation, screening and Hartree-feedback factor from singular, the charge a bubble induces), a dict
    of named numbers, empty for a backend without cycle_diagnostics (the 0-D backend). hartree_lines[n] holds
    the source of cycle n's Hartree term (G^(n-1), or with hartree='linearized' its linearized density from
    cycle 2 on, and G^(0) for n = 0). lag, hartree and screening are the run's own options. targets: None, or the
    start orbitals of a run with targets (run_cycles), whose last cycle holds its self-energy in their columns alone
    and no Dyson line (lines[-1] None).
    """
    scheme: str
    start: str
    lines: list = field(default_factory=list)
    sigmas: list = field(default_factory=list)
    vertices: list = field(default_factory=list)
    screened: list = field(default_factory=list)
    legs: object = None
    l1: object = None
    numerical_flags: list = field(default_factory=list)
    line_flags: list = field(default_factory=list)
    sigma_flags: list = field(default_factory=list)
    diagnostics: list = field(default_factory=list)
    hartree_lines: list = field(default_factory=list)
    lag: bool = True
    hartree: str = 'line'
    screening: str = 'line'
    targets: object = None


def validate(scheme, start, cycles, lag=True, hartree='line', screening='line'):
    """Refuse a request run_cycles cannot answer, before any work is done."""
    if scheme not in SCHEMES:
        raise ValueError(f'unknown scheme {scheme!r}: choose one of {SCHEMES}')
    if start not in STARTS:
        raise ValueError(f'unknown start {start!r}: choose one of {STARTS}')
    if isinstance(cycles, bool) or not isinstance(cycles, int) or cycles < 1:
        raise ValueError(f'cycles must be a positive integer, got {cycles!r}')
    if not lag and scheme != 'sg_gw':
        raise ValueError('lag=False is a variant of SG-Gamma/W only')
    if hartree not in HARTREE:
        raise ValueError(f'unknown hartree {hartree!r}: choose one of {HARTREE}')
    if hartree == 'linearized' and not lag:
        raise ValueError("lag=False differentiates the Hartree term of G^(n-1) along the map, and the tangent of "
                         "the linearized density (hartree='linearized') is not written yet")
    if screening not in SCREENING:
        raise ValueError(f'unknown screening {screening!r}: choose one of {SCREENING}')
    if screening == 'linearized' and scheme != 'sg_gw':
        raise ValueError("screening='linearized' is SG-Gamma/W's: SG-I/L builds no screening of its own, and the "
                         "cycle-based schemes build theirs inside the level functional at G^(n-1), where the "
                         "response of the linearized line is not written")
    if screening == 'linearized' and not lag:
        raise ValueError("screening='linearized' needs lag=True: a run with lag=False is the check that "
                         "SG-Gamma/W without its lag equals SG-I/L, which the linearized screening would break")
    if cycles > 2 and (screening == 'linearized' or (hartree == 'linearized' and scheme in ('sg_il', 'sg_gw'))):
        raise ValueError("hartree='linearized' (SG schemes) and screening='linearized' run up to cycle 2: from cycle 3 "
                         "on the SG schemes differentiate cycle 2's linearized line or polarizability along the map, "
                         "whose tangents are not written (the cycle-based schemes' kernels, at a copy of the line, "
                         "never reach it)")


def run_cycles(alg, scheme, start, cycles, lag=True, hartree='line', screening='line', targets=None):
    """Cycles 1 .. cycles of one scheme (one of SCHEMES) from one start (one of STARTS) on the
    backend alg, returned as a CycleHistory.

    lag=False takes SG-Gamma/W's vertex with respect to the Hartree term of G^(n-1) itself
    (Sigma_H[G^(n-1)] in place of Sigma_H[G^(n-2)] in both Lambda pieces). That cycle is SG-I/L
    exactly (the test of the lag), and lag=False is refused for the other schemes. A backend built on
    a start line (one with start_name, the Matsubara backend) refuses any other start, a backend with check_cycles
    (the Matsubara backend) refuses, before any work, the cycles whose tangents it does not have (every scheme runs
    up to cycle 3), and a backend with check_memory (the Matsubara backend) refuses, before any work, a run that would
    not fit this job's memory (a three-cycle run counted with its scheme's second-order arrays).

    hartree='line' (the default) builds the Hartree term of cycle n on G^(n-1). hartree='linearized' builds
    it, from cycle 2 on, on the linearized density of G^(n-1): the start's density plus its first-order
    response to Sigma^(n-1) - Sigma^(0) (the backend's linearized_line). The Dyson lines keep the start's
    chemical potential and need not hold the electron count (H2/STO-3G from 'H': +0.019 electrons at cycle 1),
    so the Hartree term of the next cycle carries the excess, and two molecules R apart feel each other's as
    dN / R. The linearized density holds the count up to the fermion grid's cut, which falls as nu_max^-3 (1e-11
    there at beta = 80, 2e-7 to 8e-7 electrons from 'HF' on H2/6-31G and He/cc-pVDZ at the default 80 Ha, see
    LinearizedLine). It differs from the line's density at second order in Sigma^(n-1) - Sigma^(0), which is
    second order in the interaction from 'H' and fourth from 'HF', so cycle 2 keeps its order of exactness.
    Cycle 1 is the same either way.
    It needs a backend with linearized_line (not the 0-D one) and lag=True, and in the SG schemes runs up to cycle 2
    (their cycle 3 would differentiate the linearized line along the map, whose tangent is not written). The
    cycle-based schemes' kernels, taken at a copy of the line, never reach it, so they run it up to cycle 3.

    screening='line' (the default) builds SG-Gamma/W's screening W^(n) from P^(n) = -i G^(n-1) G^(n-1) Gamma^(n),
    the density response of the Dyson line, whose electron number is not conserved (it responds from second
    order in Sigma^(n-1) - Sigma^(0) on), so that a source induces a net charge. screening='linearized' builds it
    from the density response of the linearized line G^(0) + G^(0) (Sigma^(n-1) - Sigma^(0)) G^(0) (the backend's
    linearized_polarizability), which equals P^(n) through first order and conserves charge where Sigma^(n-1) -
    Sigma^(0) is Phi-derivable in G^(0), as cycle 2 from 'H' is. The self-energy keeps the Dyson line and the
    vertex. SG-Gamma/W with lag=True only, up to cycle 2, and it needs a backend with
    linearized_polarizability.

    targets: None (every column), or the start orbitals whose diagonal self-energy elements the last cycle must give
    (the quasiparticles' orbitals, quasiparticles.quasiparticle). SG-I/L's cycle 2 then makes its along-map result and
    its self-energy in those columns alone (the method page's Target columns under The Matsubara backend): exactly, since
    Sigma^(2) = -v G X reads the column q of X^Q, and the tangent that makes X reads the column q of the vertex
    tangent, its coupling being bare. Sigma^(2) holds NaN in every other column, the run builds no Dyson line G^(2)
    (lines[2] is None, hist.targets the sorted targets), and cycle_diagnostics at cycle 2 reports what needs neither.
    SG-I/L with cycles = 2 only, on a backend that takes them (takes_targets, the Matsubara backend): the other schemes
    and cycles read the vertex tangent or the self-energy in every pair.
    """
    validate(scheme, start, cycles, lag, hartree, screening)
    targets = _targets(alg, scheme, cycles, targets)
    missing = missing_operations(alg)
    if missing:
        raise TypeError(f'the backend lacks the operations {missing}')
    if hartree == 'linearized' and not hasattr(alg, 'linearized_line'):
        raise TypeError("hartree='linearized' needs a backend with linearized_line (the Matsubara backend)")
    if screening == 'linearized' and not hasattr(alg, 'linearized_polarizability'):
        raise TypeError("screening='linearized' needs a backend with linearized_polarizability (the Matsubara "
                        "backend)")
    built_on = getattr(alg, 'start_name', None)
    if built_on is not None and built_on != start:
        raise ValueError(f'the backend was built on the {built_on!r} start line, so its cycles need '
                         f'start={built_on!r}, not {start!r} (its line already holds that start\'s '
                         f'static self-energy)')

    check_cycles = getattr(alg, 'check_cycles', None)
    if check_cycles is not None:
        check_cycles(scheme, cycles)
    check_memory = getattr(alg, 'check_memory', None)
    if check_memory is not None:
        if targets is None:
            check_memory(cycles, scheme)
        else:
            check_memory(cycles, scheme, targets=targets)
    flags = []
    with collecting(flags):
        hist = _run(alg, scheme, start, cycles, lag, hartree, screening, targets)
    hist.lag, hist.hartree, hist.screening, hist.targets = lag, hartree, screening, targets
    hist.numerical_flags = gathered(flags + list(getattr(alg, 'numerical_flags', [])))
    report = getattr(alg, 'cycle_diagnostics', None)
    hist.diagnostics = [report(hist, n) if report else {} for n in range(len(hist.lines))]
    return hist


def _targets(alg, scheme, cycles, targets):
    """run_cycles' targets as a sorted tuple of start orbitals, None for None. Refused: a backend that does not take
    them (a TypeError), a scheme other than 'sg_il' or cycles other than 2, and anything but distinct orbitals
    0 .. N - 1 (N the backend's orbitals), at least one."""
    if targets is None:
        return None
    if not getattr(alg, 'takes_targets', False):
        raise TypeError('targets needs a backend that makes the along-map result in target columns (the Matsubara '
                        'backend)')
    if scheme != 'sg_il' or cycles != 2:
        raise ValueError(f'targets restrict SG-I/L\'s cycle 2, whose self-energy reads its along-map result in the '
                         f'target columns alone: got {scheme!r} with {cycles} cycles (the other schemes and cycles read '
                         f'the vertex tangent or the self-energy in every pair)')
    N = alg.ctx.N
    # one orbital (a Python or numpy integer, a 0-d array) or a sequence of them
    values = [targets] if getattr(targets, 'ndim', None) == 0 or not hasattr(targets, '__len__') else list(targets)
    values = [t.tolist() if hasattr(t, 'tolist') else t for t in values]
    if (not values or any(isinstance(t, bool) or not isinstance(t, int) for t in values)
            or len(set(values)) != len(values) or min(values) < 0 or max(values) >= N):
        raise ValueError(f'targets={targets!r}: distinct start orbitals in 0 .. {N - 1}, at least one')
    return tuple(sorted(values))


def other_hartree(alg, hist):
    """The history of the same two-cycle run with cycle 2's Hartree term built on the other source: the
    linearized density of G^(1) for a hartree='line' run, G^(1) itself for a hartree='linearized' one. At cycle 2
    nothing else sees that source (cycle 1, the vertex and its lag, the kernel, the screening and the exchange are
    the same in both runs), so this is the other run's history, at the cost of one Hartree term and one Dyson line
    instead of a second run. Its cycle-2 diagnostics are recomputed, and so are its numerical flags: hist's, with
    those of cycle 2's Hartree source and Dyson line (line_flags[2]) replaced by the new ones, in a list of its own.
    The rest is shared with hist.

    Refused: a run of other than two cycles (from cycle 3 on the two runs build on different lines), lag=False
    (its vertex holds the Hartree term of G^(1)), and a backend without linearized_line (a TypeError)."""
    if len(hist.sigmas) != 3:
        raise ValueError(f'other_hartree needs a run of two cycles, got {len(hist.sigmas) - 1}: from cycle 3 on the '
                         f'two Hartree terms change the lines the later cycles build on')
    if hist.targets is not None:
        raise ValueError(f'other_hartree needs Sigma^(2) in every column for its Dyson line, and this run kept it in '
                         f'the target columns {list(hist.targets)} alone')
    if not hist.lag:
        raise ValueError('a run with lag=False takes its vertex with respect to the Hartree term of G^(1), so the '
                         'two runs differ beyond that term')
    if not hasattr(alg, 'linearized_line'):
        raise TypeError('other_hartree needs a backend with linearized_line (the Matsubara backend)')
    line = hist.hartree == 'line'
    step = []                                     # the flags of the new Hartree source and Dyson line
    with collecting(step):
        source = alg.linearized_line(hist.sigmas[1] - hist.sigmas[0]) if line else hist.lines[1]
        sigma = _agreed(alg)(hist.sigmas[2] - alg.sigma_h(hist.hartree_lines[2]) + alg.sigma_h(source))
        G2 = alg.dyson(sigma - hist.sigmas[0])
    other = replace(hist, lines=hist.lines[:2] + [G2], sigmas=hist.sigmas[:2] + [sigma],
                    hartree_lines=hist.hartree_lines[:2] + [source], hartree='linearized' if line else 'line',
                    line_flags=[list(f) for f in hist.line_flags[:2]] + [step],
                    sigma_flags=[list(f) for f in hist.sigma_flags])
    entries = [e for part in other.sigma_flags + other.line_flags for e in part]
    other.numerical_flags = gathered(entries + list(getattr(alg, 'numerical_flags', [])))
    report = getattr(alg, 'cycle_diagnostics', None)
    if report is not None:
        other.diagnostics = list(hist.diagnostics[:2]) + [report(other, 2)]
    return other


def _agreed(alg):
    """What run_cycles and other_hartree do with each self-energy they finish: rank 0's numbers on every rank that shares
    the run, in place (the backend's agreed, where it has one), so that the ranks end with one self-energy."""
    return getattr(alg, 'agreed', lambda sigma: sigma)


def _run(alg, scheme, start, cycles, lag, hartree, screening='line', targets=None):
    S0 = start_level(alg, start)
    G0 = alg.line0
    agreed = _agreed(alg)
    hartrees = [alg.sigma_h(G0)]          # hartrees[n]: the Hartree term inside Sigma^(n)
    hist = CycleHistory(scheme, start, lines=[G0], sigmas=[agreed(hartrees[0] + S0(G0))],
                        vertices=[None], screened=[None], hartree_lines=[G0], line_flags=[[]], sigma_flags=[[]])
    route = ROUTE[scheme]
    level_of = gw_level if route == 'gw' else il_level
    levels = [S0]
    with collecting(hist.sigma_flags[0]):
        if scheme == 'sg_gw':      # the start's BSE: the vertex Gamma^(1), with a start line on each leg
            hist.legs = alg.vertex_legs(G0, alg.solve_vertex(G0, alg.kernel(S0, G0)))
        if scheme == 'sg_il':      # the start's BSE: L^(1)
            hist.l1 = alg.solve_l(G0, alg.kernel(lambda g: alg.sigma_h(g) + S0(g), G0))

    for n in range(1, cycles + 1):
        G = hist.lines[n - 1]
        # the flags of cycle n: those of its Hartree source and Dyson line, which other_hartree rebuilds, and the rest
        hist.line_flags.append([])
        hist.sigma_flags.append([])
        with collecting(hist.line_flags[n]):
            # the Hartree term of cycle n: on G^(n-1), or from cycle 2 on its linearized density
            source = (alg.linearized_line(hist.sigmas[n - 1] - hist.sigmas[0])
                      if hartree == 'linearized' and n >= 2 else G)
            hartrees.append(alg.sigma_h(source))
        hist.hartree_lines.append(source)
        vertex = W = None
        with collecting(hist.sigma_flags[n]):
            if n == 1 or scheme in ('cb_gw', 'cb_il'):
                # cycle 1 (every scheme) and the cycle-based schemes: the level functional at G^(n-1)
                levels.append(level_of(alg, levels[-1]))
                sigma = hartrees[n] + levels[-1](G)
            elif scheme == 'sg_il':
                # a run with targets makes cycle 2's along-map result in the target columns alone (n == cycles == 2)
                X = (alg.along_map(hist.sigmas[n - 1], hist.l1) if targets is None
                     else alg.along_map(hist.sigmas[n - 1], hist.l1, targets=targets, line=G))
                sigma = hartrees[n] + alg.sigma_x(G) + alg.sigma_il(G, X)
            else:                  # sg_gw
                # the Hartree term inside Sigma^(n-1), built from G^(n-2) (lag=False: that of cycle n, on G^(n-1))
                hartree_v = hartrees[n - 1] if lag else hartrees[n]
                pieces = (hist.sigmas[n - 1] - hartree_v, hartree_v - hartrees[0])
                along_maps = getattr(alg, 'along_maps', None)       # one engine for both, where the backend has it
                lam, lam_h = (along_maps(pieces, hist.legs) if along_maps is not None
                              else [alg.along_map(x, hist.legs) for x in pieces])
                vertex = alg.sg_vertex(lam, lam_h)
                if screening == 'linearized':      # the response of G^(0) + G^(0) dSigma^(n-1) G^(0), not of G^(n-1)
                    P = alg.linearized_polarizability(vertex, hist.sigmas[n - 1] - hist.sigmas[0], hist.legs)
                else:
                    P = alg.polarizability(G, vertex)
                W = alg.screen(P)
                sigma = hartrees[n] + alg.sigma_gw(G, W, vertex)
        hist.sigmas.append(agreed(sigma))
        with collecting(hist.line_flags[n]):
            # no Dyson line on a self-energy in target columns alone (NaN in the others)
            hist.lines.append(None if targets is not None and n == cycles else alg.dyson(sigma - hist.sigmas[0]))
        hist.vertices.append(vertex)
        hist.screened.append(W)
    return hist
