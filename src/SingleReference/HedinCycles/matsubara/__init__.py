"""The finite-basis backend of the Hedin cycles on the Matsubara axis, in spin orbitals or, for a closed shell,
in spatial orbitals.

The map of the package:

    systems.py    a system (its one-electron Hamiltonian, its Coulomb factors B^P with v = sum_P B^P B^P,
                  its electron count and spin, spin orbitals or a closed shell in spatial orbitals), the
                  Hubbard dimer and a pyscf mean field, which stays as the system's Reference
    starts.py     the start line: the aufbau Hartree or Hartree-Fock SCF with DIIS, its levels and gap
    grids.py      the Matsubara grids: the one-particle and boson grids and the vertex box
    backend.py    MatsubaraBackend, the operations of algebra.py: lines and their model sums, the
                  three-point objects, the tails of the frequency sums, the BSEs, Kernel, the w_order
    tangents.py   the tangent engine: the derivative along the map and the kernels at fixed form
    second_order.py  the second-order tangents of cycle 3: SecondTangents along the map (the SG schemes) and
                  GeneralSecondTangents at fixed form (the cycle-based schemes' kernels of kernels), with the
                  exact sums of up to four propagators and the tails of a line perturbed twice
    quasiparticles.py  quasiparticle energies of a cycle by Pade continuation, with its checks
    excitations.py  neutral excitation energies of a cycle, the poles of its density response by a set-valued
                  AAA fit, with its checks (the sign test among them)

See docs/methods/hedin-cycles.md, section "The Matsubara backend".
"""
