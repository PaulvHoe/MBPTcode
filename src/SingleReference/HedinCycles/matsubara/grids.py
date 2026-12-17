"""Matsubara grids of the Hedin cycles.

beta is the inverse temperature, nu_n = (2n + 1) pi / beta a fermionic and Omega_m = 2 m pi / beta a
bosonic Matsubara frequency. One-particle quantities (G, Sigma) live on n in [-n_fermion, n_fermion),
two-point bosons (P, W) and the transfers of every vertex's frequency-independent part on
m in [-m_boson, m_boson], and the frequency-dependent part of a vertex on n in [-n_vertex, n_vertex)
for transfers m in [-m_vertex, m_vertex] (zero outside that box). Outside its grid a line is replaced
by its model line, the static part of its inverse alone, whose sums are done exactly.

A run with the closed boson sums (Numerics.hedin.closed_boson_sums, matsubara/dlr.py) asks more of the boson grid:
step B is exact only where m_boson >= 2 m_vertex + Lambda / pi, with Lambda = beta w_max and w_max = HEDIN_DLR_WINDOW
(2) times the span of the start's levels (57 for He/cc-pVDZ at beta = 30 / gap, 133 for Ar/6-31+G*). The backend
checks it (dlr.ClosedSums.stepb_fit) and sums with today's tails where it fails, raising 'hedin_closed_sums_grid' with
the smallest m_boson the check passes. The ratio boson_box_ratio = 4 with a box of twice the span meets it within a
count or two.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grids:
    beta: float
    n_fermion: int
    n_vertex: int
    m_boson: int
    m_vertex: int

    def __post_init__(self):
        for name in ('n_fermion', 'n_vertex', 'm_boson', 'm_vertex'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f'{name} must be a positive integer, got {value!r}')
        if not self.beta > 0:
            raise ValueError(f'beta must be positive, got {self.beta!r}')
        if self.n_vertex > self.n_fermion or self.m_vertex > self.m_boson:
            raise ValueError('the vertex box must lie inside the one-particle and boson grids')

    @classmethod
    def from_section(cls, hedin, gap, span=None):
        """The grids of a Numerics hedin section: beta = hedin.beta_gap / gap when the section leaves beta unset
        (gap the start line's, in Hartree), and every count the section leaves unset from its cutoffs:
        m_vertex = round(beta box / (2 pi)) (at least 1), the box being box_gap gap, or box_span span when the
        section gives box_span (span the start's highest level minus its lowest, in Hartree), n_vertex = m_vertex,
        m_boson the least with 2 pi m_boson / beta >= omega_cutoff and at least boson_box_ratio m_vertex
        (HEDIN_BOSON_BOX_RATIO = 8 unless the section sets it),
        and n_fermion the least with (2 n_fermion + 1) pi / beta >= nu_cutoff and at least n_vertex. Counts the
        section gives are taken as given, so those rules then hold only between the counts that follow the
        cutoffs. A box that does not fit inside a given grid is refused, naming the counts to set, and box_span
        without a span is refused."""
        beta = float(hedin.beta if hedin.beta is not None else hedin.beta_gap / gap)
        if hedin.box_span is not None:
            if span is None or not span > 0:
                raise ValueError(f'hedin.box_span sets the vertex box from the span of the start\'s levels, and none '
                                 f'was given (span={span!r})')
            box = hedin.box_span * span
        else:
            box = hedin.box_gap * gap
        m_vertex = hedin.m_vertex or max(1, int(round(beta * box / (2 * np.pi))))
        n_vertex = hedin.n_vertex or m_vertex
        m_boson = hedin.m_boson or max(int(np.ceil(beta * hedin.omega_cutoff / (2 * np.pi) - 1e-12)),
                                       int(hedin.boson_box_ratio) * m_vertex)
        n_fermion = hedin.n_fermion or max(int(np.ceil((beta * hedin.nu_cutoff / np.pi - 1) / 2 - 1e-12)),
                                           n_vertex, 1)
        if m_vertex > m_boson or n_vertex > n_fermion:
            raise ValueError(f'hedin: the vertex box (n_vertex {n_vertex}, m_vertex {m_vertex}) does not fit inside '
                             f'the given grids (n_fermion {n_fermion}, m_boson {m_boson}): set n_vertex and m_vertex '
                             f'as well, or a smaller box (box_gap or box_span)')
        return cls(beta=beta, n_fermion=int(n_fermion), n_vertex=int(n_vertex), m_boson=int(m_boson),
                   m_vertex=int(m_vertex))

    def section(self):
        """These grids as the fields of a Numerics hedin section."""
        return {'beta': self.beta, 'n_fermion': self.n_fermion, 'n_vertex': self.n_vertex,
                'm_boson': self.m_boson, 'm_vertex': self.m_vertex}

    def nu(self, n):
        return (2 * np.asarray(n) + 1) * np.pi / self.beta

    def omega(self, m):
        return 2 * np.asarray(m) * np.pi / self.beta

    @property
    def fermion_n(self):
        return np.arange(-self.n_fermion, self.n_fermion)

    @property
    def vertex_n(self):
        return np.arange(-self.n_vertex, self.n_vertex)

    @property
    def boson_m(self):
        return np.arange(-self.m_boson, self.m_boson + 1)

    @property
    def vertex_m(self):
        return np.arange(-self.m_vertex, self.m_vertex + 1)

    def boson_index(self, m):
        """Position of the bosonic index m on the boson grid."""
        return np.asarray(m) + self.m_boson
