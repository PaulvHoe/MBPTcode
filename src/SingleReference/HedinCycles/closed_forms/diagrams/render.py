"""Drawings of the catalogue's diagrams (milestone 3, step 4): a layout of our own and TikZ code that tectonic
compiles. TikZ-Feynman's automatic layout needs LuaLaTeX, which tectonic does not have, so the points are placed here.

The layout of a self-energy diagram Sigma(1,2):
- the open line, the chain of lines from slot 2 to slot 1, runs along a horizontal axis with slot 1 on the left and
  slot 2 on the right, so its lines point to the left (G(1,2) propagates from 2 to 1),
- an interaction line between two points of the open line is a bow above the axis, half an ellipse with the height
  BOW times half its width, so that a bow inside another never touches it,
- the closed loops hang below the axis in rows: a loop joined by an interaction line to the open line lies in the
  first row, a loop joined only to loops lies one row below the first of them. A loop is a circle whose centre lies
  under the mean of the places its points are joined to, with a radius that grows with its number of points and
  with the spread of those places (up to a cap), and with its points on the circle in the order of its lines, turned
  (and mirrored) at the least cost of `_turned`: each point as nearly as it can under the point it is joined to, and
  no interaction line through a point or back into its own loop. Loops of one row that would overlap are moved apart,
- every other interaction line is straight.
A kernel's diagram K(1,2;3,4) is drawn as the self-energy diagram it comes from, with the line G(3,4) that was taken
out put back as a dotted line, slots 3 and 4 at its head and tail.

`problems` checks a drawing: every point placed and apart from the others, every line and interaction line drawn once
and in its direction, and no point on a straight piece, a bow or a circle it does not belong to.
"""
import math
from dataclasses import dataclass

from src.SingleReference.HedinCycles.closed_forms.diagrams.graph import LINE, kernel_loops, loops

#: the distance of neighbouring points on the open line (cm)
STEP = 1.0
#: the vertical gap below the axis and between rows of loops, and the horizontal gap between loops of a row (cm)
ROW_GAP, LOOP_GAP = 0.75, 0.35
#: the number of turns of a loop tried, equally spaced
TURNS = 72
#: the weights in the choice of a loop's turn: of the vertical distance to a joined point against the horizontal one,
#: of an interaction line that leaves its point into the point's own loop, and of a point on a straight piece
UPRIGHT, FACING, BLOCKED = 0.01, 1.0, 10.0
#: the height of a bow over half its width
BOW = 0.6
#: the least distance between two points, and between a point and a piece of the drawing it does not lie on (cm)
APART, CLEAR = 0.3, 0.12
#: the width of a picture's cell and the largest scale of a picture (cm, and a factor), and the cells in a row of a
#: grid (they and their gaps fill the text width of PREAMBLE's page)
CELL, LARGEST_SCALE, PER_ROW = 4.1, 0.62, 4

PREAMBLE = r"""\documentclass[10pt]{article}
\usepackage[a4paper, margin=1.4cm]{geometry}
\usepackage{tikz}
\usetikzlibrary{decorations.markings, arrows.meta}
\tikzset{
  fermion/.style={line width=0.6pt, postaction={decorate},
    decoration={markings, mark=at position 0.55 with {\arrow{Stealth[length=1.6mm, width=1.3mm]}}}},
  removed/.style={fermion, densely dotted, gray},
  interaction/.style={line width=0.5pt, dash pattern=on 2pt off 1.5pt},
  point/.style={circle, fill, inner sep=0pt, minimum size=2.6pt},
  slot/.style={inner sep=1pt, font=\scriptsize},
}
\setlength{\parindent}{0pt}
\setlength{\parskip}{4pt}
\begin{document}
"""


@dataclass
class Drawing:
    """The places of a diagram's points and the shapes of its lines.
    - pos[p] = (x, y) of point p, path the open line from slot 1 to slot 2,
    - loops the closed loops (their points in the order of their lines), circles[k] = (cx, cy, r) and turn[k] the
      sense of loop k (+1 counterclockwise), angle[p] the angle of a loop's point on its circle,
    - lines the (head, tail) of every line, marked the line taken out of a kernel's diagram (or None),
    - vs the interaction lines, bows those drawn as a bow above the axis, labels[p] the slots at point p."""
    pos: dict
    path: list
    loops: list
    circles: list
    turn: list
    angle: dict
    lines: list
    marked: tuple
    vs: list
    bows: set
    labels: dict


def _radius(m):
    return 0.25 if m == 1 else 0.2 + 0.13 * m


def _turned(points, centre, radius, targets, pos, fixed):
    """The angles of a loop's points on its circle, and the loop's sense, for the best of the tried turns. targets are
    (j, q): the loop's j-th point is joined to the placed point q, pos holds the placed points' places, fixed the
    straight pieces drawn so far as pairs of places. A turn costs the squared distances of the loop's points to the
    points they are joined to (the vertical part weighted by UPRIGHT), FACING for each interaction line that leaves
    its point into the point's own loop, and BLOCKED for each point on a straight piece."""
    cx, cy = centre
    m = len(points)
    best = None
    for sense in (1, -1):
        for s in range(TURNS):
            a0 = 2 * math.pi * s / TURNS
            angles = [a0 + sense * 2 * math.pi * j / m for j in range(m)]
            here = [(cx + radius * math.cos(a), cy + radius * math.sin(a)) for a in angles]
            cost = 0.0
            for j, q in targets:
                (x, y), (tx, ty) = here[j], pos[q]
                cost += (x - tx) ** 2 + UPRIGHT * (y - ty) ** 2
                length = math.hypot(tx - x, ty - y)
                if length > 0:
                    facing = ((tx - x) * math.cos(angles[j]) + (ty - y) * math.sin(angles[j])) / length
                    cost += FACING * max(0.0, -facing) ** 2
                for p, c in pos.items():
                    if p != q and _to_segment(c, here[j], pos[q]) < CLEAR:
                        cost += BLOCKED
                for i, c in enumerate(here):
                    if i != j and _to_segment(c, here[j], pos[q]) < CLEAR:
                        cost += BLOCKED
            for a, b in fixed:
                cost += BLOCKED * sum(1 for c in here if _to_segment(c, a, b) < CLEAR)
            if best is None or cost < best[0] - 1e-12:
                best = (cost, sense, a0)
    _, sense, a0 = best
    return {p: a0 + sense * 2 * math.pi * j / m for j, p in enumerate(points)}, sense


def layout(d):
    """The Drawing of a self-energy diagram (two slots) or a kernel's diagram (four slots), module docstring."""
    n, slots, lines, vs = d
    if len(slots) == 2:
        (s1, s2), marked = slots, None
    elif len(slots) == 4:
        s1, s2, head, tail = slots
        marked = (head, tail)
        lines = tuple(lines) + ((head, tail, LINE),)
    else:
        raise ValueError(f'a drawing needs a self-energy (two slots) or a kernel (four slots), got {slots}')
    depart, partner = {}, {}
    for h, t, _ in lines:
        depart[t] = h
    for a, b in vs:
        partner[a], partner[b] = b, a
    path = [s2]
    while path[-1] != s1:
        nxt = depart.get(path[-1])
        if nxt is None or nxt in path:
            raise ValueError(f'no open line from slot 2 to slot 1 in {d}')
        path.append(nxt)
    path.reverse()
    on_path = set(path)
    pos = {p: (STEP * i, 0.0) for i, p in enumerate(path)}
    rings, ring_of = [], {}
    for q in range(n):
        if q in on_path or q in ring_of:
            continue
        ring, p = [q], depart.get(q)
        ring_of[q] = len(rings)
        while p != q:
            if p is None or p in on_path or p in ring_of:
                raise ValueError(f'a point off the open line lies on no closed loop in {d}')
            ring_of[p] = len(rings)
            ring.append(p)
            p = depart.get(p)
        rings.append(ring)
    circles, turn, angle = [None] * len(rings), [1] * len(rings), {}
    left, top = list(range(len(rings))), -ROW_GAP
    while left:
        row = [k for k in left if any(partner.get(p) in pos for p in rings[k])]
        if not row:
            raise ValueError(f'a closed loop is not joined to the open line in {d}')
        places = []
        for k in row:
            xs = [pos[partner[p]][0] for p in rings[k] if partner.get(p) in pos]
            least = _radius(len(rings[k]))
            places.append([sum(xs) / len(xs), max(least, min((max(xs) - min(xs)) / 2, least + 0.45)), k])
        places.sort()
        for j in range(1, len(places)):
            places[j][0] = max(places[j][0], places[j - 1][0] + places[j - 1][1] + LOOP_GAP + places[j][1])
        bottom = top
        for cx, r, k in places:
            cy = top - r
            targets = [(j, partner[p]) for j, p in enumerate(rings[k]) if partner.get(p) in pos]
            fixed = [(pos[a], pos[b]) for a, b in vs if a in pos and b in pos and not (a in on_path and b in on_path)]
            got, turn[k] = _turned(rings[k], (cx, cy), r, targets, pos, fixed)
            for p, a in got.items():
                angle[p] = a
                pos[p] = (cx + r * math.cos(a), cy + r * math.sin(a))
            circles[k] = (cx, cy, r)
            bottom = min(bottom, cy - r)
        top = bottom - ROW_GAP
        left = [k for k in left if k not in row]
    names = {}
    for name, p in zip(('1', '2', '3', '4'), (s1, s2) + (marked or ())):
        names.setdefault(p, []).append(name)
    bows = {tuple(v) for v in vs if v[0] in on_path and v[1] in on_path}
    return Drawing(pos, path, rings, circles, turn, angle, [(h, t) for h, t, _ in lines], marked,
                   [tuple(v) for v in vs], bows, {p: ','.join(x) for p, x in names.items()})


def _bow_points(a, b, samples=40):
    """Points along the bow between the places a and b on the axis."""
    (xa, ya), (xb, _) = sorted([a, b])
    r = (xb - xa) / 2
    return [(xa + r + r * math.cos(math.pi * i / samples), ya + BOW * r * math.sin(math.pi * i / samples))
            for i in range(samples + 1)]


def _to_segment(p, a, b):
    (px, py), (ax, ay), (bx, by) = p, a, b
    dx, dy = bx - ax, by - ay
    length = dx * dx + dy * dy
    s = 0.0 if length == 0 else min(1.0, max(0.0, ((px - ax) * dx + (py - ay) * dy) / length))
    return math.hypot(px - ax - s * dx, py - ay - s * dy)


def problems(d, dr=None):
    """What is wrong with the drawing of d (layout(d) unless dr is given), as a list of sentences, empty if
    nothing is: a point not placed or too near another, a line or interaction line not drawn once, a line of a loop
    drawn against its direction, a point on a piece of the drawing it does not belong to."""
    dr = layout(d) if dr is None else dr
    n, slots, lines, vs = d
    out = []
    if sorted(dr.pos) != list(range(n)):
        return [f'placed points {sorted(dr.pos)} of {n}']
    for p in range(n):
        for q in range(p + 1, n):
            if math.dist(dr.pos[p], dr.pos[q]) < APART:
                out.append(f'points {p} and {q} lie {math.dist(dr.pos[p], dr.pos[q]):.3f} apart')
    want = sorted((h, t) for h, t, _ in lines) + ([dr.marked] if dr.marked else [])
    if sorted(dr.lines) != sorted(want):
        out.append(f'lines drawn {sorted(dr.lines)} against {sorted(want)}')
    if sorted(dr.vs) != sorted(tuple(v) for v in vs):
        out.append(f'interaction lines drawn {sorted(dr.vs)} against {sorted(vs)}')
    ring_of = {p: k for k, ring in enumerate(dr.loops) for p in ring}
    straight = []
    for h, t in dr.lines:
        k = ring_of.get(h)
        if k is None:
            straight.append(((h, t), dr.pos[t], dr.pos[h]))
            continue
        step = (dr.angle[h] - dr.angle[t]) * dr.turn[k] - 2 * math.pi / len(dr.loops[k])
        if ring_of.get(t) != k or abs((step + math.pi) % (2 * math.pi) - math.pi) > 1e-9:
            out.append(f'the line ({h}, {t}) of loop {k} is not drawn from its tail to its head')
    for a, b in dr.vs:
        if (a, b) not in dr.bows:
            straight.append(((a, b), dr.pos[a], dr.pos[b]))
    for ends, a, b in straight:
        for p in range(n):
            if p not in ends and _to_segment(dr.pos[p], a, b) < CLEAR:
                out.append(f'point {p} lies on the straight piece {ends}')
    for a, b in dr.bows:
        curve = _bow_points(dr.pos[a], dr.pos[b])
        for p in range(n):
            if p not in (a, b) and min(math.dist(dr.pos[p], c) for c in curve) < CLEAR:
                out.append(f'point {p} lies on the bow ({a}, {b})')
    for k, (cx, cy, r) in enumerate(dr.circles):
        for p in range(n):
            if ring_of.get(p) != k and abs(math.dist(dr.pos[p], (cx, cy)) - r) < CLEAR:
                out.append(f'point {p} lies on the circle of loop {k}')
    return out


def _extent(dr):
    xs = [x for x, _ in dr.pos.values()] + [cx + s * r for cx, _, r in dr.circles for s in (-1, 1)]
    ys = [y for _, y in dr.pos.values()] + [cy - r for _, cy, r in dr.circles]
    ys += [BOW * abs(dr.pos[a][0] - dr.pos[b][0]) / 2 for a, b in dr.bows]
    return min(xs) - 0.45, max(xs) + 0.45, min(ys) - 0.3, max(ys) + 0.3


#: the directions a label may take (degrees), in the order of preference, and the anchor of each
DIRECTIONS = (180, 0, 90, 270, 135, 45, 225, 315)
ANCHORS = {0: 'west', 45: 'south west', 90: 'south', 135: 'south east', 180: 'east', 225: 'north east',
           270: 'north', 315: 'north west'}


def _anchor(dr, p):
    """Where the label of point p goes, (dx, dy, anchor): of DIRECTIONS, the one farthest from the pieces drawn at p
    (lines, interaction lines, and the inside of p's loop)."""
    x, y = dr.pos[p]
    ring_of = {q: k for k, ring in enumerate(dr.loops) for q in ring}
    used = []
    for h, t in dr.lines:
        if p not in (h, t):
            continue
        k = ring_of.get(h)
        if k is None:
            qx, qy = dr.pos[t if h == p else h]
            used.append(math.degrees(math.atan2(qy - y, qx - x)))
            continue
        a, sense = math.degrees(dr.angle[p]), dr.turn[k]
        if t == p:
            used.append(a + sense * 90)
        if h == p:
            used.append(a - sense * 90)
        used.append(a + 180)
    for a, b in dr.vs:
        if p in (a, b):
            qx, qy = dr.pos[b if a == p else a]
            used.append(90.0 if (a, b) in dr.bows else math.degrees(math.atan2(qy - y, qx - x)))

    def room(direction):
        return min([abs((direction - u + 180) % 360 - 180) for u in used] or [180])

    best = max(DIRECTIONS, key=lambda direction: (room(direction), -DIRECTIONS.index(direction)))
    return 0.14 * math.cos(math.radians(best)), 0.14 * math.sin(math.radians(best)), ANCHORS[best]


def _c(x, y):
    return f'({x:.3f},{y:.3f})'


def tikz(d, scale=None):
    """The tikzpicture of a diagram (layout), scaled to the cell width CELL unless scale is given."""
    dr = layout(d)
    x0, x1, _, _ = _extent(dr)
    if scale is None:
        scale = min(LARGEST_SCALE, CELL / (x1 - x0))
    ring_of = {p: k for k, ring in enumerate(dr.loops) for p in ring}
    out = [rf'\begin{{tikzpicture}}[scale={scale:.3f}]']
    for a, b in sorted(dr.vs):
        if (a, b) in dr.bows:
            (xa, ya), (xb, _) = sorted([dr.pos[a], dr.pos[b]])
            r = (xb - xa) / 2
            out.append(rf'\draw[interaction] {_c(xa, ya)} arc[start angle=180, end angle=0, x radius={r:.3f}, '
                       rf'y radius={BOW * r:.3f}];')
        else:
            out.append(rf'\draw[interaction] {_c(*dr.pos[a])} -- {_c(*dr.pos[b])};')
    for h, t in sorted(dr.lines):
        style = 'removed' if (h, t) == dr.marked else 'fermion'
        k = ring_of.get(h)
        if k is None:
            out.append(rf'\draw[{style}] {_c(*dr.pos[t])} -- {_c(*dr.pos[h])};')
        else:
            r = dr.circles[k][2]
            start = math.degrees(dr.angle[t])
            end = start + dr.turn[k] * 360 / len(dr.loops[k])
            out.append(rf'\draw[{style}] {_c(*dr.pos[t])} arc[start angle={start:.2f}, end angle={end:.2f}, '
                       rf'radius={r:.3f}];')
    for p in sorted(dr.pos):
        out.append(rf'\node[point] at {_c(*dr.pos[p])} {{}};')
    for p, text in sorted(dr.labels.items()):
        dx, dy, side = _anchor(dr, p)
        x, y = dr.pos[p]
        out.append(rf'\node[slot, anchor={side}] at {_c(x + dx, y + dy)} {{${text}$}};')
    out.append(r'\end{tikzpicture}')
    return '\n'.join(out)


def caption(name, d):
    """The caption of a picture: its identifier and the power of the loop weight ell (graph.loops, for a kernel
    graph.kernel_loops)."""
    m = kernel_loops(d) if len(d[1]) == 4 else loops(d)
    return name + ('' if m == 0 else rf', $\ell$' if m == 1 else rf', $\ell^{m}$')


def grid(items):
    """Pictures with captions in rows of PER_ROW cells of width CELL, one paragraph a row: items are (name,
    diagram)."""
    rows = []
    for j in range(0, len(items), PER_ROW):
        cells = [rf'\begin{{minipage}}[b]{{{CELL + 0.2:.1f}cm}}\centering' + '\n' + tikz(d) + '\n'
                 + rf'\\[1pt]{{\scriptsize {caption(name, d)}}}\end{{minipage}}' for name, d in items[j:j + PER_ROW]]
        rows.append('\\noindent\n' + '\\hspace{0.25cm}\n'.join(cells) + '\\par')
    return '\n'.join(rows) + '\n'


def document(title, sections):
    """A LaTeX document: the title, then each section (heading, text, items) or (heading, text, items, level), with
    items as in grid and level 1 (a section, the default) or 2 (a subsection)."""
    out = [PREAMBLE, rf'{{\Large {title}}}\par']
    for heading, text, items, *level in sections:
        command = 'subsection' if level and level[0] == 2 else 'section'
        out.append(rf'\{command}*{{{heading}}}' + '\n' + text + '\n\\par\n')
        if items:
            out.append(grid(items))
    out.append(r'\end{document}')
    return '\n'.join(out) + '\n'
