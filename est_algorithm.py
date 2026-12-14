"""Kern: euklidischer Steinerbaum in der Ebene (nur numpy und Standardbibliothek).

Aufgabe: n Terminals (Punkte), gesucht der kürzeste Baum aus Terminals und frei platzierbaren Steinerpunkten. Im kürzesten Baum hat jeder Steinerpunkt Grad 3 mit drei
Winkeln von genau 120°, ein Terminal hat höchstens Grad 3, und es gibt höchstens n − 2 Steinerpunkte.

Einheiten (je eine Funktion, Mini-Instanz-Test in tests/):
  mst                   billigster Spannbaum über die Terminals allein (Prim), die Vergleichsbasis
  fermat_triple         Länge und Punkt des Steinerbaums über drei Punkte (Simpson-Formel; ab einem Winkel von 120° die zwei kürzeren Seiten)
  program               alle (2k − 5)!! vollen Topologien auf k Terminals als Folge von Zusammenführungen (Melzak)
  melzak_lengths        Länge jeder Topologie und jeder Seitenwahl der gleichseitigen Dreiecke, vektorisiert
  full_component        Rückverfolgung: der volle Steinerbaum einer Topologie (oder None, wenn er nicht existiert)
  full_components       alle vollen Komponenten auf genau k Punkten, die kürzer sind als ihr MST
  exact_tree            Zusammensetzen der Komponenten über alle Teilmengen (Teilmengen-DP): der kürzeste Baum, exakt, ohne Glättung
  heuristic_tree        Heuristik „MST plus Dreiereinfügung plus Politur“ (Spezifikation im Kopf von tools/est_make_tables.py)
  check_tree            unabhängiger Prüfer: Baum, Grade, 120°-Bedingung, Länge

Zählweise der Topologien: Terminals beschriftet, Steinerpunkte unbeschriftet, ungewurzelt; (2n − 5)!! für n Terminals (3, 15, 105, 945, 10.395 für n = 4 bis 8)."""

import itertools
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

import est_constants as C

SQ3 = C.SQ3
USEFUL_TOL = 1e-10          # eine volle Komponente ist nur nützlich, wenn sie um mehr als USEFUL_TOL · MST kürzer ist als der MST ihrer Punkte
EDGE_MIN = 1e-9             # Kanten einer vollen Komponente müssen länger sein
ANGLE_TOL = 1e-5            # Grad: Abweichung von 120° beim Prüfen
CHUNK_BYTES = 32_000_000    # Speicher für die Zwischenwerte der Melzak-Rechnung je Block von Topologien


def dist(p, q) -> float:
    return math.hypot(p[0] - q[0], p[1] - q[1])


def double_factorial_topologies(k: int) -> int:
    """(2k − 5)!!: Zahl der vollen Topologien auf k >= 3 beschrifteten Terminals (Steinerpunkte unbeschriftet, ungewurzelt)."""
    out = 1
    for j in range(1, 2 * k - 4, 2):
        out *= j
    return out


# ---------------------------------------------------------------------------------------------------------------- Baum und Prüfer
@dataclass(frozen=True)
class Tree:
    """Knoten 0 .. n_terminals − 1 sind die Terminals (in der Reihenfolge der Eingabe), die übrigen die Steinerpunkte."""
    nodes: tuple              # ((x, y), ...)
    edges: tuple              # ((u, v), ...) mit u < v
    n_terminals: int

    @property
    def length(self) -> float:
        return sum(dist(self.nodes[u], self.nodes[v]) for u, v in self.edges)

    @property
    def n_steiner(self) -> int:
        return len(self.nodes) - self.n_terminals

    @property
    def steiner_points(self) -> tuple:
        return self.nodes[self.n_terminals:]


def angle_deg(p, q, r) -> float:
    """Winkel bei p zwischen den Strahlen nach q und r, in Grad (0 bei zusammenfallenden Punkten)."""
    ux, uy = q[0] - p[0], q[1] - p[1]
    vx, vy = r[0] - p[0], r[1] - p[1]
    nu, nv = math.hypot(ux, uy), math.hypot(vx, vy)
    if nu == 0 or nv == 0:
        return 0.0
    c = (ux * vx + uy * vy) / (nu * nv)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def check_tree(tree: Tree, tol_deg: float = ANGLE_TOL, optimal_shape: bool = True) -> list:
    """Unabhängiger Prüfer auf den Rohdaten: gibt die Liste der verletzten Regeln zurück (leer = in Ordnung).

    Geprüft: Kanten bilden einen zusammenhängenden Baum über alle Knoten; höchstens n − 2 Steinerpunkte; jeder Steinerpunkt hat Grad 3 und jeder Winkel an einem Knoten
    ist mindestens 120° (`optimal_shape`: bei den Ergebnissen der exakten Rechnung); Terminals haben höchstens Grad 3. Bei der Heuristik wird nur der Baum geprüft."""
    errs = []
    n, m = tree.n_terminals, len(tree.nodes)
    if len(tree.edges) != m - 1:
        errs.append(f"{len(tree.edges)} Kanten bei {m} Knoten")
    parent = list(range(m))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in tree.edges:
        parent[find(u)] = find(v)
    if len({find(x) for x in range(m)}) != 1:
        errs.append("nicht zusammenhängend")
    if len(set(tree.edges)) != len(tree.edges):
        errs.append("doppelte Kanten")
    if m - n > max(0, n - 2):
        errs.append("mehr als n − 2 Steinerpunkte")
    nb = {i: [] for i in range(m)}
    for u, v in tree.edges:
        nb[u].append(v)
        nb[v].append(u)
    for v in range(m):
        if v >= n and len(nb[v]) != 3:
            errs.append(f"Steinerpunkt {v} hat Grad {len(nb[v])}")
        if v < n and len(nb[v]) > 3 and optimal_shape:
            errs.append(f"Terminal {v} hat Grad {len(nb[v])}")
        if optimal_shape:
            for a, b in itertools.combinations(nb[v], 2):
                if angle_deg(tree.nodes[v], tree.nodes[a], tree.nodes[b]) < 120.0 - tol_deg:
                    errs.append(f"Winkel unter 120° an Knoten {v}")
    return errs


# ---------------------------------------------------------------------------------------------------------------- MST und Dreier
def mst(points) -> tuple:
    """Billigster Spannbaum über die Terminals allein (Prim, O(n²)); Gleichstände nach kleinstem Index. Gibt (Länge, Kanten (u < v)) zurück."""
    n = len(points)
    if n <= 1:
        return 0.0, ()
    P = np.asarray(points, dtype=float)
    D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    in_tree = np.zeros(n, dtype=bool)
    key = np.full(n, np.inf)
    par = np.full(n, -1, dtype=int)
    key[0] = 0.0
    total, edges = 0.0, []
    for _ in range(n):
        u = int(np.argmin(np.where(in_tree, np.inf, key)))
        in_tree[u] = True
        if par[u] >= 0:
            total += float(D[u, par[u]])
            edges.append((min(u, int(par[u])), max(u, int(par[u]))))
        closer = (~in_tree) & (D[u] < key)
        key[closer] = D[u][closer]
        par[closer] = u
    return total, tuple(sorted(edges))


def _apex(p, q, sign: int) -> tuple:
    """Spitze des gleichseitigen Dreiecks über pq; sign = +1 links, −1 rechts von p nach q."""
    mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
    dx, dy = q[0] - p[0], q[1] - p[1]
    h = SQ3 / 2
    return (mx - sign * h * dy, my + sign * h * dx)


def fermat_triple(a, b, c) -> tuple:
    """Kürzester Baum über drei Punkte: (Länge, Steinerpunkt oder None).

    Hat das Dreieck einen Winkel von mindestens 120° (oder fallen Punkte zusammen), sind es die zwei kürzeren Seiten und es gibt keinen Steinerpunkt.
    Sonst ist die Länge sqrt((x² + y² + z²)/2 + 2·√3·Fläche) (Simpson-Formel), der Steinerpunkt liegt auf der Strecke von der Spitze des gleichseitigen Dreiecks über ab zu c."""
    sides = sorted([dist(a, b), dist(b, c), dist(a, c)])
    if sides[0] < 1e-15 or max(angle_deg(a, b, c), angle_deg(b, a, c), angle_deg(c, a, b)) >= 120.0 - 1e-9:
        return sides[0] + sides[1], None            # (bei 120° fällt der Steinerpunkt mit der stumpfen Ecke zusammen: kein eigener Punkt)
    area = abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])) / 2
    length = math.sqrt((sides[0] ** 2 + sides[1] ** 2 + sides[2] ** 2) / 2 + 2 * SQ3 * area)
    cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    e = _apex(a, b, -1 if cross > 0 else 1)            # Spitze auf der von c abgewandten Seite
    cen = ((a[0] + b[0] + e[0]) / 3, (a[1] + b[1] + e[1]) / 3)
    dy = dist(e, c)
    u = ((c[0] - e[0]) / dy, (c[1] - e[1]) / dy)
    t = -2.0 * (u[0] * (e[0] - cen[0]) + u[1] * (e[1] - cen[1]))
    return length, (e[0] + t * u[0], e[1] + t * u[1])


# ---------------------------------------------------------------------------------------------------------------- volle Topologien (Melzak)
def _insert(t, j):
    """Alle Bäume, die entstehen, wenn Blatt j an eine Kante des (verschachtelten) Baums t gehängt wird; die Kante über der Wurzel zählt mit."""
    out = [(t, j)]
    if isinstance(t, tuple):
        a, b = t
        out += [(a2, b) for a2 in _insert(a, j)]
        out += [(a, b2) for b2 in _insert(b, j)]
    return out


def _steps_of(tree, k):
    steps = []

    def walk(x):
        if isinstance(x, int):
            return x
        a = walk(x[0])
        b = walk(x[1])
        steps.append((a, b))
        return k + len(steps) - 1

    walk(tree)
    return steps


@lru_cache(maxsize=None)
def program(k: int) -> np.ndarray:
    """Alle vollen Topologien auf k >= 3 Terminals als Zusammenführungsfolgen, Form (T, k − 2, 2).

    Terminal k − 1 ist das „dritte“ Blatt an der Wurzel; die Terminals 0 .. k − 2 bilden einen Binärbaum, jeder innere Knoten (ein Steinerpunkt) führt seine zwei Teile
    zu einer Spitze zusammen (Elemente 0 .. k − 2 sind Terminals, k + j die Spitze von Schritt j). T = (2k − 5)!!, jede Topologie genau einmal."""
    if k < 3:
        raise ValueError("k >= 3")
    trees = [(0, 1)]
    for j in range(2, k - 1):
        trees = [t2 for t in trees for t2 in _insert(t, j)]
    arr = np.array([_steps_of(t, k) for t in trees], dtype=np.int16)
    arr.setflags(write=False)
    return arr


def melzak_lengths(points, steps: np.ndarray) -> np.ndarray:
    """Länge je Topologie und Seitenwahl nach Melzak, Form (T, 2^(k−2)).

    Über jedem zusammengeführten Paar steht ein gleichseitiges Dreieck, die Seitenwahl (Bit j) sagt, auf welcher Seite die Spitze liegt; am Ende ist der Abstand der
    letzten Spitze zum Terminal k − 1 die Länge des Baums dieser Topologie, wenn er existiert. Für jede Seitenwahl ist der Wert eine Untergrenze der kürzesten Länge der
    Topologie; das Maximum über die Seitenwahlen ist ihre Länge, falls der volle Baum mit positiven Kanten existiert."""
    pts = np.asarray(points, dtype=float)
    k = len(pts)
    T, m, _ = steps.shape
    S = 1 << m
    N = k + m
    sg = 1.0 - 2.0 * ((np.arange(S)[None, :] >> np.arange(m)[:, None]) & 1)           # (m, S)
    h = SQ3 / 2
    chunk = max(1, CHUNK_BYTES // (16 * N * S))
    out = np.empty((T, S))
    for a in range(0, T, chunk):
        st = steps[a:a + chunk].astype(np.intp)
        tc = st.shape[0]
        ar = np.arange(tc)
        Cc = np.empty((tc, N, S, 2))
        Cc[:, :k] = pts[None, :, None, :]
        for j in range(m):
            p = Cc[ar, st[:, j, 0]]
            q = Cc[ar, st[:, j, 1]]
            d = q - p
            s = sg[j][None, :]
            Cc[:, k + j, :, 0] = 0.5 * (p[..., 0] + q[..., 0]) - s * h * d[..., 1]
            Cc[:, k + j, :, 1] = 0.5 * (p[..., 1] + q[..., 1]) + s * h * d[..., 0]
        last = Cc[:, k + m - 1]
        out[a:a + tc] = np.hypot(last[..., 0] - pts[k - 1, 0], last[..., 1] - pts[k - 1, 1])
    return out


def apex_positions(points, step_row, side: int) -> dict:
    """Lage aller Elemente der Melzak-Konstruktion einer Topologie: Terminals 0 .. k − 1 und die Spitzen k + j der gleichseitigen Dreiecke (Seitenwahl: Bit j von `side`)."""
    k = len(points)
    pos = {i: (float(points[i][0]), float(points[i][1])) for i in range(k)}
    for j, (a, b) in enumerate(step_row):
        pos[k + j] = _apex(pos[int(a)], pos[int(b)], 1 - 2 * ((side >> j) & 1))
    return pos


def full_component(points, step_row, side: int):
    """Voller Steinerbaum einer Topologie durch Rückverfolgung der Melzak-Konstruktion, oder None.

    Rückverfolgung: der Steinerpunkt jedes Schritts ist der zweite Schnitt der Geraden von seiner Spitze zu seinem Nachbarn mit dem Umkreis des gleichseitigen Dreiecks.
    Gültig nur, wenn alle Kanten positiv lang sind und an jedem Steinerpunkt drei Winkel von 120° entstehen. Gibt (Länge, Knotenliste, Kanten) zurück; Knoten 0 .. k − 1 sind
    die Terminals, k + j der Steinerpunkt des Schritts j."""
    k = len(points)
    m = len(step_row)
    pos = apex_positions(points, step_row, side)
    steps = [(int(a), int(b)) for a, b in step_row]
    consumer = {}
    for j, (a, b) in enumerate(steps):
        consumer[a] = j
        consumer[b] = j
    spos = {}
    for j in reversed(range(m)):
        e = pos[k + j]
        y = pos[k - 1] if j == m - 1 else spos[consumer[k + j]]
        a, b = steps[j]
        pa, pb = pos[a], pos[b]
        cen = ((pa[0] + pb[0] + e[0]) / 3, (pa[1] + pb[1] + e[1]) / 3)
        dy = dist(e, y)
        if dy < 1e-12:
            return None
        u = ((y[0] - e[0]) / dy, (y[1] - e[1]) / dy)
        t = -2.0 * (u[0] * (e[0] - cen[0]) + u[1] * (e[1] - cen[1]))
        if not (EDGE_MIN < t < dy - EDGE_MIN):
            return None
        spos[j] = (e[0] + t * u[0], e[1] + t * u[1])
    nodes = [pos[i] for i in range(k)] + [spos[j] for j in range(m)]
    edges = []
    for j, (a, b) in enumerate(steps):
        edges += [(a, k + j), (b, k + j)]
    edges.append((k - 1, k + m - 1))
    edges = [(min(u, v), max(u, v)) for u, v in edges]
    if any(dist(nodes[u], nodes[v]) < EDGE_MIN for u, v in edges):
        return None
    nb = {i: [] for i in range(len(nodes))}
    for u, v in edges:
        nb[u].append(v)
        nb[v].append(u)
    for s in range(k, k + m):
        for p, q in itertools.combinations(nb[s], 2):
            if abs(angle_deg(nodes[s], nodes[p], nodes[q]) - 120.0) > ANGLE_TOL:
                return None
    return sum(dist(nodes[u], nodes[v]) for u, v in edges), nodes, edges


def full_components(points, mst_length: float) -> list:
    """Alle vollen Steinerbäume auf allen k >= 3 Punkten, die kürzer sind als `mst_length` (der MST dieser Punkte): Liste von (Länge, Knoten, Kanten, Schritte, Seitenwahl).

    Auswahl: Melzak-Länge der Topologie = Maximum über die Seitenwahlen; ist es nicht kleiner als der MST, kann die Komponente nie nützlich sein (der MST steht dann
    als Folge von Strecken schon zur Verfügung), und die Topologie wird nicht zurückverfolgt."""
    k = len(points)
    steps = program(k)
    L = melzak_lengths(points, steps)
    side = L.argmax(axis=1)
    best = L[np.arange(len(steps)), side]
    out = []
    for t in np.nonzero(best < mst_length * (1.0 - USEFUL_TOL))[0]:
        r = full_component(points, steps[t], int(side[t]))
        if r is not None:
            out.append((*r, steps[t], int(side[t])))
    return out


# ---------------------------------------------------------------------------------------------------------------- exakt: Teilmengen-DP
def exact_tree(points) -> Tree:
    """Kürzester Baum aus Terminals und freien Steinerpunkten, exakt (ohne Glättung): Steinerbaum = Zusammensetzung voller Komponenten, die sich nur in Terminals treffen.

    Komponenten: Strecken zwischen je zwei Terminals und alle nützlichen vollen Komponenten auf jeder Teilmenge mit k >= 3 Punkten. Zusammensetzen: Teilmengen-DP über die
    Menge der erreichten Terminals, jede neue Komponente trifft sie in genau einem Terminal (Hyperbaum). Rechenzeit wächst mit (2k − 5)!! · 2^(k−2) für die größte Teilmenge."""
    pts = [(float(x), float(y)) for x, y in points]
    n = len(pts)
    if n == 0:
        raise ValueError("mindestens ein Punkt")
    if n == 1:
        return Tree(tuple(pts), (), 1)
    comps = []                                      # (Maske, Länge, Knotenliste, Kanten, Mitglieder)
    for i, j in itertools.combinations(range(n), 2):
        comps.append(((1 << i) | (1 << j), dist(pts[i], pts[j]), [pts[i], pts[j]], [(0, 1)], (i, j)))
    for kk in range(3, n + 1):
        for S in itertools.combinations(range(n), kk):
            sub = [pts[i] for i in S]
            for length, nodes, edges, _, _ in full_components(sub, mst(sub)[0]):
                comps.append((sum(1 << i for i in S), length, nodes, edges, S))
    size = 1 << n
    cost = [math.inf] * size
    prev = [None] * size
    cost[1] = 0.0
    for c in range(1, size):
        if cost[c] == math.inf:
            continue
        for ci, (mask, length, _, _, _) in enumerate(comps):
            if bin(mask & c).count("1") == 1:
                c2 = c | mask
                if cost[c] + length < cost[c2] - 1e-13:
                    cost[c2] = cost[c] + length
                    prev[c2] = (c, ci)
    nodes = list(pts)
    edges = []
    c = size - 1
    while c != 1:
        c0, ci = prev[c]
        _, _, cnodes, cedges, members = comps[ci]
        k = len(members)
        gid = {}
        for lid, p in enumerate(cnodes):
            if lid < k:
                gid[lid] = members[lid]
            else:
                gid[lid] = len(nodes)
                nodes.append(p)
        edges += [(min(gid[u], gid[v]), max(gid[u], gid[v])) for u, v in cedges]
        c = c0
    return Tree(tuple(nodes), tuple(sorted(edges)), n)


# ---------------------------------------------------------------------------------------------------------------- Heuristik
def heuristic_tree(points, polish_sweeps: int = 3000) -> Tree:
    """Heuristik „MST plus Dreiereinfügung plus Politur“.

    1. Start: der MST. 2. Wiederholt (höchstens 6n Züge): unter allen Knoten v mit zwei Nachbarn a, b, bei denen alle drei Winkel des Dreiecks v, a, b unter 120° liegen, den Zug
    mit dem größten Gewinn |va| + |vb| − (Länge des Steinerbaums über v, a, b) wählen, solange der Gewinn größer ist als 1e-9 mal die MST-Länge; die Kanten va und vb werden durch einen
    Steinerpunkt am Fermat-Punkt von v, a, b ersetzt; Steinerpunkte vom Grad 2 werden entfernt. 3. Politur: bei festem Baum rücken die Steinerpunkte reihum auf den gewichteten
    Mittelpunkt ihrer Nachbarn (Weiszfeld-Schritt, Gauß-Seidel), bis keiner sich mehr als 1e-14 mal die MST-Länge bewegt, höchstens `polish_sweeps` Durchläufe."""
    pts = [(float(x), float(y)) for x, y in points]
    n = len(pts)
    total, medges = mst(pts)
    if n < 3 or total == 0:
        return Tree(tuple(pts), medges, n)
    pos = {i: pts[i] for i in range(n)}
    adj = {i: set() for i in range(n)}
    for a, b in medges:
        adj[a].add(b)
        adj[b].add(a)
    nxt = n
    thr = 1e-9 * total
    for _ in range(6 * n):
        best = None
        for v in sorted(adj):
            for a, b in itertools.combinations(sorted(adj[v]), 2):
                pv, pa, pb = pos[v], pos[a], pos[b]
                if max(angle_deg(pv, pa, pb), angle_deg(pa, pv, pb), angle_deg(pb, pv, pa)) >= 120.0:
                    continue
                gain = dist(pv, pa) + dist(pv, pb) - fermat_triple(pv, pa, pb)[0]
                if gain > thr and (best is None or gain > best[0] + 1e-13 * total):
                    best = (gain, v, a, b)
        if best is None:
            break
        _, v, a, b = best
        s = nxt
        nxt += 1
        pos[s] = fermat_triple(pos[v], pos[a], pos[b])[1]
        for x in (a, b):
            adj[v].discard(x)
            adj[x].discard(v)
        adj[s] = {v, a, b}
        for y in (v, a, b):
            adj[y].add(s)
        changed = True
        while changed:
            changed = False
            for x in sorted(adj):
                if x >= n and len(adj[x]) == 2:
                    y, z = sorted(adj[x])
                    adj[y].discard(x)
                    adj[z].discard(x)
                    adj[y].add(z)
                    adj[z].add(y)
                    del adj[x]
                    changed = True
                    break
    st = sorted(x for x in adj if x >= n)
    for _ in range(polish_sweeps):
        moved = 0.0
        for x in st:
            w = {y: 1.0 / max(dist(pos[x], pos[y]), 1e-12) for y in adj[x]}
            sw = sum(w.values())
            new = (sum(w[y] * pos[y][0] for y in w) / sw, sum(w[y] * pos[y][1] for y in w) / sw)
            moved = max(moved, dist(new, pos[x]))
            pos[x] = new
        if moved < 1e-14 * total:
            break
    ids = list(range(n)) + st
    remap = {old: i for i, old in enumerate(ids)}
    nodes = tuple(pos[old] for old in ids)
    edges = sorted({(min(remap[x], remap[y]), max(remap[x], remap[y])) for x in adj for y in adj[x]})
    return Tree(nodes, tuple(edges), n)
