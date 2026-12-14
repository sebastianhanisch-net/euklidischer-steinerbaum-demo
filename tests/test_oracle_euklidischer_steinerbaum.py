"""Orakel-Test: der exakte Steinerbaum und der MST gegen andere Rechenwege.

Orakel (nichts davon benutzt Melzak, Rückverfolgung oder den Teilmengen-DP der Demo):
  1. MST nach Prim gegen die Aufzählung aller Spannbäume (Prüfer-Folgen, n^(n−2) Bäume).
  2. Eigene Aufzählung aller vollen Topologien (Einfügen von Blatt k an jede Kante; Zählung (2n−5)!! über die Formel und über Prüfer-Folgen der Steinerpunkte),
     je Topologie die Steinerpunkte frei mit scipy (L-BFGS-B, geglättete Zielfunktion mit Fortsetzung). Dieser Wert liegt nie unter dem wahren Optimum (er ist die Länge
     eines wirklichen Baums), in entarteten Fällen bis etwa 1e-3 relativ darüber.
  3. Die Definition: ein Ergebnisbaum ist optimal für seine eigene Topologie (konvex), also muss scipy auf genau dieser Topologie dieselbe Länge finden.
  4. Eigenschaften: Verhältnis V = Steiner ÷ MST nie unter 1/1,2134 (Chung und Graham, bewiesen), nie über 1; Länge unabhängig von der Reihenfolge der Punkte und von Drehung,
     Verschiebung; V unabhängig vom Maßstab.
Eingebaute Fehler müssen auffallen: MST statt Steinerbaum, nur eine feste Topologie, Simpson ohne Winkelabfrage, falsche Topologiezählung."""

import itertools
import math

import numpy as np
import pytest

import est_algorithm as A
import est_scenario as S

scipy_optimize = pytest.importorskip("scipy.optimize")


# ---------------------------------------------------------------------------------------------------------------- Orakel 1: alle Spannbäume
def pruefer_decode(seq, n):
    deg = [1] * n
    for x in seq:
        deg[x] += 1
    edges = []
    for x in seq:
        for leaf in range(n):
            if deg[leaf] == 1:
                edges.append((leaf, x))
                deg[leaf] -= 1
                deg[x] -= 1
                break
    last = [i for i in range(n) if deg[i] == 1]
    edges.append((last[0], last[1]))
    return edges


def mst_by_enumeration(pts):
    n = len(pts)
    if n == 2:
        return math.dist(pts[0], pts[1])
    return min(sum(math.dist(pts[a], pts[b]) for a, b in pruefer_decode(seq, n)) for seq in itertools.product(range(n), repeat=n - 2))


# ---------------------------------------------------------------------------------------------------------------- Orakel 2 und 3: scipy je Topologie
def topologies_by_edge_insertion(n):
    """Alle vollen Topologien auf n Terminals als Kantenlisten (Terminals 0 .. n−1, Steinerpunkte n ..): Blatt k wird an jede Kante gehängt."""
    topos = [[(0, n), (1, n), (2, n)]]
    for k in range(3, n):
        sid = n + k - 2
        new = []
        for edges in topos:
            for idx, (a, b) in enumerate(edges):
                new.append(edges[:idx] + edges[idx + 1:] + [(a, sid), (sid, b), (k, sid)])
        topos = new
    return topos


def scipy_length(pts, edges, n):
    """Kürzeste Länge einer festen Topologie: Steinerpunkte frei, geglättete Zielfunktion sqrt(d² + (ε·Maßstab)²) mit Fortsetzung ε = 1e-2 … 1e-8, gemessen mit der wahren Länge."""
    P0 = np.array(pts, float)
    ids = sorted({x for e in edges for x in e if x >= n})
    s = len(ids)
    if s == 0:
        return float(sum(np.hypot(*(P0[a] - P0[b])) for a, b in edges))
    index = {v: n + i for i, v in enumerate(ids)}
    EA = np.array([index.get(a, a) for a, b in edges])
    EB = np.array([index.get(b, b) for a, b in edges])
    cen = P0.mean(axis=0)
    sc = float(np.sqrt(((P0 - cen) ** 2).sum(1).mean())) or 1.0
    y = (cen + 0.05 * sc * np.array([[math.cos(2.1 * i), math.sin(1.7 * i)] for i in range(s)])).ravel()

    def fg(yv, eps):
        P = np.vstack([P0, yv.reshape(s, 2)])
        d = P[EA] - P[EB]
        h = np.sqrt((d ** 2).sum(1) + (eps * sc) ** 2)
        G = np.zeros_like(P)
        u = d / h[:, None]
        np.add.at(G, EA, u)
        np.add.at(G, EB, -u)
        return h.sum(), G[n:].ravel()

    for eps in (1e-2, 1e-4, 1e-6, 1e-8):
        y = scipy_optimize.minimize(fg, y, args=(eps,), jac=True, method="L-BFGS-B", options={"maxiter": 3000, "ftol": 1e-16, "gtol": 1e-11}).x
    P = np.vstack([P0, y.reshape(s, 2)])
    return float(np.sqrt(((P[EA] - P[EB]) ** 2).sum(1)).sum())


def scipy_optimum(pts):
    n = len(pts)
    return min(scipy_length(pts, e, n) for e in topologies_by_edge_insertion(n))


def oracle_ok(pts, rel_hi=2e-3) -> bool:
    """Der Baum der Demo gegen die Orakel: nie länger als scipy-Optimum, scipy nicht weiter darüber als die Glättung erlaubt, Baum nach der Definition in Ordnung."""
    tr = A.exact_tree(pts)
    sc = scipy_optimum(pts)
    return not A.check_tree(tr) and tr.length <= sc * (1 + 1e-9) and sc <= tr.length * (1 + rel_hi)


def rand_pts(n, i, menge="Quadrat"):
    return S.random_points(menge, n, 8800000 + 100 * n + i)


# ---------------------------------------------------------------------------------------------------------------- Tests
def test_prim_equals_enumeration_of_all_spanning_trees():
    for n, count in ((4, 25), (5, 12), (6, 4)):
        for i in range(count):
            pts = rand_pts(n, i)
            assert A.mst(pts)[0] == pytest.approx(mst_by_enumeration(pts), rel=1e-12)


def test_topology_count_three_ways():
    for n in range(3, 9):
        dfact = math.prod(range(1, 2 * n - 4, 2))
        assert len(A.program(n)) == dfact
        assert math.factorial(2 * n - 4) // (2 ** (n - 2) * math.factorial(n - 2)) == dfact
        if n <= 7:
            assert len(topologies_by_edge_insertion(n)) == dfact
    # Prüfer-Folgen der Steinerpunkte (jeder genau zweimal) fallen auf (2n − 5)!! Topologien zusammen: n = 5 → 90 Folgen / 3! = 15
    assert len(set(itertools.permutations([5, 5, 6, 6, 7, 7]))) // math.factorial(3) == 15


def test_all_topologies_of_the_program_are_distinct():
    """Jede Zusammenführungsfolge ist ein anderer Binärbaum: die Mengen der Blätter unter den inneren Knoten (Cluster) bestimmen den Baum."""
    for k in range(3, 8):
        steps = A.program(k)
        keys = set()
        for row in steps:
            leaves = {i: frozenset([i]) for i in range(k - 1)}
            clusters = []
            for j, (a, b) in enumerate(row):
                merged = leaves[int(a)] | leaves[int(b)]
                leaves[k + j] = merged
                clusters.append(merged)
            keys.add(frozenset(clusters))
        assert len(keys) == len(steps)


@pytest.mark.parametrize("n,count", [(4, 24), (5, 8)])
def test_exact_tree_equals_scipy_optimum_over_all_topologies(n, count):
    for i in range(count):
        assert oracle_ok(rand_pts(n, i)), (n, i)


def test_exact_tree_n6_equals_scipy_on_its_own_topology_and_not_above_scipy_optimum():
    """n = 6 (105 Topologien): scipy über alle Topologien an zwei Mengen, an weiteren vier nur auf der eigenen Topologie des Ergebnisbaums (Definition)."""
    for i in range(2):
        assert oracle_ok(rand_pts(6, i)), i
    for i in range(2, 6):
        tr = A.exact_tree(rand_pts(6, i))
        assert not A.check_tree(tr)
        assert scipy_length(list(tr.nodes[:6]), list(tr.edges), 6) == pytest.approx(tr.length, rel=1e-5)


@pytest.mark.parametrize("n", [7, 8])
def test_result_is_optimal_for_its_own_topology_n7_n8(n):
    """Definition: Der Ergebnisbaum erfüllt die 120°-Bedingung und ist damit (konvex) das Optimum seiner Topologie; scipy findet auf dieser Topologie dieselbe Länge."""
    for i in range(2):
        pts = rand_pts(n, i)
        tr = A.exact_tree(pts)
        assert not A.check_tree(tr)
        assert scipy_length(list(tr.nodes[:n]), list(tr.edges), n) == pytest.approx(tr.length, rel=1e-5)


def test_ratio_bounds_and_degrees_on_many_sets():
    bound = 1 / 1.2134
    saved = 0
    for n in (4, 5, 6):
        for i in range(30):
            pts = rand_pts(n, 1000 + i)
            tr = A.exact_tree(pts)
            m = A.mst(pts)[0]
            assert not A.check_tree(tr), (n, i)
            assert bound <= tr.length / m <= 1 + 1e-12
            assert tr.n_steiner <= n - 2
            saved += tr.length < m * (1 - 1e-9)
    assert saved > 60                     # die meisten Mengen haben eine echte Ersparnis (sonst prüfte der Test nichts)


def test_length_is_invariant_under_permutation_rotation_translation_and_scales_with_the_unit():
    pts = rand_pts(6, 77)
    base = A.exact_tree(pts).length
    assert A.exact_tree(tuple(reversed(pts))).length == pytest.approx(base, rel=1e-9)
    assert A.exact_tree(pts[2:] + pts[:2]).length == pytest.approx(base, rel=1e-9)
    ang = 0.7
    rot = tuple((math.cos(ang) * x - math.sin(ang) * y + 3.0, math.sin(ang) * x + math.cos(ang) * y - 1.0) for x, y in pts)
    assert A.exact_tree(rot).length == pytest.approx(base, rel=1e-9)
    big = tuple((12.5 * x, 12.5 * y) for x, y in pts)
    assert A.exact_tree(big).length == pytest.approx(12.5 * base, rel=1e-9)
    assert A.mst(big)[0] == pytest.approx(12.5 * A.mst(pts)[0], rel=1e-12)


def test_heuristic_is_between_exact_and_mst_and_a_valid_tree():
    for n in (4, 5, 6, 7):
        for i in range(15):
            pts = rand_pts(n, 2000 + i)
            ex, he, m = A.exact_tree(pts).length, A.heuristic_tree(pts), A.mst(pts)[0]
            assert not A.check_tree(he, optimal_shape=False)
            assert ex - 1e-9 <= he.length <= m + 1e-9


# ---------------------------------------------------------------------------------------------------------------- eingebaute Fehler müssen auffallen
def test_injected_error_mst_instead_of_steiner_is_found(monkeypatch):
    def mst_only(points):
        pts = tuple((float(x), float(y)) for x, y in points)
        return A.Tree(pts, A.mst(pts)[1], len(pts))

    sq = S.rectangle(1.0)
    assert oracle_ok(sq)
    monkeypatch.setattr(A, "exact_tree", mst_only)
    assert not oracle_ok(sq)


def test_injected_error_only_one_fixed_topology_is_found(monkeypatch):
    real = A.program
    assert all(oracle_ok(rand_pts(5, i)) for i in range(3))
    monkeypatch.setattr(A, "program", lambda k: real(k)[:1])
    assert not all(oracle_ok(rand_pts(5, i)) for i in range(12))


def test_injected_error_simpson_without_angle_check_is_found(monkeypatch):
    pts = S.isosceles(130)
    assert A.fermat_triple(*pts)[0] == pytest.approx(A.mst(pts)[0])
    monkeypatch.setattr(A, "angle_deg", lambda p, q, r: 0.0)
    assert A.fermat_triple(*pts)[0] < A.mst(pts)[0] - 1e-3          # zu kurze, unmögliche Länge: die Prüfung gegen den MST würde reißen


def test_injected_error_wrong_topology_count_is_found(monkeypatch):
    def only_root(t, j):
        return [(t, j)]

    monkeypatch.setattr(A, "_insert", only_root)
    A.program.cache_clear()
    try:
        assert len(A.program(5)) != 15
    finally:
        monkeypatch.undo()
        A.program.cache_clear()
    assert len(A.program(5)) == 15
