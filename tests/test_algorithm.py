"""Kern gegen Handrechnung (Mini-Instanzen aus conftest.py) und je Einheit ein kleiner Test (DEMO-PLAYBOOK §1b)."""

import math

import numpy as np
import pytest

import est_algorithm as A
import est_scenario as S

SQ3 = math.sqrt(3.0)


# ---------------------------------------------------------------------------------------------------------------- mst
def test_mst_of_the_equilateral_triangle_and_the_square(tri, square):
    assert A.mst(tri)[0] == pytest.approx(2.0)
    assert A.mst(square)[0] == pytest.approx(3.0)
    assert len(A.mst(square)[1]) == 3


def test_mst_picks_the_shortest_edges_on_a_line():
    pts = ((0.0, 0.0), (1.0, 0.0), (3.0, 0.0), (6.0, 0.0))
    length, edges = A.mst(pts)
    assert length == pytest.approx(6.0) and edges == ((0, 1), (1, 2), (2, 3))


# ---------------------------------------------------------------------------------------------------------------- fermat_triple
def test_fermat_triple_equilateral_triangle_is_sqrt3_with_the_center_as_steiner_point(tri):
    length, p = A.fermat_triple(*tri)
    assert length == pytest.approx(SQ3, rel=1e-12)
    assert p == pytest.approx((0.5, SQ3 / 6), abs=1e-12)
    for q in tri:
        assert math.dist(p, q) == pytest.approx(1 / SQ3, rel=1e-12)
    assert A.angle_deg(p, tri[0], tri[1]) == pytest.approx(120.0, abs=1e-9)


def test_fermat_triple_right_angle_isosceles_is_cos15_times_mst():
    pts = S.isosceles(90)
    length, p = A.fermat_triple(*pts)
    assert length / A.mst(pts)[0] == pytest.approx(math.cos(math.radians(15)), rel=1e-12)       # V(90°) = 0,9659258
    assert p is not None


def test_fermat_triple_from_120_degrees_is_the_two_shorter_sides_without_a_point():
    for theta in (120, 130, 170):
        length, p = A.fermat_triple(*S.isosceles(theta))
        assert p is None and length == pytest.approx(2.0)


@pytest.mark.parametrize("theta", [60, 70, 83.6, 90, 100, 110, 119])
def test_fermat_triple_closed_form_sin_theta_half_plus_30(theta):
    pts = S.isosceles(theta)
    assert A.fermat_triple(*pts)[0] / 2.0 == pytest.approx(math.sin(math.radians(theta / 2 + 30)), rel=1e-12)


def test_fermat_point_is_the_geometric_median_by_a_second_method():
    """Zweiter Weg: Weiszfeld-Iteration findet denselben Punkt und dieselbe Abstandssumme."""
    a, b, c = (0.0, 0.0), (4.0, 0.5), (1.0, 3.0)
    length, p = A.fermat_triple(a, b, c)
    f = np.mean([a, b, c], axis=0)
    for _ in range(3000):
        w = [1 / max(math.dist(f, q), 1e-15) for q in (a, b, c)]
        f = np.array([sum(wi * q[0] for wi, q in zip(w, (a, b, c))) / sum(w), sum(wi * q[1] for wi, q in zip(w, (a, b, c))) / sum(w)])
    assert p == pytest.approx(tuple(f), abs=1e-9)
    assert length == pytest.approx(sum(math.dist(f, q) for q in (a, b, c)), rel=1e-12)


# ---------------------------------------------------------------------------------------------------------------- program und melzak_lengths
def test_program_counts_and_shapes():
    for k, expect in ((3, 1), (4, 3), (5, 15), (6, 105), (7, 945), (8, 10395)):
        steps = A.program(k)
        assert steps.shape == (expect, k - 2, 2)


def test_melzak_length_of_the_square_by_hand(square):
    """Von Hand: Spitzen (0,5 | −√3/2) und (0,5 | 1 + √3/2) über zwei gegenüberliegenden Seiten, Abstand 1 + √3; das Maximum über die Seitenwahlen ist die Länge."""
    L = A.melzak_lengths(square, A.program(4))
    assert L.shape == (3, 4)
    # zwei Topologien (Paarung an gegenüberliegenden Seiten) haben 1 + √3, die Diagonalpaarung nur √3 (Untergrenze; ihr echter Baum ist entartet und länger)
    assert sorted(L.max(axis=1).tolist()) == pytest.approx([SQ3, 1 + SQ3, 1 + SQ3], rel=1e-12)


def test_vectorized_melzak_equals_the_scalar_apex_chain():
    """Die vektorisierte Rechnung gegen die Kette der Spitzen in Einzelschritten (`apex_positions`), für ausgewählte Topologien und Seitenwahlen."""
    rng = np.random.default_rng(0)
    pts = tuple((float(x), float(y)) for x, y in rng.random((5, 2)))
    steps = A.program(5)
    L = A.melzak_lengths(pts, steps)
    for t in (0, 3, 7, 14):
        for s in (0, 1, 5, 7):
            pos = A.apex_positions(pts, steps[t], s)
            assert L[t, s] == pytest.approx(math.dist(pos[5 + len(steps[t]) - 1], pos[4]), rel=1e-12)


def test_melzak_lengths_do_not_depend_on_the_chunk_size(monkeypatch, square):
    full = A.melzak_lengths(S.random_points("Quadrat", 6, 3), A.program(6))
    monkeypatch.setattr(A, "CHUNK_BYTES", 5000)                          # erzwingt viele kleine Blöcke
    assert np.array_equal(A.melzak_lengths(S.random_points("Quadrat", 6, 3), A.program(6)), full)


# ---------------------------------------------------------------------------------------------------------------- full_component und exact_tree
def test_exact_tree_of_the_equilateral_triangle(tri):
    tr = A.exact_tree(tri)
    assert tr.length == pytest.approx(SQ3, rel=1e-12) and tr.n_steiner == 1 and not A.check_tree(tr)


def test_exact_tree_of_the_square_has_two_steiner_points_and_length_one_plus_sqrt3(square):
    tr = A.exact_tree(square)
    assert tr.length == pytest.approx(1 + SQ3, rel=1e-12) and tr.n_steiner == 2 and not A.check_tree(tr)
    for sp in tr.steiner_points:
        d = sorted(math.dist(sp, q) for q in square)
        assert d[0] == pytest.approx(1 / SQ3, abs=1e-9) and d[1] == pytest.approx(1 / SQ3, abs=1e-9)
    assert math.dist(*tr.steiner_points) == pytest.approx(1 - 1 / SQ3, abs=1e-9)


@pytest.mark.parametrize("t", [1.0, 1.5, 2.0, 3.0, 5.0])
def test_exact_tree_of_rectangles_is_b_plus_a_sqrt3(t):
    pts = S.rectangle(t)
    assert A.mst(pts)[0] == pytest.approx(t + 2.0)
    assert A.exact_tree(pts).length == pytest.approx(t + SQ3, rel=1e-12)


def test_exact_tree_of_the_60_degree_rhombus_is_sqrt7():
    tr = A.exact_tree(S.rhombus(60))
    assert tr.length == pytest.approx(math.sqrt(7), rel=1e-12) and tr.length / 3.0 == pytest.approx(math.sqrt(7) / 3)


@pytest.mark.parametrize("n,steiner", [(3, 1), (5, 2), (7, 3)])
def test_zigzag_chain_odd_n_reaches_sqrt3_half_with_different_points(n, steiner):
    chain = S.zigzag_chain(n)
    assert A.mst(chain)[0] == pytest.approx(n - 1.0)
    tr = A.exact_tree(chain)
    assert tr.length == pytest.approx((n - 1) / 2 * SQ3, rel=1e-12)
    assert tr.length / (n - 1) == pytest.approx(SQ3 / 2, rel=1e-12) and tr.n_steiner == steiner


def test_zigzag_chain_even_n_stays_above_the_limit():
    for n, expect in ((4, math.sqrt(7) / 3), (6, 0.87178)):
        chain = S.zigzag_chain(n)
        v = A.exact_tree(chain).length / A.mst(chain)[0]
        assert v == pytest.approx(expect, abs=1e-5) and v > SQ3 / 2 + 1e-3


def test_regular_hexagon_has_no_saving_and_the_pentagon_a_small_one():
    hexa = tuple((math.cos(2 * math.pi * i / 6), math.sin(2 * math.pi * i / 6)) for i in range(6))
    assert A.exact_tree(hexa).length == pytest.approx(A.mst(hexa)[0], rel=1e-9) and A.exact_tree(hexa).n_steiner == 0
    pent = tuple((math.cos(2 * math.pi * i / 5), math.sin(2 * math.pi * i / 5)) for i in range(5))
    assert A.exact_tree(pent).length / A.mst(pent)[0] == pytest.approx(0.97278921, abs=1e-7)       # Wert einer unabhängigen Aufzählung


def test_terminal_in_the_fermat_position_saves_nothing(tri):
    pts = tri + ((0.5, SQ3 / 6),)
    assert A.mst(pts)[0] == pytest.approx(SQ3, rel=1e-12)
    tr = A.exact_tree(pts)
    assert tr.length == pytest.approx(SQ3, rel=1e-9) and tr.n_steiner == 0


def test_full_component_returns_none_when_the_angle_condition_fails():
    """Vier fast kollineare Punkte (Winkel weit über 120°): keine Topologie hat einen vollen Baum, obwohl eine Melzak-Länge unter dem MST liegt (Untergrenze, kein Baum)."""
    pts = ((0.0, 0.0), (1.0, 0.0), (2.0, 0.1), (3.0, 0.0))
    steps = A.program(4)
    L = A.melzak_lengths(pts, steps)
    sides = L.argmax(axis=1)
    assert all(A.full_component(pts, steps[t], int(sides[t])) is None for t in range(len(steps)))
    assert L.max(axis=1).min() < A.mst(pts)[0] - 0.1                     # die Längenauswahl allein würde diese Topologie durchlassen: erst die Rückverfolgung verwirft sie
    assert A.full_components(pts, A.mst(pts)[0]) == []
    assert A.exact_tree(pts).length == pytest.approx(A.mst(pts)[0])


def test_full_components_are_only_returned_when_shorter_than_the_mst(square):
    comps = A.full_components(square, A.mst(square)[0])
    assert len(comps) == 2 and all(c[0] == pytest.approx(1 + SQ3) for c in comps)
    assert A.full_components(square, 2.7) == []         # eine Schranke unter dem Baum: keine Komponente nützlich


def test_exact_tree_is_never_longer_than_the_mst_and_matches_exact_unit_tests_on_collinear_points():
    line = ((0.0, 0.0), (1.0, 0.0), (2.5, 0.0), (4.0, 0.0), (7.0, 0.0))
    tr = A.exact_tree(line)
    assert tr.length == pytest.approx(7.0) and tr.n_steiner == 0 and not A.check_tree(tr)


# ---------------------------------------------------------------------------------------------------------------- Heuristik
def test_heuristic_is_optimal_on_the_triangle_and_close_on_the_square(tri, square):
    h3 = A.heuristic_tree(tri)
    assert h3.length == pytest.approx(SQ3, rel=1e-9) and h3.n_steiner == 1
    h4 = A.heuristic_tree(square)
    assert 1 + SQ3 - 1e-9 <= h4.length < 3.0 and h4.n_steiner >= 1


def test_heuristic_fixes_the_mst_when_no_triple_can_be_shortened():
    line = ((0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0))
    h = A.heuristic_tree(line)
    assert h.n_steiner == 0 and h.length == pytest.approx(3.0)


def test_heuristic_never_beats_the_exact_tree_on_a_sample():
    for i in range(20):
        pts = S.random_points("Quadrat", 6, 5100 + i)
        assert A.heuristic_tree(pts).length >= A.exact_tree(pts).length - 1e-9


# ---------------------------------------------------------------------------------------------------------------- Prüfer
def test_check_tree_rejects_a_wrong_tree(square):
    good = A.exact_tree(square)
    assert A.check_tree(good) == []
    pts = good.nodes
    bad_edges = tuple(e for e in good.edges if e != good.edges[0])
    assert A.check_tree(A.Tree(pts, bad_edges, 4))                       # zu wenige Kanten, nicht zusammenhängend
    mst_tree = A.Tree(tuple(square), A.mst(square)[1], 4)
    assert any("Winkel" in e for e in A.check_tree(mst_tree))            # der MST des Quadrats ist ein Baum, hat aber 90°-Winkel: kein kürzester Baum
    assert A.check_tree(mst_tree, optimal_shape=False) == []             # als bloßer Baum (Heuristik-Prüfung) ist er in Ordnung
    star = A.Tree(tuple(square) + ((0.5, 0.5),), ((0, 4), (1, 4), (2, 4), (3, 4)), 4)
    assert any("Grad" in e for e in A.check_tree(star))                  # Steinerpunkt mit Grad 4
