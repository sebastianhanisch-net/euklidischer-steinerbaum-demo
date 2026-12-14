"""Randfälle, an denen Kernroutinen erfahrungsgemäß brechen (DEMO-PLAYBOOK §12): n = 1, n = 2, genau drei Punkte, Gleichstände, entartete Mengen, Grenzen inklusive."""

import math

import pytest

import est_algorithm as A
import est_constants as C
import est_evaluation as E
import est_scenario as S

SQ3 = math.sqrt(3.0)


def test_one_point_has_a_tree_of_length_zero():
    tr = A.exact_tree(((2.0, 3.0),))
    assert tr.length == 0 and tr.n_steiner == 0 and tr.edges == () and A.check_tree(tr) == []
    assert A.mst(((2.0, 3.0),)) == (0.0, ())
    assert A.heuristic_tree(((2.0, 3.0),)).length == 0


def test_exactly_two_points_are_one_segment():
    tr = A.exact_tree(((0.0, 0.0), (3.0, 4.0)))
    assert tr.length == pytest.approx(5.0) and tr.n_steiner == 0 and tr.edges == ((0, 1),)
    assert A.heuristic_tree(((0.0, 0.0), (3.0, 4.0))).length == pytest.approx(5.0)


def test_exactly_three_points_is_the_fermat_case_and_equals_the_simpson_formula():
    for i in range(10):
        pts = S.random_points("Quadrat", 3, 40 + i)
        assert A.exact_tree(pts).length == pytest.approx(A.fermat_triple(*pts)[0], rel=1e-12)


def test_duplicate_points_collapse_without_error():
    pts = ((0.0, 0.0), (0.0, 0.0), (1.0, 0.0), (0.5, SQ3 / 2))
    tr = A.exact_tree(pts)
    assert tr.length == pytest.approx(SQ3, rel=1e-9) and A.check_tree(tr, optimal_shape=False) == []
    assert A.mst(pts)[0] == pytest.approx(2.0)
    assert A.heuristic_tree(pts).length >= tr.length - 1e-9


def test_all_points_equal_gives_ratio_one_without_division_by_zero():
    pts = ((1.0, 1.0),) * 4
    a = E.analyse_points(pts)
    assert a.mst_length == 0 and a.v == 1.0 and a.saving_pct == 0.0 and a.heur_gap_pct == 0.0 and a.n_steiner == 0


def test_collinear_points_have_no_steiner_point():
    for n in (3, 5, 8):
        pts = tuple((float(i) * 1.7, 0.5 * i) for i in range(n))
        tr = A.exact_tree(pts)
        assert tr.n_steiner == 0 and tr.length == pytest.approx(A.mst(pts)[0])


def test_angle_of_exactly_120_degrees_is_the_boundary_without_a_steiner_point():
    t = math.radians(120)
    pts = ((0.0, 0.0), (1.0, 0.0), (math.cos(t), math.sin(t)))
    length, p = A.fermat_triple(*pts)
    assert p is None and length == pytest.approx(2.0)
    just_below = S.isosceles(119.9)
    assert A.fermat_triple(*just_below)[1] is not None


def test_ties_between_equal_topologies_do_not_depend_on_the_input_order(square):
    """Das Quadrat hat zwei gleich lange Bäume: die Länge ist gleich, gleich welche Reihenfolge, die Zahl der Steinerpunkte auch."""
    for perm in ((0, 1, 2, 3), (3, 2, 1, 0), (1, 3, 0, 2)):
        tr = A.exact_tree(tuple(square[i] for i in perm))
        assert tr.length == pytest.approx(1 + SQ3, rel=1e-12) and tr.n_steiner == 2


def test_input_validation():
    with pytest.raises(ValueError):
        A.exact_tree(())
    with pytest.raises(ValueError):
        A.program(2)
    with pytest.raises(ValueError):
        S.random_points("Kreis", 5, 1)
    with pytest.raises(ValueError):
        S.random_points("Quadrat", 0, 1)
    with pytest.raises(ValueError):
        S.zigzag_chain(2)
    with pytest.raises(ValueError):
        S.fixed_set("unbekannt")
    with pytest.raises(ValueError):
        E.melzak_view(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)))


def test_perturbation_with_zero_eps_leaves_the_set_unchanged_and_larger_eps_moves_it():
    base = S.zigzag_chain(5)
    assert S.perturb(base, 0.0, 1) == tuple((float(x), float(y)) for x, y in base)
    moved = S.perturb(base, 0.3, 1)
    assert moved != tuple(base) and all(abs(a[0] - b[0]) <= 0.3 and abs(a[1] - b[1]) <= 0.3 for a, b in zip(moved, base))


def test_slider_bounds_are_inclusive_and_the_cells_cover_the_range():
    assert C.N_MIN == 4 and C.N_MAX == 8
    assert set(range(C.N_MIN, C.N_MAX + 1)) == {n for (_, n) in C.CELLS_RANDOM}
    assert S.isosceles(C.THETA_MIN) and S.isosceles(C.THETA_MAX) and S.rectangle(C.T_MAX) and S.rhombus(C.PHI_MAX)
    assert A.exact_tree(S.rectangle(C.T_MIN)).n_steiner == 2 and A.exact_tree(S.rhombus(C.PHI_MIN)).n_steiner == 2
