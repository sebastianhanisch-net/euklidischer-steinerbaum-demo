"""Verdikte und Kennzahlen an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Zahl im Text und jede Schwelle der Art steht hier.

Ein Verdikt ist eine reine Funktion (Art, Text) und bekommt Zahlen, nicht Seeds. Damit prüft der Test die Grenzen und jede genannte Zahl direkt."""

import math

import numpy as np
import pytest

import est_evaluation as ev

SQ3_HALF = math.sqrt(3) / 2


def _cell(v, k=None, mst=None, hv=None, n=4, menge="Quadrat"):
    v = np.array(v, dtype=float)
    c = {"v": v, "k": np.array(k if k is not None else [1] * len(v)), "mst": np.array(mst if mst is not None else [1.0] * len(v)), "n": n, "menge": menge}
    if hv is not None:
        c["hv"] = np.array(hv, dtype=float)
    return c


# ---------------------------------------------------------------------------------------------------------------- Formatierung und geschlossene Formen
def test_number_formatting_uses_decimal_comma():
    assert ev.num(0.866025, 4) == "0,8660" and ev.pct(13.397) == "13,4 %" and ev.pct(13.397, 2) == "13,40 %"


def test_closed_forms_at_their_known_points():
    assert ev.v_isosceles_closed_form(60) == pytest.approx(SQ3_HALF)
    assert ev.v_isosceles_closed_form(90) == pytest.approx(math.sin(math.radians(75)))
    assert ev.v_isosceles_closed_form(120) == 1.0 and ev.v_isosceles_closed_form(150) == 1.0
    assert ev.v_rectangle_closed_form(1.0) == pytest.approx((1 + math.sqrt(3)) / 3)
    assert ev.v_rectangle_closed_form(5.0) == pytest.approx((5 + math.sqrt(3)) / 7)


def test_ratio_without_mst_length_is_one():
    assert ev.ratio(0.0, 0.0) == 1.0 and ev.ratio(1.5, 2.0) == 0.75


# ---------------------------------------------------------------------------------------------------------------- Dreieck, Rechteck, Raute
def test_verdict_triangle_branches():
    kind, text = ev.verdict_triangle(60, SQ3_HALF, True)
    assert kind == "success" and "0,8660" in text and "**13,4 %**" in text and "13,4 %, die man oft als allgemeine Ersparnis liest, gelten exakt für dieses Dreieck" in text
    kind, text = ev.verdict_triangle(90, math.sin(math.radians(75)), True)
    assert kind == "info" and "0,9659" in text and "**3,4 %**" in text and "weniger als die 13,4 %" in text
    kind, text = ev.verdict_triangle(130, 1.0, False)
    assert kind == "info" and "130°" in text and "kein Steinerpunkt" in text and "alle drei" in text and "V = 1,0000" in text


def test_verdict_rectangle_branches():
    kind, text = ev.verdict_rectangle(1.0, (1 + math.sqrt(3)) / 3, 2)
    assert kind == "success" and "Quadrat" in text and "0,9107" in text and "**8,9 %**" in text and "2 Steinerpunkten" in text
    kind, text = ev.verdict_rectangle(2.0, (2 + math.sqrt(3)) / 4, 2)
    assert kind == "info" and "1 : 2,0" in text and "0,9330" in text and "**6,7 %**" in text


def test_verdict_rhombus_branches():
    kind, text = ev.verdict_rhombus(60, math.sqrt(7) / 3, 2)
    assert kind == "success" and "0,8819" in text and "√7 ÷ 3" in text and "**11,8 %**" in text
    kind, text = ev.verdict_rhombus(90, (1 + math.sqrt(3)) / 3, 2)
    assert kind == "info" and "Quadrat" in text and "**8,9 %**" in text
    kind, text = ev.verdict_rhombus(75, 0.9, 2)
    assert kind == "info" and "75°" in text and "**10,0 %**" in text


# ---------------------------------------------------------------------------------------------------------------- eine Menge
def test_verdict_set_triangle_without_and_with_cell(tri):
    a = ev.analyse_points(tri)
    assert a.n_steiner == 1 and a.v == pytest.approx(SQ3_HALF) and a.heur_optimal
    kind, text = ev.verdict_set(a, None)
    assert kind == "info" and "0,8660" in text and "**13,4 %**" in text and "1 Steinerpunkt" in text and "Steinerpunkten" not in text
    kind, text = ev.verdict_set(a, _cell([0.9, 0.95, 1.0, 0.97]))
    assert "4 feste Mengen" in text and "4,5 %" in text and "2,10 Prozentpunkte" in text and "10,0 %" in text and "erreicht keine Menge" in text
    kind, text = ev.verdict_set(a, _cell([0.8, 0.95, 1.0, 0.97]))
    assert "erreicht mindestens eine Menge die 13,4 %" in text


def test_verdict_set_without_steiner_point_names_the_no_effect_case():
    a = ev.analyse_points(((0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0)))
    kind, text = ev.verdict_set(a, None)
    assert a.n_steiner == 0 and a.v == 1.0 and "hilft kein Steinerpunkt" in text and "V = 1" in text


def test_verdict_batch_names_sample_size_mean_share_and_minimum():
    live = _cell([1.0, 1.0, 0.9, 0.96], k=[0, 0, 1, 1])
    kind, text = ev.verdict_batch(live, None, 5, "Quadrat")
    assert kind == "info" and "4 Mengen mit n = 5 (Quadrat)" in text and "V = 0,9650" in text and "Standardfehler 0,0236" in text
    assert "**3,5 %**" in text and "in 50 % der Mengen" in text and "kleinstes V dieser Stichprobe 0,9000" in text
    kind, text = ev.verdict_batch(live, _cell([0.9, 0.9]), 5, "Quadrat")
    assert "Eingefrorene Stichprobe (2 Mengen)" in text and "Mittel V = 0,9000" in text and "ohne Ersparnis in 0 %" in text


def test_verdict_expectation_branches():
    cells = [(4, _cell([0.9, 0.95])), (5, _cell([0.92, 0.97]))]
    kind, text = ev.verdict_expectation(cells)
    assert kind == "warning" and "in keiner von 4 Mengen" in text and "10,0 %" in text and "V = 0,9000" in text and "5,5 bis 7,5 %" in text
    kind, text = ev.verdict_expectation([(4, _cell([0.86, 0.95]))])
    assert "erreicht mindestens eine Menge die 13,4 %" in text and "V = 0,8600" in text


def test_verdict_heuristic_names_the_method_and_counts_non_optimal_sets():
    cell = _cell([0.9] * 4, hv=[0.9, 0.9, 0.99, 0.9])
    kind, text = ev.verdict_heuristic([(4, cell)], "MST plus Dreiereinfügung plus Politur")
    assert kind == "warning" and "„MST plus Dreiereinfügung plus Politur“" in text
    assert "25 bis 25 % der Mengen" in text and "2,50 bis 2,50 %" in text and "10,0 %" in text and "für diese Umsetzung" in text


def test_verdict_built_branches():
    kind, text = ev.verdict_built("Kette n = 5", 0.0, SQ3_HALF, SQ3_HALF, float("nan"), 1)
    assert kind == "success" and "0,86603" in text and "**13,40 %**" in text and "genau √3/2" in text
    kind, text = ev.verdict_built("Suchmenge n = 5", 0.0, 0.9, 0.9, float("nan"), 1)
    assert kind == "info" and "**10,00 %**" in text and "genau" not in text
    kind, text = ev.verdict_built("Kette n = 5", 0.05, SQ3_HALF, 0.93, 0.004, 100)
    assert kind == "info" and "0,05" in text and "V = 0,9300" in text and "Standardfehler 0,0040, 100 Mengen" in text
    assert "**7,0 %** statt 13,4 %" in text and "6,4 Prozentpunkte weniger" in text


def test_verdict_surcharge_threshold_is_inclusive():
    effect = {"share_pays": 0.6, "pooled_saving_pct": 1.3, "break_even_pct": 7.5}
    kind, text = ev.verdict_surcharge(5.0, effect, "Quadrat, n = 5")
    assert kind == "info" and "5,0 %" in text and "60 %" in text and "1,3 %" in text and "7,5 %" in text and "Quadrat, n = 5" in text
    assert ev.verdict_surcharge(7.5, effect, "x")[0] == "warning"
    assert ev.verdict_surcharge(8.0, effect, "x")[0] == "warning"


# ---------------------------------------------------------------------------------------------------------------- Kennzahlen
def test_sample_stats_by_hand():
    s = ev.sample_stats(_cell([1.0, 1.0, 0.9, 0.96], k=[0, 0, 1, 2], hv=[1.0, 1.0, 0.9, 0.99]))
    assert s["N"] == 4 and s["v_mean"] == pytest.approx(0.965) and s["v_min"] == 0.9 and s["share_saving"] == 0.5 and s["k_mean"] == 0.75
    assert s["v_se"] == pytest.approx(0.0236290, rel=1e-4) and s["saving_mean_pct"] == pytest.approx(3.5)
    assert s["heur_optimal"] == 3 and s["heur_gap_max"] == pytest.approx(100 * 0.03 / 0.96) and s["heur_gap_mean"] == pytest.approx(100 * 0.03 / 0.96 / 4)
    assert s["heur_saving_mean_pct"] == pytest.approx(100 * (1 - 0.9725))


def test_saving_threshold_is_the_documented_epsilon():
    s = ev.sample_stats(_cell([1 - 5e-10, 1 - 2e-9]))
    assert s["share_saving"] == 0.5                                        # 5e-10 liegt unter der Schwelle 1e-9, 2e-9 darüber


def test_saving_per_steiner_point_and_surcharge_effect_by_hand():
    c = {"v": np.array([0.9]), "k": np.array([1]), "mst": np.array([2.0]), "n": 3}
    assert ev.saving_per_steiner_point(c) == pytest.approx(0.2)            # Ersparnis 0,2 bei einer mittleren Kante von 1,0 und einem Steinerpunkt
    e0, e10, e20 = (ev.surcharge_effect(c, z) for z in (0.0, 10.0, 20.0))
    assert e0["pooled_saving_pct"] == pytest.approx(10.0) and e0["share_pays"] == 1.0
    assert e10["pooled_saving_pct"] == pytest.approx(5.0) and e10["share_pays"] == 1.0 and e10["break_even_pct"] == pytest.approx(20.0)
    assert e20["pooled_saving_pct"] == pytest.approx(0.0, abs=1e-9) and e20["share_pays"] == 0.0


def test_saving_per_steiner_point_pools_by_sum_not_by_mean_of_ratios():
    c = {"v": np.array([0.9, 0.5]), "k": np.array([1, 3]), "mst": np.array([2.0, 4.0]), "n": 3}
    # Mengen: Ersparnis 0,2 und 2,0; Steinerpunkte mal mittlere Kante: 1·1,0 und 3·2,0 → (0,2 + 2,0) ÷ (1,0 + 6,0)
    assert ev.saving_per_steiner_point(c) == pytest.approx(2.2 / 7.0)


def test_surcharge_curve_is_monotone_falling():
    c = {"v": np.array([0.9, 0.95, 1.0]), "k": np.array([1, 1, 0]), "mst": np.array([2.0, 2.0, 2.0]), "n": 3}
    shares, pooled = ev.surcharge_curve(c, [0.0, 5.0, 10.0, 20.0])
    assert shares == sorted(shares, reverse=True) and pooled == sorted(pooled, reverse=True)


def test_to_markdown_has_header_separator_and_rows():
    md = ev.to_markdown([{"a": 1, "b": "x"}, {"a": 2, "b": "y"}])
    assert md == "| a | b |\n|---|---|\n| 1 | x |\n| 2 | y |"


# ---------------------------------------------------------------------------------------------------------------- Zufallsmengen und Ansichten
def test_batch_returns_one_row_per_seed_and_is_reproducible():
    b1 = ev.batch("Quadrat", 4, [1, 2, 3])
    b2 = ev.batch("Quadrat", 4, [1, 2, 3])
    assert len(b1["v"]) == 3 and all(np.array_equal(b1[k], b2[k]) for k in b1)
    assert (b1["hv"] >= b1["v"] - 1e-9).all() and (b1["v"] <= 1 + 1e-12).all()
    assert ev.batch("Quadrat", 4, [], with_heuristic=False)["v"].size == 0


def test_triangle_view_matches_the_closed_form_over_the_whole_range():
    for theta in range(60, 171, 5):
        tv = ev.triangle_view(theta)
        assert tv["v"] == pytest.approx(ev.v_isosceles_closed_form(theta), abs=1e-12)
        assert (tv["point"] is not None) == (theta < 120)
        assert (max(tv["angles"]) < 120 - 1e-9) == (tv["point"] is not None)


def test_melzak_view_of_the_square_has_two_triangles_and_the_final_segment_of_the_tree_length(square):
    mv = ev.melzak_view(square)
    assert len(mv["triangles"]) == 2 and mv["length"] == pytest.approx(1 + math.sqrt(3))
    f0, f1 = mv["final"]
    assert math.dist(f0, f1) == pytest.approx(mv["length"], rel=1e-9)


def test_melzak_view_is_none_when_the_mst_is_optimal():
    assert ev.melzak_view(((0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0))) is None


def test_built_set_view_without_perturbation_gives_the_exact_hand_value():
    bv = ev.built_set_view("Kette n = 5", 0.0, 1, 1)
    assert bv["base_v"] == pytest.approx(SQ3_HALF, rel=1e-12) and bv["v_mean"] == pytest.approx(SQ3_HALF, rel=1e-12)
    bv = ev.built_set_view("Kette n = 5", 0.2, 1, 6)
    assert bv["n_sets"] == 6 and bv["v_mean"] > SQ3_HALF and bv["one"].n_steiner >= 1
