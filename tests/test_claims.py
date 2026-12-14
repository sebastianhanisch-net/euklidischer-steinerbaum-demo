"""Behauptungen der README und der App gegen die Messungen.

1. Jede im Text markierte Zahl (`<!--c:Name-->Wert<!--/c-->`) ist die gerechnete (tests/claims_values.py); jede erzeugte Tabelle der README (`<!--t:Name-->`)
   ist wörtlich die Tabelle aus `est_evaluation.TABLES`.
2. Die Aussagen selbst (Vorzeichen, Reihenfolgen, Schwellen) als Ungleichungen über den eingefrorenen Tabellen. Die Kriterien standen vorab im Kopf von
   tools/est_make_tables.py; wo eine Messung vom Kriterium abweicht (K4 bei n = 4), steht das in der README unter „Befunde und Korrekturen“.
3. Die eingefrorene Datei stimmt mit dem Code überein: Anfänge aller Zelltypen werden neu gerechnet und verglichen (alle: `python tools/est_make_tables.py --check`)."""

import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import est_algorithm as A
import est_constants as C
import est_evaluation as E
import est_scenario as S
from claims_values import values

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
sys.path.insert(0, str(ROOT / "tools"))


# ---------------------------------------------------------------- 1. README gegen Messung
def test_every_marked_number_in_the_readme_is_the_measured_one():
    marks = re.findall(r"<!--c:([a-z0-9_]+)-->(.*?)<!--/c-->", README)
    assert len(marks) >= 60
    vals = values()
    for name, text in marks:
        assert name in vals, f"Zahl {name} hat keine Messung in tests/claims_values.py"
        assert text == vals[name], f"{name}: README {text!r}, Messung {vals[name]!r}"


def test_every_measured_claim_is_used_in_the_readme():
    used = {name for name, _ in re.findall(r"<!--c:([a-z0-9_]+)-->(.*?)<!--/c-->", README)}
    unused = set(values()) - used
    assert not unused, f"in claims_values.py, aber nicht in der README: {sorted(unused)}"


@pytest.mark.parametrize("name", list(E.TABLES))
def test_readme_tables_are_the_generated_tables(name):
    m = re.search(rf"<!--t:{name}-->\n(.*?)\n<!--/t-->", README, flags=re.S)
    assert m, f"Tabelle {name} fehlt in der README"
    assert m.group(1) == E.to_markdown(E.TABLES[name]())


def test_the_app_shows_the_same_tables_and_names_the_method():
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    for fn in ("rows_random", "rows_heuristic", "rows_large", "rows_chain_eps", "rows_surcharge_break_even"):
        assert f"E.{fn}()" in app, fn
    assert 'HEUR_LABEL = "MST plus Dreiereinfügung plus Politur"' in app and "MST plus Dreiereinfügung plus Politur" in README


def test_readme_statements_that_are_not_marked_numbers():
    assert C.DEFAULT_SEED == 35 and C.DEFAULT_N == 5 and C.DEFAULT_MENGE == "Quadrat"
    assert "Zufalls-Seed 35" in README and "(Quadrat, n = 5, Zufalls-Seed 35)" in README
    assert C.SAVING_EPS == 1e-9 and "V < 1 − 10⁻⁹" in README
    assert (C.TABLE_SEED_BASE, S.table_seed(3, 7)) == (600000, 600000 + 30000 + 7) and "600000 + 10000 · z + i" in README
    assert C.STREIFEN_BREITE == 5.0 and (C.N_MIN, C.N_MAX) == (4, 8)
    assert E.frozen_cell("Quadrat", 8)["v"].size == 100 and "<!--c:h_n8_nonopt-->28<!--/c--> von 100" in README


def test_the_readme_names_every_preset_seed_it_mentions():
    assert C.PRESETS["Heuristik verfehlt das Optimum"] == {"n": 5, "seed": 67} and C.PRESETS["Zufallsmenge ohne Ersparnis"] == {"n": 4, "seed": 34}


# ---------------------------------------------------------------- 2. Aussagen
Q = {n: E.frozen_cell("Quadrat", n) for n in range(4, 9)}
ST = {n: E.frozen_cell("Streifen 5:1", n) for n in range(4, 9)}


def test_sample_sizes_are_the_planned_ones():
    for (menge, n), N in C.CELLS_RANDOM.items():
        c = E.frozen_cell(menge, n)
        assert len(c["v"]) == len(c["k"]) == len(c["mst"]) == len(c["hv"]) == N
    assert all(len(E.frozen_large(n)["hv"]) == N for n, N in C.CELLS_LARGE.items())
    assert all(len(E.frozen_chain(e)) == C.CHAIN_PERTURB_N for e in C.EPS_GRID)


def test_random_sets_save_little_and_never_reach_the_13_4_percent_of_the_triangle():
    for n, c in Q.items():
        assert c["v"].min() > math.sqrt(3) / 2 and c["v"].min() > 0.85, n
        assert (c["v"] <= 1 + 1e-12).all() and (c["v"] >= 1 / 1.2134).all()
    for n in range(4, 8):
        assert 0.965 <= Q[n]["v"].mean() <= 0.980, n


def test_strip_saves_less_than_the_square_for_every_n_by_more_than_two_standard_errors():
    for n in range(4, 9):
        a, b = E.sample_stats(Q[n]), E.sample_stats(ST[n])
        assert b["v_mean"] > a["v_mean"] and b["v_mean"] - a["v_mean"] > 2 * math.hypot(a["v_se"], b["v_se"]), n
        assert b["share_saving"] < a["share_saving"] or n == 8


def test_share_with_saving_rises_with_n_in_the_square_up_to_seven():
    shares = [E.sample_stats(Q[n])["share_saving"] for n in range(4, 8)]
    assert shares == sorted(shares) and shares[0] < 0.9 and all(s > 0.95 for s in shares[1:])


def test_heuristic_never_beats_the_exact_tree_and_is_never_worse_than_the_mst():
    for cells in (Q, ST):
        for c in cells.values():
            assert (c["hv"] >= c["v"] - 1e-9).all() and (c["hv"] <= 1 + 1e-9).all()
    for n, N in C.CELLS_LARGE.items():
        assert (E.frozen_large(n)["hv"] <= 1 + 1e-9).all()


def test_heuristic_is_often_but_not_always_optimal_in_the_square():
    for n in range(4, 8):
        s = E.sample_stats(Q[n])
        share_non_opt = 1 - s["heur_optimal"] / s["N"]
        assert 0.03 < share_non_opt < 0.25, n
        assert s["heur_gap_max"] > 5.0, n
    shares = [1 - E.sample_stats(Q[n])["heur_optimal"] / E.sample_stats(Q[n])["N"] for n in range(4, 8)]
    assert shares == sorted(shares)


def test_criterion_k4_is_missed_only_at_n4_and_the_readme_says_so():
    import est_make_tables as M

    res = {name: ok for name, ok, _ in M.criteria(E.tables())}
    assert res.pop("K4") is False and all(res.values()), res
    assert 1 - E.sample_stats(Q[4])["heur_optimal"] / 3000 < 0.05 <= min(1 - E.sample_stats(Q[n])["heur_optimal"] / E.sample_stats(Q[n])["N"] for n in (5, 6, 7))
    assert "Kriterium K4" in README and "knapp unter dem Kriterium" in README


def test_large_sets_save_in_the_range_given_and_the_chain_loses_its_saving_with_the_perturbation():
    big = [100 * (1 - float(E.frozen_large(n)["hv"].mean())) for n in C.CELLS_LARGE]
    assert all(2.0 <= b <= 4.5 for b in big)
    means = [float(E.frozen_chain(e).mean()) for e in C.EPS_GRID]
    assert means[0] == pytest.approx(math.sqrt(3) / 2, abs=1e-9) and means == sorted(means) and means[-1] > 0.95
    assert abs(means[-1] - E.sample_stats(Q[5])["v_mean"]) < 0.01                  # ε = 1: so viel Ersparnis wie im Zufall


def test_surcharge_threshold_is_lower_in_the_strip_and_the_8_percent_preset_lies_above_every_square_threshold():
    for n in range(4, 8):
        rq, rs = E.saving_per_steiner_point(Q[n]), E.saving_per_steiner_point(ST[n])
        assert 0.06 <= rq <= 0.09 and rs < rq, n
        assert 0.08 > rq
    e = E.surcharge_effect(Q[5], 8.0)
    assert e["pooled_saving_pct"] < 0 < e["share_pays"] < 1
    assert E.surcharge_effect(Q[5], 0.0)["share_pays"] == E.sample_stats(Q[5])["share_saving"]


def test_chung_graham_bound_and_the_hand_values():
    assert 1 / 1.2134 == pytest.approx(0.82414, abs=1e-5) and 100 * (1 - 1 / 1.2134) == pytest.approx(17.586, abs=1e-3)
    assert 100 * (1 - math.sqrt(3) / 2) == pytest.approx(13.397, abs=1e-3)
    assert E.v_rectangle_closed_form(1.0) == pytest.approx(0.9106836, abs=1e-7) and math.sqrt(7) / 3 == pytest.approx(0.8819171, abs=1e-7)


# ---------------------------------------------------------------- 3. eingefroren = Code
def test_frozen_cells_equal_a_fresh_computation_for_the_first_sets_of_every_kind():
    import est_make_tables as M

    raw = E.tables()
    checked = 0
    for ci, ((menge, n), N) in enumerate(C.CELLS_RANDOM.items()):
        if (menge, n) not in (("Quadrat", 4), ("Quadrat", 6), ("Quadrat", 8), ("Streifen 5:1", 5), ("Streifen 5:1", 8)):
            continue
        cell = raw["random"][f"{menge}|{n}"]
        seeds = [S.table_seed(ci, i) for i in range(6)]
        assert cell["seed0"] == seeds[0]
        b = E.batch(menge, n, seeds)
        for key, tol in (("v", M.TOL_V), ("k", 0), ("mst", M.TOL_MST), ("hv", M.TOL_V)):
            assert np.max(np.abs(b[key] - np.array(cell[key][:6]))) <= tol, (menge, n, key)
        checked += 1
    assert checked == 5
    for li, (n, N) in enumerate(C.CELLS_LARGE.items()):
        fresh = M.compute_large(n, 3, 100 + li)
        assert np.max(np.abs(np.array(fresh["hv"]) - np.array(raw["large"][str(n)]["hv"][:3]))) <= M.TOL_V
        assert fresh["k"] == raw["large"][str(n)]["k"][:3]
    for ei, eps in enumerate(C.EPS_GRID):
        fresh = M.compute_chain(ei, eps, 4)
        assert np.max(np.abs(np.array(fresh["v"]) - np.array(raw["chain_eps"][str(eps)]["v"][:4]))) <= M.TOL_V
    assert set(raw["random"]) == {f"{m}|{n}" for (m, n) in C.CELLS_RANDOM}


def test_check_mode_detects_a_changed_table(monkeypatch):
    """Eingebauter Fehler: wird ein Wert der Datei verändert, meldet `check` eine Abweichung (hier an einer sehr kleinen Zelle, ohne die ganze Neurechnung)."""
    import est_make_tables as M

    monkeypatch.setattr(C, "CELLS_RANDOM", {("Quadrat", 4): 4})
    monkeypatch.setattr(C, "CELLS_LARGE", {10: 2})
    monkeypatch.setattr(C, "EPS_GRID", (0.0, 0.5))
    monkeypatch.setattr(C, "CHAIN_PERTURB_N", 3)
    data = M.compute_all(log=lambda *_: None)
    assert M.check(data, log=lambda *_: None) == (8, 0)              # 4 Felder der Zufallszelle, 2 der großen Zelle, 2 Störungen der Kette
    data["random"]["Quadrat|4"]["v"][0] += 1e-3
    assert M.check(data, log=lambda *_: None) == (8, 1)


# ---------------------------------------------------------------- 4. Rechenzeiten
def test_documented_solve_times_are_not_exceeded_by_more_than_a_factor_of_six():
    A.program(8)
    for n in (4, 5, 6, 7, 8):
        reps = {4: 40, 5: 40, 6: 20, 7: 6, 8: 1}[n]
        sets = [S.random_points("Quadrat", n, 900 + i) for i in range(reps)]
        t0 = time.perf_counter()
        for p in sets:
            A.exact_tree(p)
        per_set_ms = 1000 * (time.perf_counter() - t0) / reps
        assert per_set_ms < 6 * C.SOLVE_MS[n], (n, per_set_ms)
    t0 = time.perf_counter()
    A.heuristic_tree(S.random_points("Quadrat", 40, 123))
    assert 1000 * (time.perf_counter() - t0) < 6 * C.HEUR_MS[40]
