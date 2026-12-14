"""Alle Zahlen, die die README im Text nennt (außerhalb der erzeugten Tabellen), als Zeichenketten aus den Messungen.

`values()` rechnet jede Zahl aus den eingefrorenen Tabellen (`est_tables.json`, erzeugt von tools/est_make_tables.py) oder live aus Handwerten.
README und App verwenden dieselben Formatierer (`est_evaluation.num`, `pct`). `tests/test_claims.py` prüft, dass jede in der README markierte Zahl
(`<!--c:Name-->Wert<!--/c-->`) genau diesem Wert entspricht und dass jeder Name hier vorkommt."""

import math

import numpy as np

import est_algorithm as A
import est_constants as C
import est_evaluation as E
import est_scenario as S
from est_evaluation import num

N = lambda x, d=1: num(x, d)  # noqa: E731


def _cells(menge, ns=range(4, 9)):
    return {n: E.frozen_cell(menge, n) for n in ns}


def values() -> dict:
    v: dict = {}
    q, s = _cells("Quadrat"), _cells("Streifen 5:1")
    qs = {n: E.sample_stats(c) for n, c in q.items()}
    ss = {n: E.sample_stats(c) for n, c in s.items()}

    v["q_total"] = str(sum(st["N"] for st in qs.values()))
    v["s_total"] = str(sum(st["N"] for st in ss.values()))
    v["q_cells_n"] = " / ".join(str(qs[n]["N"]) for n in range(4, 9))
    v["q_min_v"] = N(min(st["v_min"] for st in qs.values()), 4)
    v["q_max_saving"] = N(100 * (1 - min(st["v_min"] for st in qs.values())))
    v["q_saving_lo"] = N(min(qs[n]["saving_mean_pct"] for n in range(4, 8)))
    v["q_saving_hi"] = N(max(qs[n]["saving_mean_pct"] for n in range(4, 8)))
    v["q4_share"] = N(qs[4]["share_saving"], 3)
    v["q4_zero_pct"] = N(100 * (1 - qs[4]["share_saving"]), 0)
    v["q58_share_lo"] = N(min(qs[n]["share_saving"] for n in range(5, 9)), 3)
    v["q_k_lo"] = N(min(qs[n]["k_mean"] for n in range(4, 9)), 2)
    v["q_k_hi"] = N(max(qs[n]["k_mean"] for n in range(4, 9)), 2)
    v["s_saving_lo"] = N(min(ss[n]["saving_mean_pct"] for n in range(4, 8)))
    v["s_saving_hi"] = N(max(ss[n]["saving_mean_pct"] for n in range(4, 8)))
    v["s_min_v"] = N(min(st["v_min"] for st in ss.values()), 4)

    nonopt = {n: 100 * (qs[n]["N"] - qs[n]["heur_optimal"]) / qs[n]["N"] for n in range(4, 8)}
    v["h_nonopt_lo"] = N(min(nonopt.values()))
    v["h_nonopt_hi"] = N(max(nonopt.values()))
    v["h_gap_max"] = N(max(qs[n]["heur_gap_max"] for n in range(4, 8)))
    v["h_gap_mean_lo"] = N(min(qs[n]["heur_gap_mean"] for n in range(4, 8)), 2)
    v["h_gap_mean_hi"] = N(max(qs[n]["heur_gap_mean"] for n in range(4, 8)), 2)
    v["h_n4_nonopt"] = N(nonopt[4])
    v["h4_gap_max"] = N(qs[4]["heur_gap_max"])
    v["q4_mean"] = N(qs[4]["v_mean"], 4)
    v["h_n8_nonopt"] = N(100 * (qs[8]["N"] - qs[8]["heur_optimal"]) / qs[8]["N"], 0)

    big = {n: E.frozen_large(n) for n in C.CELLS_LARGE}
    v["big_n"] = " / ".join(str(len(big[n]["hv"])) for n in C.CELLS_LARGE)
    v["big_lo"] = N(min(100 * (1 - float(np.mean(c["hv"]))) for c in big.values()))
    v["big_hi"] = N(max(100 * (1 - float(np.mean(c["hv"]))) for c in big.values()))
    v["big_n40_k"] = N(float(np.mean(big[40]["k"])), 1)

    r_q = {n: 100 * E.saving_per_steiner_point(q[n]) for n in range(4, 8)}
    r_s = {n: 100 * E.saving_per_steiner_point(s[n]) for n in range(4, 8)}
    v["be_q_lo"] = N(min(r_q.values()))
    v["be_q_hi"] = N(max(r_q.values()))
    v["be_s_lo"] = N(min(r_s.values()))
    v["be_s_hi"] = N(max(r_s.values()))
    e8 = E.surcharge_effect(q[5], 8.0)
    v["z8_share_n5"] = N(100 * e8["share_pays"], 0)
    v["z8_pooled_n5"] = N(e8["pooled_saving_pct"])
    e0 = E.surcharge_effect(q[5], 0.0)
    v["z0_pooled_n5"] = N(e0["pooled_saving_pct"])

    ch = {eps: E.frozen_chain(eps) for eps in C.EPS_GRID}
    v["chain_n"] = str(len(ch[0.0]))
    for eps, key in ((0.05, "005"), (0.2, "02"), (1.0, "10")):
        v[f"chain_sav_{key}"] = N(100 * (1 - float(ch[eps].mean())))
    v["chain_sav_001"] = N(100 * (1 - float(ch[0.01].mean())), 2)

    # Handwerte und geschlossene Formen
    v["v_equi"] = N(math.sqrt(3) / 2, 4)
    v["sav_equi"] = N(100 * (1 - math.sqrt(3) / 2))
    v["v_quad"] = N(E.v_rectangle_closed_form(1.0), 4)
    v["sav_quad"] = N(100 * (1 - E.v_rectangle_closed_form(1.0)))
    v["v_rhomb"] = N(math.sqrt(7) / 3, 4)
    v["sav_rhomb"] = N(100 * (1 - math.sqrt(7) / 3))
    v["v_rect5"] = N(E.v_rectangle_closed_form(5.0), 4)
    v["sav_rect5"] = N(100 * (1 - E.v_rectangle_closed_form(5.0)))
    v["v_90"] = N(E.v_isosceles_closed_form(90), 4)
    v["sav_90"] = N(100 * (1 - E.v_isosceles_closed_form(90)))
    chain6 = S.zigzag_chain(6)
    v["v_chain6"] = N(A.exact_tree(chain6).length / A.mst(chain6)[0], 4)
    sm = S.fixed_set("Suchmenge n = 5")
    v["v_suchmenge"] = N(A.exact_tree(sm).length / A.mst(sm)[0], 4)
    v["cg_v"] = N(1 / 1.2134, 3)
    v["cg_sav"] = N(100 * (1 - 1 / 1.2134))
    v["topo_4_8"] = " / ".join(str(len(A.program(k))) for k in range(4, 9))

    # Rechenzeiten (Konstanten der App, Messung 2026-12-14; test_claims prüft, dass die Rechnung sie nicht um mehr als das Sechsfache übersteigt)
    for n in range(4, 8):
        v[f"t{n}_ms"] = N(C.SOLVE_MS[n], 1)
    v["t8_s"] = N(C.SOLVE_MS[8] / 1000, 2)
    for n in (10, 20, 40):
        v[f"h{n}_ms"] = N(C.HEUR_MS[n], 0)
    v["live8_s"] = N(C.LIVE_SECONDS[8], 1)
    v["live_sets"] = " / ".join(str(C.LIVE_SETS[n]) for n in range(4, 9))

    # Standardfall der App
    a = E.analyse_set(C.DEFAULT_MENGE, C.DEFAULT_N, C.DEFAULT_SEED)
    v["std_v"] = N(a.v, 4)
    v["std_saving"] = N(a.saving_pct)
    v["std_k"] = str(a.n_steiner)
    p0 = C.PRESETS["Zufallsmenge ohne Ersparnis"]
    v["p0_seed"] = str(p0["seed"])
    p1 = C.PRESETS["Heuristik verfehlt das Optimum"]
    ah = E.analyse_set(C.DEFAULT_MENGE, p1["n"], p1["seed"])
    v["p1_gap"] = N(ah.heur_gap_pct)
    v["p1_seed"] = str(p1["seed"])
    return v
