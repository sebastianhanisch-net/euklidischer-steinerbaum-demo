"""Erzeuger der eingefrorenen Stichproben `est_tables.json` (und ihre Nachprüfung mit `--check`).

Aufruf (im Demo-Ordner, Test-venv, OMP_NUM_THREADS=1):
    python tools/est_make_tables.py            # rechnet alle Stichproben und schreibt est_tables.json (rund 2 Minuten)
    python tools/est_make_tables.py --check    # rechnet alles neu und vergleicht mit der Datei (Band, kein Bitvergleich); Ausgabe: GESAMT: <n> Prüfungen, <m> Fehler

Inhalt: je Zelle (Menge, n) von N Zufallsmengen (Zufalls-Seed = TABLE_SEED_BASE + 10000 · Zellnummer + i) für den exakten Baum V = Steiner ÷ MST, die Zahl der Steinerpunkte, die
MST-Länge und V der Heuristik; für n = 10, 20, 40 nur die Heuristik (Quadrat); für die Kette n = 5 die Störreihe ε.

ENTSCHEIDUNGSKRITERIEN, VOR DEM ERSTEN LAUF FESTGELEGT (2026-12-14; die Zahlen des Plans waren Erwartungen, nicht Maßstab):
  K1  Mittel von V im Quadrat liegt für jedes n = 4 bis 7 zwischen 0,965 und 0,980 (Ersparnis 2 bis 3,5 %).
  K2  In keiner Zufallsmenge des Quadrats (n = 4 bis 8) ist V <= √3/2 = 0,8660254; das Stichprobenminimum liegt über 0,85.
  K3  Anteil der Mengen mit echter Ersparnis (V < 1 − 1e-9) im Quadrat: für n = 4 mindestens 0,80, für n >= 5 mindestens 0,90; im Streifen ist das Mittel von V
      für jedes n größer als im Quadrat (Streifen schlechter für den Steinerbaum).
  K4  Die Heuristik ist im Quadrat in jeder Zelle n = 4 bis 7 in 5 bis 25 % der Mengen nicht optimal (V_Heuristik > V_exakt · (1 + 1e-7)).
  K5  Große Mengen (n = 10, 20, 40, Quadrat): die mittlere Ersparnis der Heuristik, eine Untergrenze der wahren, liegt zwischen 2 und 4,5 %.
  K6  Kette n = 5 mit Störung: Mittel V bei ε = 0 gleich √3/2 (exakt), bei ε = 0,05 höchstens 0,895, bei ε = 1,0 über 0,95; Mittel von V steigt mit ε
      (jeder Schritt der Reihe mindestens −2 Standardfehler gegenüber dem Vorgänger).
  K7  Ersparnis je Steinerpunkt (gepoolt, in Prozent der mittleren MST-Kante) liegt im Quadrat für n = 4 bis 7 zwischen 6 und 9 %; im Streifen ist sie je n kleiner als im Quadrat.
Wo eine Messung ein Kriterium verfehlt, steht das mit der Zahl in der README unter „Befunde und Korrekturen“, die Botschaft wird geändert, nicht die Messung.

HEURISTIK (Spezifikation, vor dem Lauf festgelegt; Umsetzung: est_algorithm.heuristic_tree): MST; Züge „Dreiereinfügung“ mit dem größten Gewinn solange Gewinn > 1e-9 · MST,
höchstens 6n Züge; Politur der Steinerpunkte durch Weiszfeld-Schritte (Gauß-Seidel), Abbruch bei Bewegung < 1e-14 · MST oder nach 3000 Durchläufen. „Optimal“ heißt
V_Heuristik <= V_exakt · (1 + 1e-7)."""

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

import est_algorithm as A  # noqa: E402
import est_constants as C  # noqa: E402
import est_evaluation as E  # noqa: E402
import est_scenario as S  # noqa: E402

PATH = ROOT / "est_tables.json"
TOL_V = 1e-8        # Band beim Nachrechnen (Rundung der gespeicherten Werte auf 9 Stellen, Plattformunterschiede der letzten Stellen)
TOL_MST = 1e-7


def _round_list(x, d):
    return [round(float(v), d) for v in x]


def compute_random_cell(menge: str, n: int, N: int, cell_index: int) -> dict:
    seeds = [S.table_seed(cell_index, i) for i in range(N)]
    b = E.batch(menge, n, seeds, with_heuristic=True)
    return {"seed0": seeds[0], "N": N, "v": _round_list(b["v"], 9), "k": [int(x) for x in b["k"]], "mst": _round_list(b["mst"], 8), "hv": _round_list(b["hv"], 9)}


def compute_large(n: int, N: int, cell_index: int) -> dict:
    hv, ks = [], []
    for i in range(N):
        pts = S.random_points("Quadrat", n, S.table_seed(cell_index, i))
        m, _ = A.mst(pts)
        h = A.heuristic_tree(pts)
        hv.append(h.length / m)
        ks.append(h.n_steiner)
    return {"seed0": S.table_seed(cell_index, 0), "N": N, "hv": _round_list(hv, 9), "k": ks}


def chain_eps_seed(eps_index: int, i: int) -> int:
    return C.TABLE_SEED_BASE + 500000 + 10000 * eps_index + i


def compute_chain(eps_index: int, eps: float, N: int) -> dict:
    base = S.zigzag_chain(5)
    vs = []
    for i in range(N):
        pts = S.perturb(base, eps, chain_eps_seed(eps_index, i))
        m, _ = A.mst(pts)
        vs.append(A.exact_tree(pts).length / m)
    return {"seed0": chain_eps_seed(eps_index, 0), "N": N, "v": _round_list(vs, 9)}


def compute_all(log=print) -> dict:
    out = {"meta": {"seed_base": C.TABLE_SEED_BASE, "tool": "tools/est_make_tables.py"}, "random": {}, "large": {}, "chain_eps": {}}
    for ci, ((menge, n), N) in enumerate(C.CELLS_RANDOM.items()):
        out["random"][f"{menge}|{n}"] = compute_random_cell(menge, n, N, ci)
        log(f"Zelle {menge} n={n} N={N} fertig")
    for li, (n, N) in enumerate(C.CELLS_LARGE.items()):
        out["large"][str(n)] = compute_large(n, N, 100 + li)
        log(f"groß n={n} N={N} fertig")
    for ei, eps in enumerate(C.EPS_GRID):
        out["chain_eps"][str(eps)] = compute_chain(ei, eps, C.CHAIN_PERTURB_N)
        log(f"Kette eps={eps} fertig")
    return out


def criteria(data: dict) -> list:
    """Wertet K1 bis K7 aus: Liste von (Name, bestanden, Text)."""
    res = []
    q = {n: data["random"][f"Quadrat|{n}"] for n in range(4, 9)}
    s = {n: data["random"][f"Streifen 5:1|{n}"] for n in range(4, 9)}
    means = {n: float(np.mean(q[n]["v"])) for n in q}
    res.append(("K1", all(0.965 <= means[n] <= 0.980 for n in range(4, 8)), "Mittel V Quadrat n=4..7: " + ", ".join(f"{means[n]:.4f}" for n in range(4, 8))))
    vmin = {n: float(np.min(q[n]["v"])) for n in q}
    res.append(("K2", all(vmin[n] > C.SQ3 / 2 for n in q) and min(vmin.values()) > 0.85, "Minimum V Quadrat n=4..8: " + ", ".join(f"{vmin[n]:.4f}" for n in q)))
    share = {n: float((np.array(q[n]["v"]) < 1 - C.SAVING_EPS).mean()) for n in q}
    k3a = share[4] >= 0.80 and all(share[n] >= 0.90 for n in range(5, 9))
    k3b = all(float(np.mean(s[n]["v"])) > means[n] for n in range(4, 8))
    res.append(("K3", k3a and k3b, "Anteil mit Ersparnis Quadrat: " + ", ".join(f"{share[n]:.3f}" for n in q) + "; Streifen-Mittel größer: " + str(k3b)))
    nonopt = {}
    for n in range(4, 8):
        v, hv = np.array(q[n]["v"]), np.array(q[n]["hv"])
        nonopt[n] = float((hv > v * (1 + 1e-7)).mean())
    res.append(("K4", all(0.05 <= nonopt[n] <= 0.25 for n in nonopt), "Anteil Heuristik nicht optimal Quadrat n=4..7: " + ", ".join(f"{nonopt[n]:.3f}" for n in nonopt)))
    big = {n: 100 * (1 - float(np.mean(data["large"][str(n)]["hv"]))) for n in C.CELLS_LARGE}
    res.append(("K5", all(2.0 <= big[n] <= 4.5 for n in big), "Ersparnis Heuristik n=10,20,40: " + ", ".join(f"{big[n]:.2f} %" for n in big)))
    ch = {e: np.array(data["chain_eps"][str(e)]["v"]) for e in C.EPS_GRID}
    k6 = abs(float(ch[0.0].mean()) - C.SQ3 / 2) < 1e-9 and float(ch[0.05].mean()) <= 0.895 and float(ch[1.0].mean()) > 0.95
    grid = list(C.EPS_GRID)
    for a, b in zip(grid, grid[1:]):
        se = math.sqrt(ch[a].var(ddof=1) / len(ch[a]) + ch[b].var(ddof=1) / len(ch[b])) if a > 0 else 0.0
        k6 = k6 and float(ch[b].mean()) - float(ch[a].mean()) >= -2 * se
    res.append(("K6", k6, "Kette n=5, Mittel V je ε: " + ", ".join(f"{float(ch[e].mean()):.4f}" for e in grid)))
    r_q = {n: 100 * E.saving_per_steiner_point({**{k: np.array(q[n][k]) for k in ("v", "k", "mst")}, "n": n}) for n in range(4, 8)}
    r_s = {n: 100 * E.saving_per_steiner_point({**{k: np.array(s[n][k]) for k in ("v", "k", "mst")}, "n": n}) for n in range(4, 8)}
    k7 = all(6.0 <= r_q[n] <= 9.0 for n in r_q) and all(r_s[n] < r_q[n] for n in r_q)
    res.append(("K7", k7, "Ersparnis je Steinerpunkt Quadrat: " + ", ".join(f"{r_q[n]:.2f}" for n in r_q) + "; Streifen: " + ", ".join(f"{r_s[n]:.2f}" for n in r_s)))
    return res


def check(data: dict, log=print) -> tuple:
    """Rechnet alles neu und vergleicht im Band; gibt (Prüfungen, Fehler) zurück."""
    fresh = compute_all(log=lambda *_: None)
    n_checks = n_err = 0

    def cmp(name, a, b, tol):
        nonlocal n_checks, n_err
        n_checks += 1
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        if a.shape != b.shape or (a.size and float(np.max(np.abs(a - b))) > tol):
            n_err += 1
            log(f"ABWEICHUNG {name}: größter Abstand {float(np.max(np.abs(a - b))) if a.shape == b.shape and a.size else 'Form'}")

    for key, cell in fresh["random"].items():
        old = data["random"][key]
        for f, tol in (("v", TOL_V), ("k", 0), ("mst", TOL_MST), ("hv", TOL_V)):
            cmp(f"random {key} {f}", old[f], cell[f], tol)
    for key, cell in fresh["large"].items():
        for f, tol in (("hv", TOL_V), ("k", 0)):
            cmp(f"large {key} {f}", data["large"][key][f], cell[f], tol)
    for key, cell in fresh["chain_eps"].items():
        cmp(f"chain {key}", data["chain_eps"][key]["v"], cell["v"], TOL_V)
    return n_checks, n_err


def main(argv) -> int:
    if "--check" in argv:
        data = json.loads(PATH.read_text(encoding="utf-8"))
        n, e = check(data)
        print(f"GESAMT: {n} Prüfungen, {e} Fehler")
        return 1 if e else 0
    data = compute_all()
    PATH.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False) + "\n", encoding="utf-8")
    for name, ok, text in criteria(data):
        print(f"{name} {'erfüllt' if ok else 'VERFEHLT'}: {text}")
    print(f"geschrieben: {PATH} ({PATH.stat().st_size} Bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
