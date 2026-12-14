"""Kennzahlen, Messreihen, eingefrorene Tabellen und Verdikte (reine Funktionen).

Verdikte sind reine Funktionen `verdict_*(...) -> (Art, Text)`: die App ruft `getattr(st, Art)(Text)`, `tests/test_verdicts.py` prüft Schwellen und jede Zahl im Text an
handgesetzten Werten. Gerechnet wird in `est_algorithm`; die eingefrorenen Stichproben (`est_tables.json`) erzeugt `tools/est_make_tables.py` (mit `--check`)."""

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

import est_algorithm as A
import est_constants as C
import est_scenario as S

TABLES_PATH = Path(__file__).with_name("est_tables.json")
SQ3_HALF = C.SQ3 / 2          # 0,8660254: V des gleichseitigen Dreiecks
MAX_SAVING_GILBERT = 100 * (1 - SQ3_HALF)   # 13,397 %
CHUNG_GRAHAM_RATIO = 1.2134   # MST / Steiner höchstens (Chung und Graham 1985, Lesestufe K), also V >= 1 / 1,2134


def num(x: float, d: int = 1) -> str:
    """Zahl mit Dezimalkomma."""
    return f"{x:.{d}f}".replace(".", ",")


def pct(x: float, d: int = 1) -> str:
    """Prozentzahl (x schon in Prozent) mit Dezimalkomma und Leerzeichen vor dem Zeichen."""
    return f"{num(x, d)} %"


@dataclass(frozen=True)
class Settings:
    n: int = C.DEFAULT_N
    menge: str = C.DEFAULT_MENGE
    seed: int = C.DEFAULT_SEED
    theta: int = C.DEFAULT_THETA
    t: float = C.DEFAULT_T
    phi: int = C.DEFAULT_PHI
    fall: str = C.DEFAULT_FALL
    eps: float = C.DEFAULT_EPS
    zuschlag: float = C.DEFAULT_ZUSCHLAG


# ---------------------------------------------------------------------------------------------------------------- eine Menge
@dataclass(frozen=True)
class SetAnalysis:
    points: tuple
    mst_length: float
    mst_edges: tuple
    exact: A.Tree
    heur: A.Tree

    @property
    def length(self) -> float:
        return self.exact.length

    @property
    def v(self) -> float:
        return ratio(self.length, self.mst_length)

    @property
    def saving_pct(self) -> float:
        return 100.0 * (1.0 - self.v)

    @property
    def n_steiner(self) -> int:
        return self.exact.n_steiner

    @property
    def heur_gap_pct(self) -> float:
        """(Heuristik − exakt) ÷ exakt in Prozent: Zähler und Nenner in Metern, Bezug ist der exakte Baum."""
        return 100.0 * (self.heur.length - self.length) / self.length if self.length > 0 else 0.0

    @property
    def heur_optimal(self) -> bool:
        return self.heur.length <= self.length * (1 + 1e-7)


def ratio(steiner_length: float, mst_length: float) -> float:
    """V = Steinerbaum ÷ MST; bei MST-Länge 0 (alle Punkte gleich) gibt es nichts zu sparen: V = 1."""
    return 1.0 if mst_length <= 0 else steiner_length / mst_length


def analyse_points(points) -> SetAnalysis:
    pts = tuple((float(x), float(y)) for x, y in points)
    m, e = A.mst(pts)
    return SetAnalysis(pts, m, e, A.exact_tree(pts), A.heuristic_tree(pts))


def analyse_set(menge: str, n: int, seed: int) -> SetAnalysis:
    return analyse_points(S.random_points(menge, n, seed))


def set_stats(points, with_heuristic: bool = True) -> dict:
    """Kennzahlen einer Menge für Stichproben: V, Zahl der Steinerpunkte, MST-Länge und (optional) V der Heuristik."""
    pts = tuple((float(x), float(y)) for x, y in points)
    m, _ = A.mst(pts)
    tr = A.exact_tree(pts)
    out = {"v": ratio(tr.length, m), "k": tr.n_steiner, "mst": m}
    if with_heuristic:
        out["hv"] = ratio(A.heuristic_tree(pts).length, m)
    return out


def batch(menge: str, n: int, seeds, with_heuristic: bool = True) -> dict:
    """Stichprobe: je Zufalls-Seed eine Menge; Arrays v, k, mst (und hv)."""
    rows = [set_stats(S.random_points(menge, n, s), with_heuristic) for s in seeds]
    return {key: np.array([r[key] for r in rows]) for key in rows[0]} if rows else {"v": np.array([]), "k": np.array([]), "mst": np.array([])}


# ---------------------------------------------------------------------------------------------------------------- Kennzahlen einer Stichprobe
def sample_stats(c: dict) -> dict:
    """Kennzahlen einer Stichprobe (Dict mit Arrays v, k, mst, optional hv): Mittel von V mit Standardfehler, Stichprobenminimum, Anteil mit echter Ersparnis,
    mittlere Zahl der Steinerpunkte, Heuristik (Anteil optimal, mittlerer und größter Fehler in Prozent des exakten Baums)."""
    v = np.asarray(c["v"], dtype=float)
    N = len(v)
    out = {
        "N": N,
        "v_mean": float(v.mean()),
        "v_se": float(v.std(ddof=1) / math.sqrt(N)) if N > 1 else float("nan"),
        "v_min": float(v.min()),
        "share_saving": float((v < 1 - C.SAVING_EPS).mean()),
        "k_mean": float(np.mean(c["k"])),
        "saving_mean_pct": float(100 * (1 - v.mean())),
    }
    if "hv" in c:
        hv = np.asarray(c["hv"], dtype=float)
        gap = 100.0 * (hv - v) / v
        out["heur_optimal"] = int((hv <= v * (1 + 1e-7)).sum())
        out["heur_gap_mean"] = float(gap.mean())
        out["heur_gap_max"] = float(gap.max())
        out["heur_saving_mean_pct"] = float(100 * (1 - hv.mean()))
    return out


def saving_per_steiner_point(c: dict) -> float:
    """Ersparnis je Steinerpunkt in Einheiten der mittleren MST-Kantenlänge, gepoolt: (Σ Ersparnis) ÷ (Σ Zahl der Steinerpunkte · mittlere MST-Kante).

    Je Menge ist die mittlere MST-Kante MST ÷ (n − 1); die Ersparnis ist MST · (1 − V). Nachträglich gerechnet: die Steinerpunkte werden nicht neu optimiert."""
    v, k, mst = (np.asarray(c[x], dtype=float) for x in ("v", "k", "mst"))
    n = int(c["n"])
    edge = mst / (n - 1)
    denom = float((k * edge).sum())
    return float((mst * (1 - v)).sum() / denom) if denom > 0 else float("nan")


def surcharge_effect(c: dict, zuschlag_pct: float) -> dict:
    """Wirkung eines Zuschlags je Steinerpunkt (in Prozent der mittleren MST-Kantenlänge der Menge) auf eine Stichprobe, nachträglich gerechnet.

    Eine Menge lohnt sich noch, wenn Steinerbaum + Zuschlag · Zahl der Steinerpunkte kürzer ist als der MST (um mehr als SAVING_EPS · MST). Gepoolte Ersparnis nach
    Zuschlag: Σ (MST − Steinerbaum − Zuschlag) ÷ Σ MST über alle Mengen der Stichprobe, die Steinerpunkte bleiben, wo sie sind (keine Neuoptimierung, kein Weglassen)."""
    v, k, mst = (np.asarray(c[x], dtype=float) for x in ("v", "k", "mst"))
    n = int(c["n"])
    cost = zuschlag_pct / 100.0 * (mst / (n - 1)) * k
    net = mst * (1 - v) - cost
    return {
        "share_pays": float((net > C.SAVING_EPS * mst).mean()),
        "pooled_saving_pct": float(100 * net.sum() / mst.sum()),
        "break_even_pct": 100.0 * saving_per_steiner_point(c),
    }


# ---------------------------------------------------------------------------------------------------------------- eingefrorene Tabellen
@lru_cache(maxsize=1)
def _tables_raw() -> dict:
    return json.loads(TABLES_PATH.read_text(encoding="utf-8"))


def tables() -> dict:
    return _tables_raw()


def frozen_cell(menge: str, n: int) -> dict:
    """Eingefrorene Stichprobe einer Zelle (Menge, n) als Dict mit Arrays; `n` und `menge` stehen mit drin."""
    raw = tables()["random"][f"{menge}|{n}"]
    return {**{k: np.array(raw[k]) for k in ("v", "k", "mst", "hv")}, "n": n, "menge": menge}


def frozen_large(n: int) -> dict:
    raw = tables()["large"][str(n)]
    return {"hv": np.array(raw["hv"]), "k": np.array(raw["k"]), "n": n}


def frozen_chain(eps: float) -> np.ndarray:
    return np.array(tables()["chain_eps"][str(eps)]["v"])


def frozen_cells_quadrat() -> list:
    return [(n, frozen_cell("Quadrat", n)) for n in range(4, 8)]


def worst_heuristic_set(menge: str, n: int) -> tuple:
    """(Zufalls-Seed, Fehler in Prozent) der Menge der eingefrorenen Stichprobe, auf der die Heuristik am weitesten über dem kürzesten Baum liegt."""
    c = frozen_cell(menge, n)
    gap = 100.0 * (c["hv"] - c["v"]) / c["v"]
    i = int(np.argmax(gap))
    return int(tables()["random"][f"{menge}|{n}"]["seed0"]) + i, float(gap[i])


def chain_eps_points() -> list:
    """Punkte der eingefrorenen Störreihe der Kette n = 5: ε, Mittel von V, Standardfehler."""
    pts = []
    for eps in C.EPS_GRID:
        v = frozen_chain(eps)
        pts.append({"eps": eps, "mean": float(v.mean()), "se": float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else 0.0})
    return pts


def surcharge_curve(c: dict, zs) -> tuple:
    """Anteil der Mengen mit Ersparnis nach Zuschlag und gepoolte Ersparnis nach Zuschlag (Prozent) für eine Folge von Zuschlägen."""
    effects = [surcharge_effect(c, z) for z in zs]
    return [e["share_pays"] for e in effects], [e["pooled_saving_pct"] for e in effects]


# ---------------------------------------------------------------------------------------------------------------- Dreieck, Rechteck, Raute
def triangle_view(theta: float) -> dict:
    """Gleichschenkliges Dreieck mit Schenkel 1 und Spitzenwinkel θ (60 bis 170 Grad): MST = zwei Schenkel, Steinerbaum nach Simpson mit Winkelabfrage."""
    pts = S.isosceles(theta)
    m, medges = A.mst(pts)
    length, point = A.fermat_triple(*pts)
    angles = (A.angle_deg(pts[0], pts[1], pts[2]), A.angle_deg(pts[1], pts[0], pts[2]), A.angle_deg(pts[2], pts[0], pts[1]))
    return {"points": pts, "mst": m, "mst_edges": medges, "steiner": length, "point": point, "v": length / m, "angles": angles}


def v_isosceles_closed_form(theta: float) -> float:
    """V(θ) = sin(θ/2 + 30°) für 60° <= θ <= 120°, danach 1 (geschlossene Form, Schenkel 1)."""
    return 1.0 if theta >= 120 else math.sin(math.radians(theta / 2 + 30))


def v_rectangle_closed_form(t: float) -> float:
    """V = (t + √3) ÷ (t + 2) für das Rechteck mit den Seiten 1 und t >= 1 (Steiner = t + √3, MST = t + 2)."""
    return (t + C.SQ3) / (t + 2)


def melzak_view(points) -> dict | None:
    """Melzak-Schritte der kürzesten vollen Komponente auf vier Punkten: Liste der gleichseitigen Dreiecke (Eckpunkte und Spitze) und die Schlussstrecke.

    None, wenn es keine volle Komponente gibt, die kürzer ist als der MST (dann ist der MST schon der kürzeste Baum)."""
    pts = tuple((float(x), float(y)) for x, y in points)
    if len(pts) != 4:
        raise ValueError("vier Punkte")
    comps = A.full_components(pts, A.mst(pts)[0])
    if not comps:
        return None
    length, nodes, edges, steps, side = min(comps, key=lambda c: c[0])
    pos = A.apex_positions(pts, steps, side)
    tris = [(pos[int(a)], pos[int(b)], pos[4 + j]) for j, (a, b) in enumerate(steps)]
    return {"triangles": tris, "final": (pos[4 + len(steps) - 1], pos[3]), "length": length, "nodes": nodes, "edges": edges}


def shape_view(points) -> dict:
    """Ansicht für Rechteck und Raute: Zahlen des exakten Baums, Melzak-Schritte, MST."""
    a = analyse_points(points)
    return {"analysis": a, "melzak": melzak_view(points)}


# ---------------------------------------------------------------------------------------------------------------- gebaute Mengen
def built_set_view(fall: str, eps: float, seed: int, n_sets: int) -> dict:
    """Gebaute Menge mit Störung eps: eine gestörte Menge (Zufalls-Seed `seed`) und das Mittel von V über `n_sets` gestörte Mengen (Seeds seed .. seed + n_sets − 1)."""
    base = S.fixed_set(fall)
    one = analyse_points(S.perturb(base, eps, seed))
    vs = []
    for i in range(n_sets):
        pts = S.perturb(base, eps, seed + i)
        m, _ = A.mst(pts)
        vs.append(ratio(A.exact_tree(pts).length, m))
    arr = np.array(vs)
    base_v = ratio(A.exact_tree(base).length, A.mst(base)[0])
    return {
        "one": one, "base_v": base_v, "v_mean": float(arr.mean()),
        "v_se": float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else float("nan"), "n_sets": len(arr),
    }


# ---------------------------------------------------------------------------------------------------------------- Verdikte
def verdict_triangle(theta: float, v: float, has_point: bool) -> tuple:
    """Experiment Dreieck: ab 120° kein Steinerpunkt; bei 60° (gleichseitig) genau √3/2."""
    if not has_point:
        return "info", (
            f"Spitzenwinkel {theta:.0f}° (mindestens 120°): der MST, die zwei Schenkel, ist schon der kürzeste Baum, V = {num(v, 4)}, **kein Steinerpunkt**. "
            "Ein Steinerpunkt verkürzt drei Punkte nur, wenn **alle drei** Winkel des Dreiecks unter 120° liegen."
        )
    if abs(v - SQ3_HALF) < 1e-9:
        return "success", (
            f"Gleichseitiges Dreieck (alle Winkel 60°): V = {num(v, 4)}, der Steinerpunkt spart **{pct(100 * (1 - v))}**. "
            "Die 13,4 %, die man oft als allgemeine Ersparnis liest, gelten exakt für dieses Dreieck (bei drei Punkten nur dort; auch gebaute Mengen wie die Zickzack-Kette erreichen sie)."
        )
    return "info", (
        f"Spitzenwinkel {theta:.0f}°: V = {num(v, 4)}, der Steinerpunkt spart **{pct(100 * (1 - v))}**, weniger als die 13,4 % des gleichseitigen Dreiecks "
        "und umso weniger, je stumpfer der Winkel; ab 120° gar nichts."
    )


def verdict_rectangle(t: float, v: float, n_steiner: int) -> tuple:
    """Experiment Rechteck: Ersparnis (1 − V) mit zwei Steinerpunkten, kleiner mit wachsendem Seitenverhältnis."""
    saving = 100 * (1 - v)
    if abs(t - 1.0) < 1e-9:
        return "success", f"Quadrat: V = {num(v, 4)}, der Baum mit {n_steiner} Steinerpunkten spart **{pct(saving)}** gegenüber dem MST."
    return "info", (
        f"Rechteck 1 : {num(t, 1)}: V = {num(v, 4)} = (t + √3) ÷ (t + 2), der Baum mit {n_steiner} Steinerpunkten spart **{pct(saving)}**; "
        "je länger das Rechteck, desto weniger."
    )


def verdict_rhombus(phi: float, v: float, n_steiner: int) -> tuple:
    """Experiment Raute: bei 60° die Raute aus zwei gleichseitigen Dreiecken, bei 90° das Quadrat."""
    saving = 100 * (1 - v)
    if abs(phi - 60) < 1e-9:
        return "success", f"Raute mit 60°: V = {num(v, 4)} = √7 ÷ 3, {n_steiner} Steinerpunkte, Ersparnis **{pct(saving)}**: mehr als im Quadrat, weniger als im gleichseitigen Dreieck."
    if abs(phi - 90) < 1e-9:
        return "info", f"Raute mit 90° ist das Quadrat: V = {num(v, 4)}, Ersparnis **{pct(saving)}**."
    return "info", f"Raute mit {phi:.0f}°: V = {num(v, 4)}, Ersparnis **{pct(saving)}** mit {n_steiner} Steinerpunkten."


def verdict_set(a: SetAnalysis, cell: dict | None) -> tuple:
    """Kernfrage für die gewählte Zufallsmenge: Ersparnis dieser Menge, Mittel der eingefrorenen Stichprobe derselben Zelle, Abstand zu den 13,4 %."""
    if a.n_steiner == 0:
        head = "Auf dieser Menge hilft kein Steinerpunkt: der MST ist schon der kürzeste Baum (V = 1)."
    else:
        head = f"Diese Menge: V = {num(a.v, 4)}, der Steinerbaum spart **{pct(a.saving_pct)}** mit {a.n_steiner} Steinerpunkt{'en' if a.n_steiner != 1 else ''}."
    if cell is None:
        return "info", head
    s = sample_stats(cell)
    tail = (
        f" Im Mittel über {s['N']} feste Mengen derselben Art (n = {cell['n']}, {cell['menge']}) spart er {pct(s['saving_mean_pct'])} (Standardfehler {num(100 * s['v_se'], 2)} Prozentpunkte); "
        f"die größte Ersparnis dieser Stichprobe ist {pct(100 * (1 - s['v_min']))}, die 13,4 % des gleichseitigen Dreiecks erreicht keine Menge."
        if s["v_min"] > SQ3_HALF else
        f" Im Mittel über {s['N']} feste Mengen derselben Art spart er {pct(s['saving_mean_pct'])}; hier erreicht mindestens eine Menge die 13,4 %."
    )
    return "info", head + tail


def verdict_batch(live: dict, cell: dict | None, n: int, menge: str) -> tuple:
    """Experiment Zufallsmengen: die frisch gerechnete Stichprobe gegen die eingefrorene (Mittel, Anteil ohne Ersparnis)."""
    s = sample_stats(live)
    share0 = 100 * (1 - s["share_saving"])
    text = (
        f"Frisch gerechnet: {s['N']} Mengen mit n = {n} ({menge}). Mittel V = {num(s['v_mean'], 4)} (Standardfehler {num(s['v_se'], 4)}), im Mittel **{pct(s['saving_mean_pct'])}** Ersparnis; "
        f"in {num(share0, 0)} % der Mengen spart der Steinerbaum nichts, kleinstes V dieser Stichprobe {num(s['v_min'], 4)}."
    )
    if cell is not None:
        f = sample_stats(cell)
        text += f" Eingefrorene Stichprobe ({f['N']} Mengen): Mittel V = {num(f['v_mean'], 4)}, ohne Ersparnis in {num(100 * (1 - f['share_saving']), 0)} %."
    return "info", text


def verdict_expectation(cells: list) -> tuple:
    """Falle „13,4 % gilt immer“: größte Ersparnis über alle Zufallszellen gegen die 13,4 %; `cells` = Liste von (n, Menge-Dict)."""
    total = sum(len(c["v"]) for _, c in cells)
    vmin = min(float(np.min(c["v"])) for _, c in cells)
    mean_pct = [100 * (1 - float(np.mean(c["v"]))) for _, c in cells]
    if vmin <= SQ3_HALF + 1e-12:
        return "warning", f"In dieser Stichprobe erreicht mindestens eine Menge die 13,4 % (V = {num(vmin, 4)})."
    return "warning", (
        f"Die Erwartung „13,4 % Ersparnis“ trifft in der Stichprobe nicht zu: in keiner von {total} Mengen (n = 4 bis 7, Quadrat) erreicht der Steinerbaum sie; die größte Ersparnis der Stichprobe "
        f"ist {pct(100 * (1 - vmin))} (Stichprobenminimum V = {num(vmin, 4)}), die mittleren Ersparnisse liegen bei {num(min(mean_pct), 1)} bis {num(max(mean_pct), 1)} %."
    )


def verdict_heuristic(cells: list, label: str) -> tuple:
    """Falle „die Heuristik reicht“: Anteil der Mengen, in denen die Heuristik nicht optimal ist, und größter Fehler über die Zellen (n, Dict)."""
    stats = [(n, sample_stats(c)) for n, c in cells]
    shares = [100.0 * (s["N"] - s["heur_optimal"]) / s["N"] for _, s in stats]
    worst = max(s["heur_gap_max"] for _, s in stats)
    return "warning", (
        f"Die Heuristik „{label}“ verfehlt den kürzesten Baum in {num(min(shares), 0)} bis {num(max(shares), 0)} % der Mengen (n = 4 bis 7, Quadrat, je Zelle gezählt), "
        f"im Mittel um {num(min(s['heur_gap_mean'] for _, s in stats), 2)} bis {num(max(s['heur_gap_mean'] for _, s in stats), 2)} % und im schlechtesten Fall um {num(worst, 1)} % "
        "des kürzesten Baums. Das gilt für diese Umsetzung, nicht für Heuristiken überhaupt."
    )


def verdict_built(fall: str, eps: float, base_v: float, v_mean: float, v_se: float, n_sets: int) -> tuple:
    """Gegenfall: V der gebauten Menge (ohne Störung) und Mittel über gestörte Mengen."""
    base_saving = 100 * (1 - base_v)
    if eps <= 0:
        kind = "success" if abs(base_v - SQ3_HALF) < 1e-9 else "info"
        return kind, f"{fall}, ungestört: V = {num(base_v, 5)}, Ersparnis **{pct(base_saving, 2)}**" + (
            " (genau √3/2: so viel wie im einzelnen gleichseitigen Dreieck, hier mit mehreren verschiedenen Punkten)." if kind == "success" else "."
        )
    lost = base_saving - 100 * (1 - v_mean)
    return "info", (
        f"{fall}, jede Koordinate um höchstens {num(eps, 2)} verschoben: Mittel V = {num(v_mean, 4)} (Standardfehler {num(v_se, 4)}, {n_sets} Mengen), "
        f"Ersparnis **{pct(100 * (1 - v_mean))}** statt {pct(base_saving)}, also {num(lost, 1)} Prozentpunkte weniger."
    )


def verdict_surcharge(zuschlag: float, effect: dict, label: str) -> tuple:
    """Zuschlag je Steinerpunkt: Anteil der Mengen, in denen der Steinerbaum noch kürzer ist als der MST, und die Grenze, ab der sich im Mittel nichts mehr lohnt."""
    be = effect["break_even_pct"]
    head = (
        f"Mit einem Zuschlag von {num(zuschlag, 1)} % der mittleren MST-Kantenlänge je Steinerpunkt ({label}) bleibt der Steinerbaum in {num(100 * effect['share_pays'], 0)} % der Mengen "
        f"kürzer als der MST; gepoolte Ersparnis nach Zuschlag {pct(effect['pooled_saving_pct'])}. "
    )
    if zuschlag < be:
        return "info", head + f"Unter der Grenze von {num(be, 1)} % (Ersparnis je Steinerpunkt, gepoolt) lohnt sich der Steinerbaum im Mittel noch."
    return "warning", head + f"Ab {num(be, 1)} % (Ersparnis je Steinerpunkt, gepoolt) lohnt sich der Steinerbaum im Mittel nicht mehr, wenn man keinen Steinerpunkt weglässt."


# ---------------------------------------------------------------------------------------------------------------- Tabellen für App und README
def rows_random() -> list:
    """Tabelle der eingefrorenen Zufallsstichproben: eine Zeile je Zelle (Menge, n)."""
    rows = []
    for menge in C.MENGEN:
        for n in range(4, 9):
            key = f"{menge}|{n}"
            if key not in tables()["random"]:
                continue
            c = frozen_cell(menge, n)
            s = sample_stats(c)
            rows.append({
                "Menge": menge, "n": n, "Mengen N": s["N"], "Mittel V": f"{num(s['v_mean'], 4)} ({num(s['v_se'], 4)})",
                "kleinstes V": num(s["v_min"], 4), "Anteil mit Ersparnis": num(s["share_saving"], 3), "Steinerpunkte (Mittel)": num(s["k_mean"], 2),
            })
    return rows


def rows_heuristic() -> list:
    rows = []
    for menge in C.MENGEN:
        for n in range(4, 9):
            key = f"{menge}|{n}"
            if key not in tables()["random"]:
                continue
            s = sample_stats(frozen_cell(menge, n))
            rows.append({
                "Menge": menge, "n": n, "Mengen N": s["N"], "Heuristik optimal": f"{s['heur_optimal']} von {s['N']}",
                "Fehler Mittel (%)": num(s["heur_gap_mean"], 3), "Fehler größter (%)": num(s["heur_gap_max"], 2),
            })
    return rows


def rows_large() -> list:
    """Große Mengen (nur Heuristik): die Ersparnis ist eine Untergrenze der wahren."""
    rows = []
    for n in C.CELLS_LARGE:
        c = frozen_large(n)
        hv = c["hv"]
        N = len(hv)
        rows.append({
            "n": n, "Mengen N": N, "Ersparnis der Heuristik, Mittel (%)": num(100 * (1 - hv.mean()), 2),
            "Standardfehler (Prozentpunkte)": num(100 * hv.std(ddof=1) / math.sqrt(N), 2),
            "kleinste (%)": num(100 * (1 - hv.max()), 2), "größte (%)": num(100 * (1 - hv.min()), 2), "Steinerpunkte (Mittel)": num(float(np.mean(c["k"])), 2),
        })
    return rows


def rows_chain_eps() -> list:
    rows = []
    for eps in C.EPS_GRID:
        v = frozen_chain(eps)
        N = len(v)
        rows.append({
            "Störung ε": num(eps, 2), "Mengen N": N, "Mittel V": num(float(v.mean()), 4),
            "Standardfehler": num(float(v.std(ddof=1) / math.sqrt(N)) if N > 1 else 0.0, 4), "Ersparnis (%)": num(100 * (1 - float(v.mean())), 1),
        })
    return rows


def rows_surcharge_break_even() -> list:
    rows = []
    for menge in C.MENGEN:
        for n in range(4, 8):
            c = frozen_cell(menge, n)
            rows.append({"Menge": menge, "n": n, "Ersparnis je Steinerpunkt (% der mittleren MST-Kante)": num(100 * saving_per_steiner_point(c), 1)})
    return rows


def to_markdown(rows: list) -> str:
    """Zeilen (Liste von Dicts) als Markdown-Tabelle."""
    cols = list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


TABLES = {
    "zufall": rows_random,
    "heuristik": rows_heuristic,
    "viele": rows_large,
    "kette": rows_chain_eps,
    "zuschlag": rows_surcharge_break_even,
}
