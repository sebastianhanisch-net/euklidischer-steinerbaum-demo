"""Szenario: erfundene Punktmengen in der Ebene (Terminals) und die von Hand gebauten Mengen.

Alle Daten sind erfunden: Zufallsmengen kommen aus SplitMix64 (`est_rng`, fester Zufalls-Seed), gebaute Mengen aus Formeln. Einheit 1 m, ohne Kulisse.
Die Terminals sind Punkte ohne Gewichte; gesucht ist der kürzeste Baum aus Terminals und frei platzierbaren Steinerpunkten."""

import math

import est_constants as C
from est_rng import SplitMix64


def random_points(menge: str, n: int, seed: int) -> tuple:
    """n Punkte gleichverteilt im Quadrat [0, 1]^2 oder im Streifen [0, 5] x [0, 1]; gleiche Eingabe, gleiche Menge."""
    if menge not in C.MENGEN:
        raise ValueError(f"unbekannte Menge: {menge}")
    if n < 1:
        raise ValueError("n >= 1")
    width = C.STREIFEN_BREITE if menge == "Streifen 5:1" else 1.0
    rng = SplitMix64(seed)
    pts = []
    for _ in range(n):
        x = rng.random() * width
        y = rng.random()
        pts.append((x, y))
    return tuple(pts)


def table_seed(cell_index: int, i: int) -> int:
    """Zufalls-Seed der i-ten Menge der eingefrorenen Zelle `cell_index` (Abstand 10000 je Zelle: keine Menge kommt in zwei Zellen vor)."""
    return C.TABLE_SEED_BASE + 10000 * cell_index + i


def isosceles(theta_deg: float) -> tuple:
    """Gleichschenkliges Dreieck, Spitze bei (0, 0), Schenkel 1 nach (1, 0) und (cos θ, sin θ)."""
    t = math.radians(theta_deg)
    return ((0.0, 0.0), (1.0, 0.0), (math.cos(t), math.sin(t)))


def rectangle(t: float) -> tuple:
    """Rechteck mit den Seiten a = 1 und b = t (t >= 1)."""
    return ((0.0, 0.0), (t, 0.0), (t, 1.0), (0.0, 1.0))


def rhombus(phi_deg: float) -> tuple:
    """Raute mit Seite 1 und spitzem Winkel phi bei (0, 0); bei 90° das Quadrat, bei 60° die Raute aus zwei gleichseitigen Dreiecken."""
    p = math.radians(phi_deg)
    return ((0.0, 0.0), (1.0, 0.0), (1.0 + math.cos(p), math.sin(p)), (math.cos(p), math.sin(p)))


def zigzag_chain(n: int) -> tuple:
    """Zickzack-Kette aus gleichseitigen Dreiecken mit Seite 1: Punkt i bei (i/2, 0) für gerades i, bei (i/2, √3/2) für ungerades i."""
    if n < 3:
        raise ValueError("n >= 3")
    return tuple((0.5 * i, 0.0 if i % 2 == 0 else C.SQ3 / 2) for i in range(n))


def perturb(points: tuple, eps: float, seed: int) -> tuple:
    """Jede Koordinate um einen gleichverteilten Wert aus [-eps, eps] verschoben (SplitMix64); eps = 0 lässt die Menge unverändert."""
    if eps <= 0:
        return tuple((float(x), float(y)) for x, y in points)
    rng = SplitMix64(seed)
    out = []
    for x, y in points:
        dx = (2 * rng.random() - 1) * eps
        dy = (2 * rng.random() - 1) * eps
        out.append((x + dx, y + dy))
    return tuple(out)


def fixed_set(fall: str) -> tuple:
    """Die vier gebauten Mengen des Experiments „Gegenfall“."""
    if fall == "Kette n = 5":
        return zigzag_chain(5)
    if fall == "Kette n = 7":
        return zigzag_chain(7)
    if fall == "Raute (60°)":
        return rhombus(60)
    if fall == "Suchmenge n = 5":
        return tuple((float(x), float(y)) for x, y in C.SUCHMENGE_5)
    raise ValueError(f"unbekannter Fall: {fall}")
