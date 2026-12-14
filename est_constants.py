"""Konstanten: Regler-Grenzen, feste Annahmen, Farben, Presets und Zeitbudget der Live-Rechnungen."""

import math

SQ3 = math.sqrt(3.0)

# --- Zufallsmengen (Hauptansicht und Experiment 3) ---------------------------------------------------------------------------------------
N_MIN, N_MAX, DEFAULT_N = 4, 8, 5          # exakt gerechnet; O(2^n) Zusammensetzung, höchstens 10395 volle Topologien je Teilmenge (n = 8)
MENGEN = ("Quadrat", "Streifen 5:1")        # Quadrat: [0, 1]^2; Streifen: [0, 5] x [0, 1]
DEFAULT_MENGE = MENGEN[0]
STREIFEN_BREITE = 5.0
SEED_MAX, DEFAULT_SEED = 999999, 35
SAVING_EPS = 1e-9                           # V < 1 - SAVING_EPS zählt als „echte Ersparnis“ (exakte Rechnung ohne Glättung)

# --- Experiment 1 und 2: Dreieck, Rechteck, Raute ---------------------------------------------------------------------------------------
# Die Standardwerte der Regler, die ein Preset setzt, sind so gewählt, dass kein Preset dem Standard (oder einem anderen Preset) gleicht (tests/test_presets.py):
# sonst wäre das aktive Preset nicht eindeutig hervorzuheben.
THETA_MIN, THETA_MAX, DEFAULT_THETA = 60, 170, 90     # Spitzenwinkel des gleichschenkligen Dreiecks (Schenkel 1), Grad
T_MIN, T_MAX, DEFAULT_T = 1.0, 5.0, 2.0               # Seitenverhältnis b/a des Rechtecks (das Quadrat t = 1 gehört dem Preset)
PHI_MIN, PHI_MAX, DEFAULT_PHI = 60, 90, 75            # spitzer Winkel der Raute (Seite 1), Grad (60° und 90° gehören den Presets)

# --- Experiment 4: gebaute Mengen ------------------------------------------------------------------------------------------------------
FAELLE = ("Kette n = 5", "Kette n = 7", "Raute (60°)", "Suchmenge n = 5")
DEFAULT_FALL = FAELLE[2]                              # Raute (60°); die Kette gehört den Presets
EPS_MIN, EPS_MAX, DEFAULT_EPS = 0.0, 1.0, 0.0         # Verschiebung je Koordinate (gleichverteilt in [-eps, eps]), Einheit Seite 1
EPS_GRID = (0.0, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0)       # eingefrorene Reihe (Kette n = 5)
# Menge aus einer Hügelsuche (Mindestabstand >= 0,25 x größter Paarabstand), hier nur nachgerechnet, nicht neu gesucht
SUCHMENGE_5 = ((-0.0454, 0.2079), (0.1226, 0.661), (0.4324, 0.2883), (0.9009, 0.3497), (0.613, 0.7242))

# --- Experiment 6: Zuschlag je Steinerpunkt ----------------------------------------------------------------------------------------------
ZUSCHLAG_MIN, ZUSCHLAG_MAX, DEFAULT_ZUSCHLAG = 0.0, 15.0, 0.0   # in % der mittleren MST-Kantenlänge der Menge

# --- feste Stichproben (eingefroren, Erzeuger tools/est_make_tables.py) ------------------------------------------------------------------
TABLE_SEED_BASE = 600000                    # Zufalls-Seed der i-ten Menge: BASE + 10000 * Zellnummer + i
CELLS_RANDOM = {                            # (Menge, n): Zahl der Mengen
    ("Quadrat", 4): 3000, ("Quadrat", 5): 2000, ("Quadrat", 6): 1000, ("Quadrat", 7): 400, ("Quadrat", 8): 100,
    ("Streifen 5:1", 4): 1000, ("Streifen 5:1", 5): 1000, ("Streifen 5:1", 6): 500, ("Streifen 5:1", 7): 200, ("Streifen 5:1", 8): 40,
}
CELLS_LARGE = {10: 100, 20: 60, 40: 30}     # nur Heuristik (Untergrenze der Ersparnis); Quadrat
CHAIN_PERTURB_N = 100                       # Mengen je Störung der Kette n = 5

# --- Live-Budget: so viele Mengen darf ein Live-Lauf je Klick höchstens rechnen (lokal unter etwa 1 s; Messung in der README, Abschnitt Rechenzeit) ---
LIVE_SETS = {4: 400, 5: 300, 6: 100, 7: 30, 8: 4}
LIVE_SECONDS = {4: 0.3, 5: 0.6, 6: 0.7, 7: 0.7, 8: 1.4}   # gemessene lokale Rechenzeit der Live-Stichprobe (Windows, ein Kern, 2026-12-14), steht am Spinner
SOLVE_MS = {4: 0.6, 5: 1.9, 6: 6.1, 7: 21.6, 8: 331.0}      # gemessene lokale Rechenzeit des exakten Baums je Menge in Millisekunden (README, Abschnitt Rechenzeit)
HEUR_MS = {10: 3.0, 20: 14.0, 40: 50.0}                      # Heuristik auf großen Mengen (n = Punkte), Millisekunden: Median je Menge, etwa (zwei Läufe: 2 bis 3 / 8 bis 14 / 31 bis 48 ms; je Menge stark streuend)

BUILT_SETS = {"Kette n = 5": 100, "Kette n = 7": 30, "Raute (60°)": 100, "Suchmenge n = 5": 100}   # gestörte Mengen je Live-Rechnung im Gegenfall

COLOR_STEINER ="#2F6B65"
COLOR_MST = "#c0504d"
COLOR_POINT = "#333333"
COLOR_STEINERPUNKT = "#e8a33d"
COLOR_OTHER = "rgba(150,150,150,0.55)"
COLOR_LINE = "#4c78a8"

# --- Presets ------------------------------------------------------------------------------------------------------------------------------
# Jedes Preset setzt jeden Regler (was es nicht nennt, bekommt den Standardwert). `where` sagt, in welchem Abschnitt es wirkt.
PRESETS = {
    "Standardfall (Zufallsmenge, n = 5)": {},
    "Zufallsmenge ohne Ersparnis": {"n": 4, "seed": 34},
    "Heuristik verfehlt das Optimum": {"n": 5, "seed": 67},
    "Gleichseitiges Dreieck (13,4 %)": {"theta": 60},       # Standard ist 90°, damit dieses Preset vom Standard verschieden ist
    "Stumpfes Dreieck (kein Steinerpunkt)": {"theta": 130},
    "Quadrat (zwei Steinerpunkte)": {"t": 1.0, "phi": 90},
    "Streifen 5:1 (wenig Ersparnis)": {"menge": "Streifen 5:1", "n": 6},
    "Kette mit fünf Punkten (13,4 %)": {"fall": "Kette n = 5", "eps": 0.0},
    "Kette, 5 % verschoben": {"fall": "Kette n = 5", "eps": 0.05},
    "Zuschlag 8 % je Steinerpunkt": {"zuschlag": 8.0},
}
PRESET_WHERE = {
    "Standardfall (Zufallsmenge, n = 5)": "Hauptansicht oben",
    "Zufallsmenge ohne Ersparnis": "Hauptansicht oben",
    "Heuristik verfehlt das Optimum": "Hauptansicht oben und Abschnitt „Die Falle“",
    "Gleichseitiges Dreieck (13,4 %)": "Abschnitt „Warum 120°“, Reiter Dreieck",
    "Stumpfes Dreieck (kein Steinerpunkt)": "Abschnitt „Warum 120°“, Reiter Dreieck",
    "Quadrat (zwei Steinerpunkte)": "Abschnitt „Warum 120°“, Reiter Rechteck und Raute",
    "Streifen 5:1 (wenig Ersparnis)": "Hauptansicht oben und Abschnitt „Zufallsmengen“",
    "Kette mit fünf Punkten (13,4 %)": "Abschnitt „Gegenfall: gebaute Mengen“",
    "Kette, 5 % verschoben": "Abschnitt „Gegenfall: gebaute Mengen“",
    "Zuschlag 8 % je Steinerpunkt": "Abschnitt „Zuschlag je Steinerpunkt“",
}
PRESET_HELP = {
    "Standardfall (Zufallsmenge, n = 5)": "Fünf zufällige Punkte im Einheitsquadrat: wie viel spart ein freier Steinerpunkt gegenüber dem MST?",
    "Zufallsmenge ohne Ersparnis": "Vier Zufallspunkte, bei denen der MST schon der kürzeste Baum ist: der Steinerpunkt hilft nicht (Fall ohne Effekt).",
    "Heuristik verfehlt das Optimum": "Eine Menge, auf der die Heuristik „MST plus Dreiereinfügung plus Politur“ den kürzesten Baum verfehlt.",
    "Gleichseitiges Dreieck (13,4 %)": "Der einzige Fall des Dreiecks mit 13,4 %: alle drei Winkel 60°.",
    "Stumpfes Dreieck (kein Steinerpunkt)": "Spitzenwinkel 130° (ab 120°): der MST ist schon der kürzeste Baum.",
    "Quadrat (zwei Steinerpunkte)": "Quadrat: zwei Steinerpunkte, Ersparnis 8,9 %; die Raute steht mit 90° auf demselben Quadrat.",
    "Streifen 5:1 (wenig Ersparnis)": "Zufallspunkte in einem langen, schmalen Streifen: die Ersparnis ist kleiner als im Quadrat.",
    "Kette mit fünf Punkten (13,4 %)": "Zickzack-Kette aus gleichseitigen Dreiecken, fünf Punkte: das Verhältnis √3/2 wie im einzelnen Dreieck.",
    "Kette, 5 % verschoben": "Dieselbe Kette, jede Koordinate um höchstens 0,05 verschoben: ein Teil der Ersparnis geht verloren.",
    "Zuschlag 8 % je Steinerpunkt": "Ein Zuschlag von 8 % der mittleren MST-Kantenlänge je Steinerpunkt, knapp über der Grenze, ab der sich im Quadrat (n = 4 bis 7) der Steinerbaum im Mittel nicht mehr lohnt.",
}
