"""Gemeinsame Fixtures: die Mini-Instanzen, an denen jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b).

Handwerte (alle von Hand nachrechenbar, √3 = 1,7320508):
  gleichseitiges Dreieck, Seite 1: MST 2, Steinerbaum √3 (Fermat-Punkt im Schwerpunkt, Abstand 1/√3 zu jeder Ecke), V = √3/2 = 0,8660254
  Quadrat, Seite 1: MST 3, Steinerbaum 1 + √3 mit zwei Steinerpunkten, V = (1 + √3)/3 = 0,9106836
  Rechteck 1 × t (t >= 1): MST t + 2, Steinerbaum t + √3
  Raute mit 60° (Seite 1): MST 3, Steinerbaum √7 (Melzak: Abstand der beiden Spitzen)
  Zickzack-Kette aus gleichseitigen Dreiecken mit n = 5 (7) Punkten: MST n − 1, Steinerbaum (n − 1)/2 · √3"""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

SQ3 = math.sqrt(3.0)


@pytest.fixture
def tri():
    return ((0.0, 0.0), (1.0, 0.0), (0.5, SQ3 / 2))


@pytest.fixture
def square():
    return ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
