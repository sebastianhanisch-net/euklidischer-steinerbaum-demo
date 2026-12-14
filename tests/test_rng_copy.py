"""Kopier-Test: `est_rng.py` ist die unveränderte Kopie der Vorlage `tools/templates/rng_splitmix64_exact.py` des Website-Repos.

Der Hash steht hier fest (SHA-256 über den Quelltext mit LF-Zeilenenden). Liegt die Vorlage auf dieser Maschine, wird zusätzlich Byte für Byte verglichen
(Zeilenenden normalisiert). Dazu Bekannte-Werte-Test von SplitMix64 (Referenzwerte aus der Veröffentlichung von Vigna, Startwert 0)."""

import hashlib
from pathlib import Path

import pytest

from est_rng import SplitMix64

ROOT = Path(__file__).resolve().parent.parent
EXPECTED_SHA256 = "d69b2b2fd67c1234cc0d79249676a662a2189d02803eea7d2edfb04b7a505a3f"
TEMPLATE = ROOT.parent / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"


def _normalized(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n")


def test_est_rng_is_the_unchanged_copy_by_hash():
    assert hashlib.sha256(_normalized(ROOT / "est_rng.py")).hexdigest() == EXPECTED_SHA256


def test_est_rng_equals_the_template_when_it_is_available():
    if not TEMPLATE.exists():
        pytest.skip("Vorlage liegt nicht auf dieser Maschine")
    assert _normalized(ROOT / "est_rng.py") == _normalized(TEMPLATE)


def test_splitmix64_reference_values_for_seed_zero():
    rng = SplitMix64(0)
    assert [rng.next_u64() for _ in range(3)] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]


def test_random_is_in_unit_interval_and_below_is_in_range():
    rng = SplitMix64(12345)
    xs = [rng.random() for _ in range(2000)]
    assert 0 <= min(xs) and max(xs) < 1 and abs(sum(xs) / len(xs) - 0.5) < 0.03
    assert {rng.below(5) for _ in range(500)} == {0, 1, 2, 3, 4}


def test_random_points_are_reproducible_and_inside_their_region():
    import est_scenario as S

    assert S.random_points("Quadrat", 6, 35) == S.random_points("Quadrat", 6, 35) != S.random_points("Quadrat", 6, 36)
    for x, y in S.random_points("Streifen 5:1", 200, 7):
        assert 0 <= x < 5 and 0 <= y < 1
