"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, jedes Preset zeigt, was es verspricht."""

import pytest

import est_constants as C
import est_evaluation as ev
import est_presets as P


def test_every_preset_has_help_and_a_place_and_only_known_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP) == set(C.PRESET_WHERE)
    for name, preset in C.PRESETS.items():
        assert set(preset) <= set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name] and C.PRESET_WHERE[name]


def test_preset_values_are_inside_the_regler_bounds():
    for name, preset in C.PRESETS.items():
        for key, value in preset.items():
            spec = P.SETTING_SPECS[P.PRESET_KEYS[key]]
            if spec.options is not None:
                assert value in spec.options, (name, key)
            else:
                assert spec.lo <= value <= spec.hi, (name, key)


def test_default_preset_equals_the_default_settings():
    first = next(iter(C.PRESETS))
    assert ev.Settings(**C.PRESETS[first]) == ev.Settings() and C.PRESETS[first] == {}


def test_setting_specs_cover_every_preset_key_and_every_settings_field():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)
    assert set(P.PRESET_KEYS) == set(ev.Settings.__dataclass_fields__)
    for key, state_key in P.PRESET_KEYS.items():
        assert P.SETTING_SPECS[state_key].default == getattr(ev.Settings(), key)


def test_no_preset_equals_another_one_in_all_settings():
    full = [ev.Settings(**p) for p in C.PRESETS.values()]
    assert len(set(full)) == len(full)


def test_no_saving_preset_really_has_no_saving():
    p = C.PRESETS["Zufallsmenge ohne Ersparnis"]
    a = ev.analyse_set(C.DEFAULT_MENGE, p["n"], p["seed"])
    assert a.v == 1.0 and a.n_steiner == 0


def test_heuristic_preset_really_misses_the_optimum_clearly():
    p = C.PRESETS["Heuristik verfehlt das Optimum"]
    a = ev.analyse_set(C.DEFAULT_MENGE, p["n"], p["seed"])
    assert not a.heur_optimal and a.heur_gap_pct > 3.0 and a.n_steiner >= 1


def test_default_set_has_a_saving_and_the_heuristic_finds_the_optimum():
    a = ev.analyse_set(C.DEFAULT_MENGE, C.DEFAULT_N, C.DEFAULT_SEED)
    assert a.v < 1 - C.SAVING_EPS and a.heur_optimal


def test_triangle_presets_show_both_branches():
    assert ev.triangle_view(C.PRESETS["Gleichseitiges Dreieck (13,4 %)"]["theta"])["point"] is not None
    assert ev.triangle_view(C.PRESETS["Stumpfes Dreieck (kein Steinerpunkt)"]["theta"])["point"] is None


def test_surcharge_preset_is_just_above_the_quadrat_threshold_for_every_n():
    z = C.PRESETS["Zuschlag 8 % je Steinerpunkt"]["zuschlag"]
    for n in range(4, 8):
        assert ev.saving_per_steiner_point(ev.frozen_cell("Quadrat", n)) * 100 < z


@pytest.mark.parametrize("key,value,expected", [("theta_slider", 500, 170), ("theta_slider", 3, 60), ("n_slider", 9, 8)])
def test_permalink_values_are_clamped_to_the_bounds(key, value, expected):
    spec = P.SETTING_SPECS[key]
    assert min(spec.hi, max(spec.lo, value)) == expected
