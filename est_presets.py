"""Permalink (Begrenzen), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio)."""

import random
from dataclasses import dataclass

import streamlit as st

import est_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: object = None
    hi: object = None
    options: tuple | None = None       # Auswahlregler: erlaubte Werte (lo und hi sind dann erster und letzter Eintrag)


SETTING_SPECS = {
    "n_slider": SettingSpec("n", int, C.DEFAULT_N, C.N_MIN, C.N_MAX),
    "menge_select": SettingSpec("menge", str, C.DEFAULT_MENGE, C.MENGEN[0], C.MENGEN[-1], C.MENGEN),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
    "theta_slider": SettingSpec("th", int, C.DEFAULT_THETA, C.THETA_MIN, C.THETA_MAX),
    "t_slider": SettingSpec("t", float, C.DEFAULT_T, C.T_MIN, C.T_MAX),
    "phi_slider": SettingSpec("phi", int, C.DEFAULT_PHI, C.PHI_MIN, C.PHI_MAX),
    "fall_select": SettingSpec("fall", str, C.DEFAULT_FALL, C.FAELLE[0], C.FAELLE[-1], C.FAELLE),
    "eps_slider": SettingSpec("eps", float, C.DEFAULT_EPS, C.EPS_MIN, C.EPS_MAX),
    "zuschlag_slider": SettingSpec("z", float, C.DEFAULT_ZUSCHLAG, C.ZUSCHLAG_MIN, C.ZUSCHLAG_MAX),
}
PRESET_KEYS = {
    "n": "n_slider", "menge": "menge_select", "seed": "seed_input", "theta": "theta_slider", "t": "t_slider", "phi": "phi_slider",
    "fall": "fall_select", "eps": "eps_slider", "zuschlag": "zuschlag_slider",
}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt (Auswahlregler: nur erlaubte Werte)."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            if spec.options is not None:
                if value not in spec.options:
                    continue
            else:
                if spec.lo is not None:
                    value = max(spec.lo, value)
                if spec.hi is not None:
                    value = min(spec.hi, value)
            st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt JEDEN Regler: was das Preset nicht nennt, bekommt seinen Standardwert (sonst bliebe der Rest des vorigen Presets stehen)."""
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Zustandslos: verglichen wird jeder Regler aus SETTING_SPECS (ein Preset ohne Eintrag für einen Regler meint dessen
    Standardwert) mit dem Session State. Ein später ergänzter Regler braucht nur seinen Eintrag in SETTING_SPECS,
    dann hebt auch seine Änderung die Markierung auf (tests/test_layout.py prüft das für jeden Regler)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)


def load_set(menge: str, n: int, seed: int):
    """Lädt eine bestimmte Zufallsmenge (zum Beispiel die schlechteste Menge der Heuristik) in die Regler."""
    st.session_state["menge_select"] = menge
    st.session_state["n_slider"] = n
    st.session_state["seed_input"] = seed
