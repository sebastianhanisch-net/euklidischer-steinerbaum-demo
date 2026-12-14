"""Euklidischer Steinerbaum – wann ein freier Punkt den Baum verkürzt - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Stück der Reihe „Spannbäume“: der kürzeste Baum über Punkte der Ebene, wenn zusätzliche Punkte (Steinerpunkte) frei gesetzt werden dürfen. Kern: Melzak-Konstruktion
auf allen vollen Topologien plus Teilmengen-DP (exakt bis n = 8), dazu eine Heuristik als Gegner. Aufbau und Regeln: DEMO-PLAYBOOK.md (§2).

Lauffähig mit: streamlit run app.py
"""

import streamlit as st

import est_algorithm as A
import est_constants as C
import est_evaluation as E
import est_scenario as S
from est_layout import dunkles_design, kopf_css
from est_presets import (
    aktives_preset,
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    load_set,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from est_visualization import (
    build_chain_eps,
    build_histogram,
    build_melzak,
    build_surcharge,
    build_tree,
    build_triangle,
    build_v_curve,
)

st.set_page_config(page_title="Euklidischer Steinerbaum – Sebastian Hanisch", layout="wide")

HEUR_LABEL = "MST plus Dreiereinfügung plus Politur"


@st.cache_data(show_spinner=False)
def _analysis(menge, n, seed):
    return E.analyse_set(menge, n, seed)


@st.cache_data(show_spinner=False)
def _live_batch(menge, n, seed):
    seeds = [seed + i for i in range(C.LIVE_SETS[n])]
    return E.batch(menge, n, seeds, with_heuristic=False)


@st.cache_data(show_spinner=False)
def _built(fall, eps, seed):
    n_sets = C.BUILT_SETS[fall] if eps > 0 else 1
    return E.built_set_view(fall, eps, seed, n_sets)


@st.cache_data(show_spinner=False)
def _shape(points):
    return E.shape_view(points)


@st.cache_data(show_spinner=False)
def _cell(menge, n):
    return E.frozen_cell(menge, n)


def _check(tree, label, optimal=True):
    problems = A.check_tree(tree, optimal_shape=optimal)
    if problems:
        st.error(f"Der Baum „{label}“ erfüllt seine eigenen Bedingungen nicht: {'; '.join(problems)}")


def _fmt(x, d=2):
    return E.num(x, d)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in est_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🌲 Euklidischer Steinerbaum – wann ein freier Punkt den Baum verkürzt")
st.markdown(
    """
Wer Punkte in der Ebene mit möglichst wenig Leitung verbinden will, nimmt zuerst den **kürzesten Spannbaum (MST)** über die Punkte selbst. Darf man zusätzliche Punkte frei setzen,
die **Steinerpunkte**, wird der Baum manchmal kürzer: **ein Steinerpunkt verkürzt drei Punkte nur dann, wenn alle drei Winkel des Dreiecks unter 120° liegen**. Die
**13,4 %**, die man oft als allgemeine Ersparnis liest, gelten exakt für das gleichseitige Dreieck (bei drei Punkten nur dort; auch gebaute Mengen wie die Zickzack-Kette erreichen sie); die Demo misst, was freie Steinerpunkte bei **zufälligen** Punkten wirklich sparen, wo die Ersparnis ausbleibt und
wann eine einfache Heuristik reicht. Stück der Reihe „Spannbäume: vom Kruskal bis zum Zufallsbaum“. Im Graphen (Demo `steiner-tree-demo`) heißen die Zwischenpunkte **Steinerknoten** und liegen auf den
Kreuzungen eines gegebenen Plans; hier heißen sie **Steinerpunkte** und liegen **frei in der Ebene**.

Weiter unten: **Warum 120°**, **Zufallsmengen**, **Gegenfall: gebaute Mengen**, **Die Falle**, **Zuschlag je Steinerpunkt**, **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)
st.info(
    "Alle Punktmengen sind **erfunden** (Zufalls-Seed oder Formel). Die Demo ist ein **Anwendungsbeispiel** für das Verfahren und keine Beratung oder Empfehlung für reale Entscheidungen."
)

with st.expander("So funktioniert der Euklidische Steinerbaum", expanded=True):
    st.markdown(
        """
1. **Vergleichsbasis ist der MST** über die Terminals (die gegebenen Punkte). Gesucht ist der kürzeste Baum über Terminals und frei gesetzten Steinerpunkten; als Maß dient **V = Länge Steinerbaum ÷ Länge MST** (V = 1: nichts gespart).
2. **Im kürzesten Baum hat jeder Steinerpunkt genau drei Kanten, die paarweise 120° bilden;** höchstens n − 2 Steinerpunkte bei n Terminals. Daraus folgt, welche Zusammenschlüsse überhaupt in Frage kommen: **volle Topologien**, in denen jedes Terminal ein Blatt ist.
3. **Exakt bis n = 8:** zu jeder vollen Topologie baut die **Melzak-Konstruktion** (gleichseitige Dreiecke über Terminal-Paaren) die Länge aus, ein Teilmengen-DP setzt die Bausteine zum kürzesten Baum zusammen. **Zählweise:** Terminals beschriftet, Steinerpunkte unbeschriftet, ungewurzelt: es gibt so viele volle Topologien wie das Produkt der ungeraden Zahlen 1 · 3 · 5 ⋯ (2n − 5) (doppelte Fakultät), also 3, 15, 105, 945 und 10395 für n = 4 bis 8.
4. **Gegner:** die Heuristik „MST plus Dreiereinfügung plus Politur“ (Start mit dem MST, dann so lange den besten Steinerpunkt an einem Terminal mit zwei Nachbarn einfügen, wie es kürzer wird, am Ende die Steinerpunkte glätten) und der MST selbst.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Zufallsmenge** (Hauptansicht, Zufallsmengen, Zuschlag)")
    n = st.slider("Terminals n", *bounds("n_slider"), key="n_slider", help="Wie viele Punkte die Zufallsmenge hat; exakt gerechnet bis n = 8.")
    menge = st.selectbox("Verteilung der Punkte", C.MENGEN, key="menge_select", help="Quadrat: gleichverteilt in [0, 1] × [0, 1]. Streifen: gleichverteilt in [0, 5] × [0, 1].")
    seed = st.number_input("Zufalls-Seed der Menge", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Neue Menge generieren", width="stretch", on_click=randomize_seed)
    st.markdown("**Dreieck, Rechteck, Raute** (Warum 120°)")
    theta = st.slider("Spitzenwinkel θ des Dreiecks (Grad)", *bounds("theta_slider"), key="theta_slider", help="Gleichschenkliges Dreieck mit Schenkel 1; bei 60° gleichseitig.")
    t = st.slider("Seitenverhältnis t des Rechtecks (1 : t)", *bounds("t_slider"), key="t_slider", step=0.25, help="Rechteck mit den Seiten 1 und t; bei t = 1 das Quadrat.")
    phi = st.slider("Spitzer Winkel φ der Raute (Grad)", *bounds("phi_slider"), key="phi_slider", help="Raute mit Seite 1; bei 60° aus zwei gleichseitigen Dreiecken, bei 90° das Quadrat.")
    st.markdown("**Gebaute Menge** (Gegenfall)")
    fall = st.selectbox("Menge", C.FAELLE, key="fall_select", help="Von Hand gebaute Mengen, an denen die Ersparnis bekannt ist.")
    eps = st.slider("Störung ε je Koordinate", *bounds("eps_slider"), key="eps_slider", step=0.01, help="Jede Koordinate wird um höchstens ε verschoben (Einheit: Kantenlänge 1).")
    st.markdown("**Zuschlag** (Zuschlag je Steinerpunkt)")
    zuschlag = st.slider("Zuschlag je Steinerpunkt (% der mittleren MST-Kante)", *bounds("zuschlag_slider"), key="zuschlag_slider", step=0.5,
                         help="Kosten, die jeder Steinerpunkt zusätzlich verursacht, in Prozent der mittleren Kantenlänge des MST der Menge.")

n, seed, theta, phi = int(n), int(seed), int(theta), int(phi)
t, eps, zuschlag = float(t), float(eps), float(zuschlag)
sync_query_params({
    "n_slider": n, "menge_select": menge, "seed_input": seed, "theta_slider": theta, "t_slider": t, "phi_slider": phi,
    "fall_select": fall, "eps_slider": eps, "zuschlag_slider": zuschlag,
})

# --- Ergebnis: eine Zufallsmenge -------------------------------------------------------------------------------------------------------------

a = _analysis(menge, n, seed)
st.markdown("## 🎯 Ergebnis")
active = aktives_preset()
if active:
    st.caption(f"Aktives Preset „{active}“ wirkt hier: {C.PRESET_WHERE[active]}.")
m1, m2, m3, m4 = st.columns(4)
m1.metric("MST (nur Terminals)", f"{_fmt(a.mst_length, 3)} m")
m2.metric("Kürzester Baum (exakt)", f"{_fmt(a.length, 3)} m", delta=f"{_fmt(a.length - a.mst_length, 3)} m gegen MST", delta_color="inverse")
m3.metric("V = Steinerbaum ÷ MST", _fmt(a.v, 4), delta=f"{a.n_steiner} Steinerpunkt{'e' if a.n_steiner != 1 else ''}", delta_color="off")
m4.metric(f"Heuristik ({HEUR_LABEL})", f"{_fmt(a.heur.length, 3)} m", delta=f"{_fmt(a.heur_gap_pct, 2)} % über dem kürzesten Baum", delta_color="inverse")
show_heur = None if a.heur_optimal else a.heur
st.plotly_chart(build_tree(a.points, a.mst_edges, a.exact, show_heur), width="stretch", key="main_chart")
st.caption(
    f"Menge: {n} Punkte, {menge}, Zufalls-Seed {seed}; Einheit 1 m. Rot gestrichelt: MST; grün: kürzester Baum mit Steinerpunkten (orange); "
    + ("die Heuristik findet hier denselben Baum." if a.heur_optimal else "blau gepunktet: der Baum der Heuristik, hier länger als der kürzeste.")
)
_check(a.exact, "kürzester Baum")
_check(a.heur, "Heuristik", optimal=False)
if a.exact.length > a.mst_length * (1 + 1e-9):
    st.error("Der kürzeste Baum ist länger als der MST: Rechenfehler.")

# --- Kernfrage -------------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Kernfrage: Wie viel spart ein freier Steinerpunkt bei zufälligen Punkten?")
kind, text = E.verdict_set(a, _cell(menge, n))
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment: Warum 120° -------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Warum 120°")
st.caption("Zwei Wege zum selben Ergebnis: Dreieck (drei Punkte) und Rechteck oder Raute (vier Punkte). Die Regler stehen in der Seitenleiste unter „Dreieck, Rechteck, Raute“.")
tab_tri, tab_rect = st.tabs(["Dreieck", "Rechteck und Raute"])

with tab_tri:
    tv = E.triangle_view(theta)
    c1, c2 = st.columns([3, 2])
    with c1:
        st.plotly_chart(build_triangle(tv), width="stretch", key="tri_chart")
    with c2:
        st.metric("V = Steinerbaum ÷ MST", _fmt(tv["v"], 4))
        st.metric("Winkel des Dreiecks", " | ".join(f"{x:.0f}°" for x in tv["angles"]))
        thetas = list(range(C.THETA_MIN, C.THETA_MAX + 1))
        st.plotly_chart(
            build_v_curve(thetas, [E.v_isosceles_closed_form(x) for x in thetas], theta, tv["v"], "Spitzenwinkel θ (Grad)", ref_lines=((C.SQ3 / 2, "√3/2"),), height=240),
            width="stretch", key="tri_curve",
        )
    kind, text = E.verdict_triangle(theta, tv["v"], tv["point"] is not None)
    getattr(st, kind)(text)
    st.caption("Kurve: V(θ) = sin(θ/2 + 30°) bis 120°, danach 1; der Punkt zeigt das gewählte Dreieck (nachgerechnet mit der Simpson-Konstruktion, siehe unten).")

with tab_rect:
    r1, r2 = st.columns(2)
    rect = S.rectangle(t)
    rh = S.rhombus(phi)
    rv, hv = _shape(rect), _shape(rh)
    with r1:
        st.markdown(f"**Rechteck 1 : {_fmt(t, 2)}**")
        st.plotly_chart(build_tree(rect, rv["analysis"].mst_edges, rv["analysis"].exact, height=300, show_angles=False), width="stretch", key="rect_chart")
        kind, text = E.verdict_rectangle(t, rv["analysis"].v, rv["analysis"].n_steiner)
        getattr(st, kind)(text)
        _check(rv["analysis"].exact, "Rechteck")
    with r2:
        st.markdown(f"**Raute mit {phi}°**")
        st.plotly_chart(build_tree(rh, hv["analysis"].mst_edges, hv["analysis"].exact, height=300, show_angles=False), width="stretch", key="rhombus_chart")
        kind, text = E.verdict_rhombus(phi, hv["analysis"].v, hv["analysis"].n_steiner)
        getattr(st, kind)(text)
        _check(hv["analysis"].exact, "Raute")
    with st.expander("Melzak-Konstruktion zeigen (Rechteck)"):
        mz = rv["melzak"]
        if mz is None:
            st.info("Keine volle Komponente kürzer als der MST: hier gibt es nichts zu konstruieren.")
        else:
            st.plotly_chart(build_melzak(mz, rect), width="stretch", key="melzak_chart")
            st.caption(
                "Über zwei gegenüberliegenden Seiten steht je ein gleichseitiges Dreieck nach außen. Die Strecke zwischen den beiden Spitzen hat genau die Länge des Steinerbaums; "
                "der Baum selbst liegt auf dieser Strecke (die Rückverfolgung setzt die Steinerpunkte dorthin, wo die Strecke die Umkreise der Dreiecke schneidet)."
            )

st.markdown("---")

# --- Experiment: Zufallsmengen ----------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Zufallsmengen: Mittel, kleinstes V und Anteil ohne Ersparnis")
st.caption(
    f"Live gerechnet: {C.LIVE_SETS[n]} Mengen mit n = {n} ({menge}), Zufalls-Seeds {seed} bis {seed + C.LIVE_SETS[n] - 1}; Rechenzeit lokal etwa {_fmt(C.LIVE_SECONDS[n], 1)} s, in der Cloud mehr. "
    "Darunter die eingefrorene, größere Stichprobe derselben Zelle (Erzeuger `tools/est_make_tables.py`)."
)
with st.spinner(f"Rechne {C.LIVE_SETS[n]} Mengen (lokal etwa {_fmt(C.LIVE_SECONDS[n], 1)} s) …"):
    live = _live_batch(menge, n, seed)
frozen = _cell(menge, n)
kind, text = E.verdict_batch(live, frozen, n, menge)
getattr(st, kind)(text)
h1, h2 = st.columns(2)
with h1:
    st.markdown("**Live-Stichprobe**")
    st.plotly_chart(build_histogram(live["v"], "live"), width="stretch", key="hist_live")
with h2:
    st.markdown(f"**Eingefrorene Stichprobe (N = {len(frozen['v'])})**")
    st.plotly_chart(build_histogram(frozen["v"], "eingefroren"), width="stretch", key="hist_frozen")
with st.expander("Alle eingefrorenen Zellen (Quadrat und Streifen, n = 4 bis 8)"):
    st.dataframe(E.rows_random(), hide_index=True)
    st.caption(
        "Mittel V mit Standardfehler in Klammern; kleinstes V = Stichprobenminimum (nicht das wahre Minimum); Anteil mit Ersparnis: Mengen mit V < 1 − 10⁻⁹. "
        "Zählweise der Topologien siehe oben (Terminals beschriftet, Steinerpunkte unbeschriftet, ungewurzelt)."
    )

st.markdown("---")

# --- Experiment: Gegenfall ------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Gegenfall: gebaute Mengen")
st.caption("Die 13,4 % gibt es nicht nur im Dreieck: gebaute Mengen erreichen √3/2 mit mehr Punkten. Schon kleine Verschiebungen kosten einen Teil davon.")
bv = _built(fall, eps, seed)
kind, text = E.verdict_built(fall, eps, bv["base_v"], bv["v_mean"], bv["v_se"], bv["n_sets"])
getattr(st, kind)(text)
shown = bv["one"]
st.plotly_chart(build_tree(shown.points, shown.mst_edges, shown.exact, height=340), width="stretch", key="built_chart")
st.caption(
    f"{fall}"
    + (f", jede Koordinate um höchstens {_fmt(eps, 2)} verschoben (Zufalls-Seed {seed}); Mittel über {bv['n_sets']} gestörte Mengen." if eps > 0 else ", ungestört.")
    + " Die Suchmenge stammt aus einer Hügelsuche des Plans und wird hier nur nachgerechnet, nicht neu gesucht."
)
_check(shown.exact, "Baum der gebauten Menge")
with st.expander("Störreihe der Kette n = 5 (eingefroren, je 100 Mengen)"):
    st.plotly_chart(build_chain_eps(E.chain_eps_points()), width="stretch", key="chain_chart")
    st.dataframe(E.rows_chain_eps(), hide_index=True)

st.markdown("---")

# --- Experiment: Die Falle ------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Die Falle: „13,4 % gibt es immer“ und „die Heuristik reicht“")
st.caption("Zwei verbreitete Erwartungen, an den eingefrorenen Stichproben des Quadrats (n = 4 bis 7) geprüft.")
cells_q = E.frozen_cells_quadrat()
kind, text = E.verdict_expectation(cells_q)
getattr(st, kind)(text)
kind, text = E.verdict_heuristic(cells_q, HEUR_LABEL)
getattr(st, kind)(text)
st.markdown("**Die schlechteste Menge der Stichprobe je n laden** (Quadrat; zeigt sich in der Hauptansicht oben):")
cols = st.columns(4)
for col, nn in zip(cols, range(4, 8)):
    wseed, wgap = E.worst_heuristic_set("Quadrat", nn)
    col.button(f"n = {nn}: {_fmt(wgap, 1)} % Fehler", key=f"worst_{nn}", width="stretch", on_click=load_set, args=("Quadrat", nn, wseed),
               help=f"Lädt die Menge mit Zufalls-Seed {wseed} in die Hauptansicht.")
with st.expander("Heuristik gegen exakt je Zelle und große Mengen (nur Heuristik)"):
    st.dataframe(E.rows_heuristic(), hide_index=True)
    st.caption("Fehler = (Heuristik − exakt) ÷ exakt in Prozent des kürzesten Baums; „optimal“ heißt gleich lang bis auf 10⁻⁷ relativ.")
    st.markdown("**Große Mengen** (Quadrat): exakt nicht mehr gerechnet, die Ersparnis der Heuristik ist eine **Untergrenze** der wahren.")
    st.dataframe(E.rows_large(), hide_index=True)

st.markdown("---")

# --- Experiment: Zuschlag -------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Zuschlag je Steinerpunkt")
st.caption(
    "Ein Steinerpunkt ist ein Verzweigungspunkt, den es zu bauen gilt. Nachträglich gerechnet: Jeder Steinerpunkt kostet einen Zuschlag in Prozent der mittleren MST-Kante der Menge; "
    "die Steinerpunkte werden dabei **nicht neu gesetzt** und keiner weggelassen. Gerechnet an der eingefrorenen Stichprobe der gewählten Zelle."
)
fc = _cell(menge, n)
fc = {**fc, "n": n}
effect = E.surcharge_effect(fc, zuschlag)
kind, text = E.verdict_surcharge(zuschlag, effect, f"{menge}, n = {n}")
getattr(st, kind)(text)
zs = [i * 0.5 for i in range(0, 31)]
shares, pooled = E.surcharge_curve(fc, zs)
st.plotly_chart(build_surcharge(zs, shares, pooled, zuschlag), width="stretch", key="surcharge_chart")
with st.expander("Ersparnis je Steinerpunkt je Zelle (gepoolt)"):
    st.dataframe(E.rows_surcharge_break_even(), hide_index=True)
    st.caption(
        "Gepoolt: (Σ Ersparnis) ÷ (Σ Zahl der Steinerpunkte × mittlere MST-Kante), über alle Mengen der Zelle. Das ist die Zuschlagsgrenze, bei der die gepoolte Ersparnis nach Zuschlag null ist. "
        "Die Grenze gilt für die jeweilige Zelle; im Streifen liegt sie niedriger als im Quadrat."
    )

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Steinerpunkte liegen frei in der Ebene** (euklidischer Abstand) | Mit rechtwinkligen Wegen (Manhattan-Abstand) gelten andere Regeln: die 120°-Bedingung entfällt. Liegen die Zwischenpunkte auf Kreuzungen eines Plans, ist es das Graphen-Problem. | Demo `steiner-tree-demo` (Graph) |
| **Zufallspunkte gleichverteilt** im Quadrat oder Streifen | Die Zahlen oben gelten nur für diese Verteilungen; Gruppen von Punkten, Punkte entlang einer Linie oder andere Formen wurden nicht gemessen. | – |
| **Exakt nur bis n = 8** | Die Zahl der Topologien wächst mit dem Produkt der ungeraden Zahlen bis 2n − 5, die Teilmengen mit 2ⁿ. Für große Mengen steht nur die Heuristik zur Verfügung; ihre Ersparnis ist eine Untergrenze. Spezialisierte exakte Löser (zum Beispiel GeoSteiner) sind hier **nicht eingebunden**. | – |
| **Die Heuristik ist eine bestimmte Umsetzung** („MST plus Dreiereinfügung plus Politur“) | Aussagen über ihren Fehler gelten für diese Umsetzung; eine andere Heuristik kann besser oder schlechter sein. | – |
| **„Minimum“ ist ein Stichprobenminimum** | Das kleinste V einer Stichprobe ist nicht das kleinste V überhaupt; mit mehr Mengen kann es sinken. Das wahre Verhältnis über alle Punktmengen (Gilbert–Pollak, √3/2) ist eine **Vermutung**, bewiesen ist nur V ≥ 1 ÷ 1,2134 (Chung und Graham 1985, aus der Literatur, Lesestufe K: Kurzfassung gelesen). | – |
| **Zuschlag nachträglich, Grenze nur für die gemessene Zelle** | Die Zuschlagsgrenze gilt für das Quadrat und die gemessenen n; im Streifen und bei anderen Punktzahlen liegt sie anders. Wer die Steinerpunkte bei Zuschlag neu setzt oder weglässt, spart mehr. | – |
| **Gleitkommarechnung** | Eine Ersparnis zählt ab V < 1 − 10⁻⁹. Kleinere Ersparnisse zählt die Demo nicht. | – |
"""
)

st.markdown("---")

with st.expander("⚠️ Annahmen, Grenzen und bekannte Probleme"):
    st.markdown(
        """
* **Alle Daten sind erfunden**; die Demo ist ein Anwendungsbeispiel für das Verfahren, keine Beratung.
* **Anteile und Mittel** stammen aus Stichproben fester Größe (siehe Tabellen); Mittel stehen mit Standardfehler, Anteile mit der Zahl der Mengen.
* **Die Neuberechnung** der eingefrorenen Stichproben prüft `tools/est_make_tables.py --check` im Band (nicht Bit für Bit), weil die letzten Stellen je Plattform abweichen können.
* **Rechenzeiten** der Live-Stichproben sind lokale Messungen; in der Streamlit-Cloud dauert es länger.
* Nicht bewiesen ist die Vermutung von Gilbert und Pollak (1968, V ≥ √3/2); ein Beweis von Du und Hwang gilt nach Ivanov und Tuzhilin als lückenhaft (aus der Literatur, Lesestufe K: Kurzfassung gelesen).
        """
    )

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Problem.** Gegeben $n$ Terminals $P \subset \mathbb{R}^2$; gesucht ist ein Baum über $P$ und beliebig vielen frei gesetzten Punkten $S$ (den Steinerpunkten) mit kleinster Gesamtlänge:
        """
    )
    st.markdown(r"$$L_{\min}(P) = \min_{S,\,T} \sum_{\{u,v\} \in T} \lVert u - v \rVert$$")
    st.markdown("Vergleichsbasis ist der MST über $P$ allein, gemessen wird mit dem Verhältnis")
    st.markdown(r"$$V = \frac{L_{\min}(P)}{L_{\mathrm{MST}}(P)} \le 1$$")
    st.markdown(
        r"""
**Form des kürzesten Baums.** Jeder Steinerpunkt hat den Grad 3, seine drei Kanten bilden paarweise $120^\circ$, und es gibt höchstens $n-2$ Steinerpunkte. Ein Terminal hat höchstens den Grad 3.

**Dreieck.** Beim gleichschenkligen Dreieck mit Schenkel 1 und Spitzenwinkel $\theta$ ist der MST $2$ lang, und der Steinerbaum hat nur dann einen Steinerpunkt, wenn alle drei Winkel unter $120^\circ$ liegen:
        """
    )
    st.markdown(r"$$V(\theta) = \sin\!\left(\frac{\theta}{2} + 30^\circ\right) \quad \text{für } 60^\circ \le \theta \le 120^\circ, \qquad V(\theta) = 1 \quad \text{für } \theta \ge 120^\circ$$")
    st.markdown(r"Im gleichseitigen Dreieck ($\theta = 60^\circ$) ist $V = \sqrt{3}/2 \approx 0{,}866$, also eine Ersparnis von $1 - \sqrt{3}/2 \approx 13{,}4\,\%$.")
    st.markdown("**Rechteck** mit den Seiten $1$ und $t \\ge 1$: der MST hat die Länge $t+2$, der Steinerbaum mit zwei Steinerpunkten die Länge $t+\\sqrt{3}$:")
    st.markdown(r"$$V(t) = \frac{t + \sqrt{3}}{t + 2}$$")
    st.markdown("**Zahl der vollen Topologien** auf $n$ Terminals (Terminals beschriftet, Steinerpunkte unbeschriftet, ungewurzelt):")
    st.markdown(r"$$T(n) = 1 \cdot 3 \cdot 5 \cdots (2n-5) \quad \text{(doppelte Fakultät)}$$")
    st.markdown(
        r"""
**Melzak-Konstruktion.** Zu zwei Terminals $a, b$ und einer Seite wird die Spitze $c$ des gleichseitigen Dreiecks über $\overline{ab}$ gebildet; $c$ ersetzt das Paar. Nach $n-2$ Schritten bleibt eine Strecke, und ihre Länge ist die des Baums,
wenn der volle Baum zu dieser Topologie existiert; jede Seitenwahl ergibt eine Untergrenze, das Maximum über die Seitenwahlen ist die Länge. Die Steinerpunkte folgen aus der Rückverfolgung (zweiter Schnitt der Geraden mit dem Umkreis); die Demo prüft danach alle $120^\circ$-Winkel.

**Steinerverhältnis.** Gilbert und Pollak vermuteten (1968), dass für alle Punktmengen $V \ge \sqrt{3}/2$ gilt. Bewiesen (Chung und Graham 1985, aus der Literatur, Lesestufe K: Kurzfassung gelesen) ist nur $V \ge 1/1{,}2134 \approx 0{,}824$.

**Zuschlag.** Mit Zuschlag $z$ (Anteil der mittleren MST-Kante $\bar e = L_{\mathrm{MST}}/(n-1)$) je Steinerpunkt und $k$ Steinerpunkten ist die Ersparnis einer Menge, ohne die Steinerpunkte neu zu setzen:
        """
    )
    st.markdown(r"$$\text{Ersparnis}(z) = L_{\mathrm{MST}} - L_{\min} - z\,k\,\bar e$$")
    st.markdown(
        r"""
Gepoolt über die Mengen einer Stichprobe ist die Grenze $z^* = \sum (L_{\mathrm{MST}} - L_{\min}) \,/\, \sum k\,\bar e$.

**Literatur.** Gilbert, Pollak: *Steiner minimal trees*, 1968; Chung, Graham: *A new bound for Euclidean Steiner minimal trees*, 1985 (beide aus der Literatur, nur die Aussage in einer Kurzfassung gelesen); Melzak 1961 (nur dem Namen nach, nicht gelesen).
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [Spannbäume: vom Kruskal bis zum Zufallsbaum](https://sebastianhanisch.net/konzepte-spannbaum.html)."
)
