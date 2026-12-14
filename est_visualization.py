"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben.

Gleiche Maßstäbe in x und y (`scaleanchor`, nur bei automatischem Bereich): sonst wären 120°-Winkel nicht als solche zu sehen."""

import numpy as np
import plotly.graph_objects as go

import est_algorithm as A
import est_constants as C

COLOR_HEUR = "#4c78a8"


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.2), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def _equal_axes(fig):
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def _edge_trace(nodes, edges, color, name, dash=None, width=3):
    xs, ys = [], []
    for a, b in edges:
        xs += [nodes[a][0], nodes[b][0], None]
        ys += [nodes[a][1], nodes[b][1], None]
    return go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=width, dash=dash), name=name, hoverinfo="skip")


def build_tree(points, mst_edges=None, steiner=None, heur=None, height=380, show_angles=True):
    """Punkte, MST (rot gestrichelt), kürzester Baum (grün, mit Steinerpunkten in Orange und 120°-Marken) und optional der Baum der Heuristik (blau gepunktet).

    `steiner` und `heur` sind `est_algorithm.Tree`."""
    fig = go.Figure()
    pts = [tuple(p) for p in points]
    if mst_edges is not None:
        fig.add_trace(_edge_trace(pts, mst_edges, C.COLOR_MST, "MST (nur Terminals)", dash="dash", width=2))
    if heur is not None:
        fig.add_trace(_edge_trace(heur.nodes, heur.edges, COLOR_HEUR, "Heuristik", dash="dot", width=3))
    if steiner is not None:
        fig.add_trace(_edge_trace(steiner.nodes, steiner.edges, C.COLOR_STEINER, "Steinerbaum", width=4))
    fig.add_trace(go.Scatter(
        x=[p[0] for p in pts], y=[p[1] for p in pts], mode="markers+text", text=[str(i + 1) for i in range(len(pts))], textposition="top center",
        marker=dict(size=11, color=C.COLOR_POINT), name="Terminals", hovertemplate="Terminal %{text}: (%{x:.3f} | %{y:.3f})<extra></extra>",
    ))
    for tree, label in ((steiner, "Steinerpunkt"), (heur, "Steinerpunkt (Heuristik)")):
        if tree is not None and tree.n_steiner:
            sp = tree.steiner_points
            fig.add_trace(go.Scatter(
                x=[p[0] for p in sp], y=[p[1] for p in sp], mode="markers", name=label,
                marker=dict(size=12, color=C.COLOR_STEINERPUNKT, symbol="diamond" if tree is steiner else "diamond-open", line=dict(width=1.5, color="#333")),
                hovertemplate=label + ": (%{x:.3f} | %{y:.3f})<extra></extra>",
            ))
    if show_angles and steiner is not None:
        for k in range(steiner.n_terminals, len(steiner.nodes)):
            c = steiner.nodes[k]
            nb = [b if a == k else a for a, b in steiner.edges if k in (a, b)]
            if len(nb) == 3:
                # Marke am ersten Steinerpunkt mit drei Kanten (jeder Steinerpunkt des kürzesten Baums hat 3 × 120°; `check_tree` prüft es für alle)
                fig.add_annotation(x=c[0], y=c[1], text="3 × 120°", showarrow=False, yshift=-16, font=dict(size=11, color="#7a5200"))
                break
    return _equal_axes(_base(fig, height))


def build_triangle(view):
    """Gleichschenkliges Dreieck mit MST (zwei Schenkel) und dem Baum über den Steinerpunkt (falls vorhanden)."""
    pts = view["points"]
    fig = go.Figure()
    fig.add_trace(_edge_trace(pts, view["mst_edges"], C.COLOR_MST, f"MST, Länge {view['mst']:.4f}".replace(".", ","), dash="dash", width=2))
    if view["point"] is not None:
        p = view["point"]
        nodes = list(pts) + [p]
        fig.add_trace(_edge_trace(nodes, [(0, 3), (1, 3), (2, 3)], C.COLOR_STEINER, f"Steinerbaum, Länge {view['steiner']:.4f}".replace(".", ","), width=4))
        fig.add_trace(go.Scatter(x=[p[0]], y=[p[1]], mode="markers", name="Steinerpunkt", marker=dict(size=12, color=C.COLOR_STEINERPUNKT, symbol="diamond", line=dict(width=1.5, color="#333"))))
    fig.add_trace(go.Scatter(x=[q[0] for q in pts], y=[q[1] for q in pts], mode="markers+text", text=["A", "B", "C"], textposition="top center", marker=dict(size=11, color=C.COLOR_POINT), name="Terminals"))
    return _equal_axes(_base(fig, 330))


def build_v_curve(xs, ys, x_now, y_now, xtitle, ref_lines=(), height=300):
    """Kurve V über einem Maß (Winkel oder Seitenverhältnis), der gewählte Wert markiert, Bezugslinien (Wert, Beschriftung) gestrichelt."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(xs), y=list(ys), mode="lines", line=dict(color=C.COLOR_LINE, width=3), name="V", hovertemplate="%{x}: V = %{y:.4f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[x_now], y=[y_now], mode="markers", marker=dict(size=13, color=C.COLOR_STEINERPUNKT, line=dict(width=1.5, color="#333")), name="gewählt"))
    for value, label in ref_lines:
        fig.add_hline(y=value, line=dict(color="gray", dash="dot", width=1), annotation_text=label, annotation_position="bottom right")
    fig.update_xaxes(title_text=xtitle)
    fig.update_yaxes(title_text="V = Steinerbaum ÷ MST")
    return _base(fig, height)


def build_melzak(view, points):
    """Melzak-Konstruktion für vier Punkte: gleichseitige Dreiecke über zwei Paaren, die beiden Spitzen und ihre Verbindung (= Länge des Baums)."""
    fig = go.Figure()
    for i, (a, b, apex) in enumerate(view["triangles"]):
        fig.add_trace(go.Scatter(x=[a[0], b[0], apex[0], a[0]], y=[a[1], b[1], apex[1], a[1]], mode="lines", line=dict(color="rgba(150,150,150,0.8)", width=1.5, dash="dot"),
                                 name="gleichseitiges Dreieck", legendgroup="tri", showlegend=i == 0, hoverinfo="skip"))
    f0, f1 = view["final"]
    fig.add_trace(go.Scatter(x=[f0[0], f1[0]], y=[f0[1], f1[1]], mode="lines", line=dict(color=C.COLOR_LINE, width=3), name=f"Strecke zwischen den Spitzen = Länge {view['length']:.4f}".replace(".", ",")))
    pts = [tuple(p) for p in points]
    fig.add_trace(go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], mode="markers+text", text=[str(i + 1) for i in range(len(pts))], textposition="top center", marker=dict(size=11, color=C.COLOR_POINT), name="Terminals"))
    return _equal_axes(_base(fig, 360))


def build_histogram(v, label, lines=((C.SQ3 / 2, "√3/2 = 0,866"), (1.0, "MST (V = 1)")), height=300):
    """Verteilung von V über die Mengen einer Stichprobe, mit den Bezugslinien."""
    v = np.asarray(v, dtype=float)
    fig = go.Figure(go.Histogram(x=v, xbins=dict(start=0.84, end=1.0001, size=0.005), marker_color=C.COLOR_STEINER, name=label, hovertemplate="V %{x}: %{y} Mengen<extra></extra>"))
    for value, text in lines:
        fig.add_vline(x=value, line=dict(color="gray", dash="dot", width=1.5), annotation_text=text, annotation_position="top")
    fig.update_xaxes(title_text="V = Steinerbaum ÷ MST", range=[0.84, 1.005])
    fig.update_yaxes(title_text="Zahl der Mengen")
    return _base(fig, height)


def build_chain_eps(rows):
    """Mittel von V über der Störung ε (mit ±Standardfehler)."""
    xs = [r["eps"] for r in rows]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=[r["mean"] for r in rows], mode="lines+markers", line=dict(color=C.COLOR_LINE, width=3),
                             error_y=dict(type="data", array=[r["se"] for r in rows], visible=True), name="Mittel V",
                             hovertemplate="ε = %{x}: V = %{y:.4f}<extra></extra>"))
    fig.add_hline(y=C.SQ3 / 2, line=dict(color="gray", dash="dot", width=1), annotation_text="√3/2", annotation_position="bottom right")
    fig.update_xaxes(title_text="Störung ε (Einheit: Länge einer Kettenkante)")
    fig.update_yaxes(title_text="V = Steinerbaum ÷ MST")
    return _base(fig)


def build_surcharge(zs, shares, pooled, z_now):
    """Anteil der Mengen, in denen sich der Steinerbaum nach Zuschlag noch lohnt, und gepoolte Ersparnis nach Zuschlag, über dem Zuschlag."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(zs), y=[100 * s for s in shares], mode="lines", line=dict(color=C.COLOR_STEINER, width=3), name="Anteil der Mengen mit Ersparnis nach Zuschlag (%)"))
    fig.add_trace(go.Scatter(x=list(zs), y=list(pooled), mode="lines", line=dict(color=C.COLOR_LINE, width=3, dash="dash"), name="gepoolte Ersparnis nach Zuschlag (%)"))
    fig.add_vline(x=z_now, line=dict(color=C.COLOR_STEINERPUNKT, width=2))
    fig.add_hline(y=0, line=dict(color="gray", width=1))
    fig.update_xaxes(title_text="Zuschlag je Steinerpunkt (% der mittleren MST-Kante)")
    fig.update_yaxes(title_text="%")
    return _base(fig)


def tree_valid(tree) -> list:
    """Dünne Hülle: Prüfer für die App (leere Liste = in Ordnung)."""
    return A.check_tree(tree)
