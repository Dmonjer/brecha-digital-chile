"""
Visualizaciones interactivas Plotly (100% locales/offline) con la paleta
morada de la Escuela de Informática y Telecomunicaciones UDP.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

UDP_PURPLE = "#5B2C8D"
UDP_VIOLET = "#7C3AED"
UDP_SOFT = "#C4B5FD"
UDP_INK = "#1E1B4B"
COLOR_ACTUAL = "#64748B"
COLOR_BASE = "#7C3AED"
COLOR_SIM = "#0F9D58"
COLOR_SIM_NEG = "#DC2626"
COLOR_META = "#D95F02"

REGION_COLORS = {
    "Coquimbo": "#D95F02",
    "Valparaíso": "#2B8CBE",
    "Metropolitana": "#1B9E77",
}

CLUSTER_COLORS = {
    "Alta conectividad": "#1B9E77",
    "Conectividad media": "#386CB0",
    "Baja conectividad": "#D95F02",
}


def chart_base_vs_simulada(
    comuna_nombre: str,
    sim_res: dict[str, Any],
    selected_model: str,
    target_rate: float,
    target_label: str,
    horizon_label: str,
) -> go.Figure:
    """Gráfico comparativo: Actual vs Sin cambios vs Simulada (con banda ±RMSE y ambos modelos)."""
    sel = sim_res["sel"]
    tasa_act = sim_res["tasa_actual_2024"]
    sim_color = COLOR_SIM if sel["delta"] >= 0 else COLOR_SIM_NEG

    categorias = [
        "Actual real<br>(2024)",
        f"Escenario {horizon_label}<br>SIN cambios",
        f"Escenario {horizon_label}<br>CON cambios",
    ]
    valores = [tasa_act, sel["base"], sel["sim"]]
    colores = [COLOR_ACTUAL, COLOR_BASE, sim_color]

    # Barras de error asimétricas para la banda ±RMSE en el punto simulado
    err_plus = [0.0, 0.0, sel["band_high"] - sel["sim"]]
    err_minus = [0.0, 0.0, sel["sim"] - sel["band_low"]]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=categorias,
            y=valores,
            marker_color=colores,
            width=0.52,
            text=[f"{v:.1f}" for v in valores],
            textposition="outside",
            textfont=dict(size=15, color=UDP_INK, family="Arial Black"),
            error_y=dict(
                type="data",
                symmetric=False,
                array=err_plus,
                arrayminus=err_minus,
                color=UDP_INK,
                thickness=2,
                width=8,
            ),
            name=selected_model,
            hovertemplate="%{x}<br>Tasa: %{y:.1f} conex./1.000 hab.<extra></extra>",
        )
    )

    # Marcadores de contraste para los otros modelos (ElasticNet vs GBR) en el escenario simulado
    other_model = "ElasticNet (L1+L2)" if selected_model == "Gradient Boosting" else "Gradient Boosting"
    other_pred = sim_res["preds_by_model"][other_model]
    fig.add_trace(
        go.Scatter(
            x=[categorias[1], categorias[2]],
            y=[other_pred["base"], other_pred["sim"]],
            mode="markers+text",
            marker=dict(size=13, color="#F59E0B", symbol="diamond", line=dict(color=UDP_INK, width=1.5)),
            text=[f"{other_pred['base']:.1f}", f"{other_pred['sim']:.1f}"],
            textposition="middle right",
            textfont=dict(size=12, color="#92400E"),
            name=f"Referencia: {other_model}",
            hovertemplate=f"{other_model}: %{{y:.1f}} conex./1.000 hab.<extra></extra>",
        )
    )

    fig.add_hline(
        y=target_rate,
        line_dash="dash",
        line_color=COLOR_META,
        line_width=2.5,
        annotation_text=f"Meta ({target_label}): {target_rate:.1f}",
        annotation_position="top left",
        annotation_font=dict(size=12.5, color=COLOR_META),
    )

    y_max = max(max(valores) + sel["rmse_test"], target_rate, other_pred["sim"]) * 1.18
    fig.update_layout(
        title=dict(
            text=f"{comuna_nombre}: Base vs. Simulación ({selected_model} · banda ±1 RMSE Test = {sel['rmse_test']:.1f})",
            font=dict(size=16, color=UDP_INK),
        ),
        yaxis_title="Conexiones fijas / 1.000 hab.",
        yaxis=dict(range=[0, max(50.0, y_max)], gridcolor="#E5E7EB"),
        xaxis=dict(tickfont=dict(size=13, color=UDP_INK)),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=370,
        margin=dict(l=20, r=20, t=55, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    return fig


def chart_ranking_position(
    df: pd.DataFrame,
    comuna_nombre: str,
    horizon_key: str,
    tasa_actual: float,
    tasa_simulada: float,
    target_rate: float,
    target_label: str,
) -> go.Figure:
    """Ranking de las 105 comunas destacando la posición actual y simulada."""
    col_ref = "conexiones_x1000hab_2026" if horizon_key == "jun_2026" else "conexiones_x1000hab"
    df_s = df.sort_values(col_ref, ascending=True).reset_index(drop=True)
    df_s["pos_x"] = np.arange(1, len(df_s) + 1)

    bar_colors = [
        "#E2D9F3" if n != comuna_nombre else UDP_PURPLE
        for n in df_s["nombre_comuna"]
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=df_s["pos_x"],
            y=df_s[col_ref],
            marker_color=bar_colors,
            name="105 comunas (datos reales)",
            customdata=np.stack([df_s["nombre_comuna"], df_s["region_nombre"], df_s["cluster_kmeans_label"]], axis=-1),
            hovertemplate="<b>%{customdata[0]}</b> (%{customdata[1]})<br>Tasa: %{y:.1f} / 1k<br>Perfil: %{customdata[2]}<extra></extra>",
        )
    )

    # Posición de la comuna actual vs simulada sobre la curva ordenada
    idx_com = df_s.index[df_s["nombre_comuna"] == comuna_nombre][0]
    pos_act = int(df_s.loc[idx_com, "pos_x"])
    rank_act = len(df_s) - pos_act + 1

    # Posición virtual si tuviera tasa_simulada frente a las otras 104 comunas
    others = df_s.loc[df_s["nombre_comuna"] != comuna_nombre, col_ref].values
    n_below = int(np.sum(others < tasa_simulada))
    pos_sim = n_below + 1
    rank_sim = len(df_s) - pos_sim + 1

    fig.add_trace(
        go.Scatter(
            x=[pos_act],
            y=[df_s.loc[idx_com, col_ref]],
            mode="markers+text",
            marker=dict(size=14, color=COLOR_ACTUAL, line=dict(color="white", width=2)),
            text=[f"Real (#{rank_act})"],
            textposition="top center",
            textfont=dict(size=12, color=UDP_INK),
            name=f"{comuna_nombre} real (#{rank_act}/105)",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[pos_sim],
            y=[tasa_simulada],
            mode="markers+text",
            marker=dict(size=16, color=COLOR_SIM if tasa_simulada >= tasa_actual else COLOR_SIM_NEG, symbol="star", line=dict(color=UDP_INK, width=1.2)),
            text=[f"Simulado (#{rank_sim})"],
            textposition="top center",
            textfont=dict(size=12.5, color=UDP_INK),
            name=f"Escenario simulado (#{rank_sim}/105)",
        )
    )

    fig.add_hline(
        y=target_rate,
        line_dash="dash",
        line_color=COLOR_META,
        line_width=2,
        annotation_text=f"Meta ({target_label}): {target_rate:.1f}",
        annotation_position="top left",
        annotation_font=dict(size=12, color=COLOR_META),
    )

    fig.update_layout(
        title=dict(
            text=f"Posición frente a las 105 comunas: del puesto #{rank_act} al #{rank_sim}",
            font=dict(size=15.5, color=UDP_INK),
        ),
        xaxis_title="Comunas ordenadas de menor a mayor conectividad",
        yaxis_title="Conexiones fijas / 1.000 hab.",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=370,
        margin=dict(l=20, r=20, t=55, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    return fig


def chart_local_geo_map(
    df: pd.DataFrame,
    df_geo: pd.DataFrame,
    comuna_nombre: str,
    horizon_key: str,
    zoom_region: str = "Macrozona completa",
) -> go.Figure:
    """Mapa geoespacial 100% offline con antenas locales y centroides comunales."""
    col_ref = "conexiones_x1000hab_2026" if horizon_key == "jun_2026" else "conexiones_x1000hab"

    df_cont_geo = df_geo[(df_geo["lat"] > -34.5) & (df_geo["lon"] > -73.0)]
    df_cont_com = df[(df["lat"] > -34.5) & (df["lon"] > -73.0)].copy()

    if zoom_region == "Gran Santiago (RM)":
        df_cont_geo = df_cont_geo[df_cont_geo["lon"].between(-71.45, -70.25) & df_cont_geo["lat"].between(-34.05, -32.95)]
        df_cont_com = df_cont_com[df_cont_com["lon"].between(-71.45, -70.25) & df_cont_com["lat"].between(-34.05, -32.95)]
    elif zoom_region == "Valparaíso (V)":
        df_cont_geo = df_cont_geo[df_cont_geo["num_region"] == 5]
        df_cont_com = df_cont_com[df_cont_com["num_region"] == 5]
    elif zoom_region == "Coquimbo (IV)":
        df_cont_geo = df_cont_geo[df_cont_geo["num_region"] == 4]
        df_cont_com = df_cont_com[df_cont_com["num_region"] == 4]

    # Submuestra determinista de antenas si hay demasiadas para agilidad instantánea
    if len(df_cont_geo) > 3500:
        df_ant_plot = df_cont_geo.iloc[::4]
    else:
        df_ant_plot = df_cont_geo

    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=df_ant_plot["lon"],
            y=df_ant_plot["lat"],
            mode="markers",
            marker=dict(size=3.5, color="#94A3B8", opacity=0.25),
            name=f"Antenas SUBTEL (muestra local de {len(df_cont_geo):,})",
            hoverinfo="skip",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df_cont_com["lon"],
            y=df_cont_com["lat"],
            mode="markers",
            marker=dict(
                size=np.clip(np.sqrt(df_cont_com["poblacion_2024"]) * 0.045, 8, 24),
                color=df_cont_com[col_ref],
                colorscale="Viridis",
                cmin=10,
                cmax=430,
                colorbar=dict(title="Fijas / 1k hab."),
                line=dict(color="#1E1B4B", width=0.8),
            ),
            customdata=np.stack([
                df_cont_com["nombre_comuna"],
                df_cont_com["region_nombre"],
                df_cont_com[col_ref].round(1),
                df_cont_com["antenas_movil"],
                df_cont_com["cluster_ward_k4_label"],
            ], axis=-1),
            hovertemplate=(
                "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
                "Fijas/1k: %{customdata[2]}<br>"
                "Antenas (1988–2015): %{customdata[3]}<br>"
                "Perfil Ward: %{customdata[4]}<extra></extra>"
            ),
            name="Comunas",
        )
    )

    sel_row = df[df["nombre_comuna"] == comuna_nombre]
    if len(sel_row) > 0 and pd.notna(sel_row["lat"].iloc[0]):
        r0 = sel_row.iloc[0]
        if -34.5 < r0["lat"] and r0["lon"] > -73.0:
            fig.add_trace(
                go.Scatter(
                    x=[r0["lon"]],
                    y=[r0["lat"]],
                    mode="markers+text",
                    marker=dict(size=18, color=COLOR_META, symbol="star", line=dict(color="white", width=1.5)),
                    text=[comuna_nombre],
                    textposition="top center",
                    textfont=dict(size=13, color=UDP_INK),
                    name=f"Seleccionada: {comuna_nombre}",
                )
            )

    fig.update_layout(
        title=dict(
            text="Mapa Territorial Local (100% sin internet · Antenas SUBTEL + Comunas)",
            font=dict(size=15.5, color=UDP_INK),
        ),
        xaxis_title="Longitud (°)",
        yaxis_title="Latitud (°)",
        yaxis=dict(scaleanchor="x", scaleratio=1.15, gridcolor="#F1F5F9"),
        xaxis=dict(gridcolor="#F1F5F9"),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=430,
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    return fig


def chart_comparison_series(
    df_series: pd.DataFrame,
    comuna_a: str,
    comuna_b: str,
) -> go.Figure:
    """Trayectoria longitudinal 2019–Jun 2026 comparando dos comunas vs mediana regional."""
    med = df_series.groupby("anio", as_index=False)["conexiones_x1000hab"].median()
    s_a = df_series[df_series["nombre_comuna"] == comuna_a].sort_values("anio")
    s_b = df_series[df_series["nombre_comuna"] == comuna_b].sort_values("anio")

    x_labels = [str(y) if y != 2026 else "Jun 2026" for y in med["anio"]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_labels,
            y=s_a["conexiones_x1000hab"],
            mode="lines+markers",
            line=dict(color=UDP_PURPLE, width=3.5),
            marker=dict(size=9),
            name=comuna_a,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_labels,
            y=s_b["conexiones_x1000hab"],
            mode="lines+markers",
            line=dict(color=COLOR_META, width=3.5),
            marker=dict(size=9, symbol="square"),
            name=comuna_b,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_labels,
            y=med["conexiones_x1000hab"],
            mode="lines",
            line=dict(color="#64748B", width=2, dash="dash"),
            name="Mediana 105 comunas",
        )
    )

    fig.update_layout(
        title=dict(
            text=f"Evolución Histórica de Internet Fija (2019 – Jun 2026): {comuna_a} vs. {comuna_b}",
            font=dict(size=15.5, color=UDP_INK),
        ),
        xaxis_title="Año (SUBTEL)",
        yaxis_title="Conexiones fijas / 1.000 hab.",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=370,
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    return fig
