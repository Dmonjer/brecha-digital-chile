"""
Interfaz Web Local (Feria de Proyectos UDP):
"Brecha Digital y Calidad de Red en Chile"

Simulador interactivo ceteris paribus para 105 comunas (Coquimbo, Valparaíso y RM).
Ejecutar con: streamlit run app.py  (o py -3 -m streamlit run app.py)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# Asegura importación limpia de src/ sin importar desde dónde se ejecute
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.charts_demo import (  # noqa: E402
    chart_base_vs_simulada,
    chart_comparison_series,
    chart_local_geo_map,
    chart_ranking_position,
)
from src.demo_engine import (  # noqa: E402
    BALNEARIOS_SEGUNDA_VIVIENDA,
    COMUNAS_REZAGADAS_POSTER,
    EDITABLE_VARS,
    MODEL_METRICS,
    QUICK_SCENARIOS,
    compute_observed_ranges,
    get_actual_editable_values,
    load_datasets,
    load_models,
    run_simulation,
)

# ============================================================
# CONFIGURACIÓN DE PÁGINA Y ESTILOS UDP (PALETA MORADA)
# ============================================================
st.set_page_config(
    page_title="Brecha Digital Chile · Simulador UDP",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.1rem;
        padding-bottom: 2rem;
        max-width: 1380px;
    }
    .udp-banner {
        background: linear-gradient(120deg, #3B1E68 0%, #5B2C8D 55%, #7C3AED 100%);
        color: #FFFFFF;
        padding: 1.1rem 1.5rem;
        border-radius: 14px;
        margin-bottom: 0.9rem;
        box-shadow: 0 6px 18px rgba(59, 30, 104, 0.18);
    }
    .udp-banner h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #FFFFFF;
    }
    .udp-banner p {
        margin: 0.3rem 0 0 0;
        font-size: 1.02rem;
        color: #EDE9FE;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1.5px solid #DDD6FE;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        box-shadow: 0 2px 6px rgba(91, 44, 141, 0.06);
        height: 100%;
    }
    .kpi-title {
        font-size: 0.84rem;
        font-weight: 700;
        color: #5B2C8D;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 800;
        color: #1E1B4B;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.88rem;
        color: #475569;
        margin-top: 0.2rem;
    }
    .gap-box-deficit {
        background: #FEF2F2;
        border-left: 6px solid #DC2626;
        border-radius: 10px;
        padding: 0.9rem 1.15rem;
        margin: 0.6rem 0;
    }
    .gap-box-surplus {
        background: #ECFDF5;
        border-left: 6px solid #0F9D58;
        border-radius: 10px;
        padding: 0.9rem 1.15rem;
        margin: 0.6rem 0;
    }
    .cluster-alert {
        background: linear-gradient(90deg, #F5F3FF 0%, #EDE9FE 100%);
        border: 2px solid #7C3AED;
        border-radius: 12px;
        padding: 0.85rem 1.1rem;
        margin: 0.5rem 0;
        font-size: 1.02rem;
        font-weight: 700;
        color: #3B1E68;
    }
    .honesty-footer {
        background: #F3EEFA;
        border: 1px solid #DDD6FE;
        border-radius: 10px;
        padding: 0.7rem 1rem;
        font-size: 0.88rem;
        color: #312E81;
        margin-top: 0.8rem;
    }
    .pipe-step {
        background: #FFFFFF;
        border-top: 5px solid #5B2C8D;
        border-radius: 10px;
        padding: 0.9rem;
        border-left: 1px solid #E5E7EB;
        border-right: 1px solid #E5E7EB;
        border-bottom: 1px solid #E5E7EB;
        height: 100%;
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"] {
        font-size: 1.03rem;
        font-weight: 700;
        padding: 0.6rem 1.1rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ============================================================
# CACHÉ DE DATOS Y MODELOS (CARGA INSTANTÁNEA)
# ============================================================
@st.cache_data(show_spinner=False)
def get_cached_datasets():
    return load_datasets()


@st.cache_resource(show_spinner=False)
def get_cached_models():
    return load_models()


datasets = get_cached_datasets()
models_bundle = get_cached_models()
df_com = datasets["comunas"]
df_series = datasets["series"]
df_geo = datasets["antenas_geo"]
observed_ranges = compute_observed_ranges(df_com)

COMUNA_LIST = df_com["nombre_comuna"].tolist()
DEFAULT_COMUNA = "Río Hurtado" if "Río Hurtado" in COMUNA_LIST else COMUNA_LIST[0]


# ============================================================
# GESTIÓN DE ESTADO DE SESIÓN Y CALLBACKS
# ============================================================
def _slider_key(var_key: str) -> str:
    return f"sim_delta_{var_key}"


def _challenge_key(var_key: str) -> str:
    return f"chal_delta_{var_key}"


def init_session_state():
    defaults = {
        "selected_comuna": DEFAULT_COMUNA,
        "horizon_choice": "Jun 2026 (Proyección real 2022–2024)",
        "model_choice": "Gradient Boosting",
        "preset_target_var": "antenas_movil",
        "goal_mode": "Mediana macrozona",
        "goal_comuna": "Las Condes" if "Las Condes" in COMUNA_LIST else COMUNA_LIST[0],
        "goal_manual": 215.0,
        "comp_comuna_a": "Río Hurtado" if "Río Hurtado" in COMUNA_LIST else COMUNA_LIST[0],
        "comp_comuna_b": "Algarrobo" if "Algarrobo" in COMUNA_LIST else COMUNA_LIST[-1],
        "chal_comuna": "Río Hurtado" if "Río Hurtado" in COMUNA_LIST else COMUNA_LIST[0],
        "chal_alias": "Visitante 1",
        "chal_board": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    for spec in EDITABLE_VARS:
        if _slider_key(spec.key) not in st.session_state:
            st.session_state[_slider_key(spec.key)] = 0
        if _challenge_key(spec.key) not in st.session_state:
            st.session_state[_challenge_key(spec.key)] = 0


def reset_sim_sliders():
    for spec in EDITABLE_VARS:
        st.session_state[_slider_key(spec.key)] = 0


def reset_single_slider(var_key: str):
    st.session_state[_slider_key(var_key)] = 0


def apply_preset_to_selected_var(pct_shift: int):
    var_key = st.session_state["preset_target_var"]
    spec = next(s for s in EDITABLE_VARS if s.key == var_key)
    cur = int(st.session_state[_slider_key(var_key)])
    new_val = int(np.clip(cur + pct_shift, spec.min_pct, spec.max_pct))
    st.session_state[_slider_key(var_key)] = new_val


def apply_quick_scenario(scenario_name: str):
    reset_sim_sliders()
    deltas = QUICK_SCENARIOS[scenario_name]["deltas"]
    for var_key, val in deltas.items():
        spec = next(s for s in EDITABLE_VARS if s.key == var_key)
        st.session_state[_slider_key(var_key)] = int(np.clip(val, spec.min_pct, spec.max_pct))


def select_comuna_and_reset(comuna_name: str):
    st.session_state["selected_comuna"] = comuna_name
    reset_sim_sliders()


def reset_challenge_sliders():
    for spec in EDITABLE_VARS:
        st.session_state[_challenge_key(spec.key)] = 0


def select_challenge_comuna(comuna_name: str):
    st.session_state["chal_comuna"] = comuna_name
    reset_challenge_sliders()


def reset_entire_demo():
    st.session_state["selected_comuna"] = DEFAULT_COMUNA
    st.session_state["horizon_choice"] = "Jun 2026 (Proyección real 2022–2024)"
    st.session_state["model_choice"] = "Gradient Boosting"
    st.session_state["preset_target_var"] = "antenas_movil"
    st.session_state["goal_mode"] = "Mediana macrozona"
    st.session_state["goal_comuna"] = "Las Condes" if "Las Condes" in COMUNA_LIST else COMUNA_LIST[0]
    st.session_state["goal_manual"] = 215.0
    st.session_state["comp_comuna_a"] = "Río Hurtado" if "Río Hurtado" in COMUNA_LIST else COMUNA_LIST[0]
    st.session_state["comp_comuna_b"] = "Algarrobo" if "Algarrobo" in COMUNA_LIST else COMUNA_LIST[-1]
    st.session_state["chal_comuna"] = DEFAULT_COMUNA
    st.session_state["chal_alias"] = "Visitante 1"
    st.session_state["chal_board"] = []
    reset_sim_sliders()
    reset_challenge_sliders()


init_session_state()


def fmt_val(val: float, spec_key: str) -> str:
    if spec_key in ("poblacion", "antenas_movil"):
        return f"{val:,.0f}".replace(",", ".")
    if spec_key in ("pobreza_ingresos", "pobreza_multidimensional", "pct_adulto_mayor"):
        return f"{val:.1f}%"
    return f"{val:.1f}"


def fmt_int(val: float) -> str:
    return f"{val:,.0f}".replace(",", ".")


# ============================================================
# ENCABEZADO SUPERIOR PERSISTENTE (FERIA UDP)
# ============================================================
top_col1, top_col2 = st.columns([5.5, 1.3])
with top_col1:
    st.markdown(
        """
        <div class="udp-banner">
            <h1>📡 Brecha Digital y Calidad de Red en Chile</h1>
            <p>Simulador interactivo comunal · 105 comunas (Coquimbo, Valparaíso y RM) ·
            <strong>Solo Internet Fija</strong> (Red móvil: próximamente) · Escuela de Informática y Telecomunicaciones UDP</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with top_col2:
    st.write("")
    st.button(
        "🔄 Reiniciar demo",
        on_click=reset_entire_demo,
        width="stretch",
        type="primary",
        help="Deja toda la aplicación en su estado inicial para el siguiente visitante.",
    )
    st.caption("📶 Red móvil: **próximamente**\n(solo antenas 1988–2015 como contexto)")


# ============================================================
# PESTAÑAS PRINCIPALES
# ============================================================
tab_sim, tab_chal, tab_comp, tab_how = st.tabs([
    "🎛️ Simulador «¿Y si...?»",
    "🏆 Modo Desafío",
    "⚖️ Comparar Comunas",
    "🧠 Cómo funciona",
])


# ============================================================
# TAB 1: SIMULADOR PRINCIPAL
# ============================================================
with tab_sim:
    # --- Fila 1: Selector buscable + comunas sugeridas del póster ---
    sel_col1, sel_col2 = st.columns([2.2, 3.2])
    with sel_col1:
        st.selectbox(
            "🔍 Elige o escribe una comuna (105 disponibles):",
            options=COMUNA_LIST,
            key="selected_comuna",
            on_change=reset_sim_sliders,
            format_func=lambda c: f"{c} — {df_com.loc[df_com['nombre_comuna'] == c, 'region_nombre'].iloc[0]}",
        )
    with sel_col2:
        st.markdown("**Comunas destacadas del póster (clic para cargar):**")
        qcols = st.columns(5)
        featured = COMUNAS_REZAGADAS_POSTER + ["Algarrobo"]
        for i, cname in enumerate(featured):
            if cname in COMUNA_LIST:
                icon = "🏖️" if cname == "Algarrobo" else "🎯"
                qcols[i].button(
                    f"{icon} {cname}",
                    key=f"qpick_{cname}",
                    on_click=select_comuna_and_reset,
                    args=(cname,),
                    width="stretch",
                )

    row = df_com[df_com["nombre_comuna"] == st.session_state["selected_comuna"]].iloc[0]

    # --- Aviso de balneario si corresponde ---
    if bool(row["es_balneario"]):
        st.info(
            f"🏖️ **Nota metodológica — Balneario costero ({row['nombre_comuna']}):** "
            "Esta comuna pertenece al grupo de 6 balnearios de Valparaíso (Algarrobo, Zapallar, Papudo, "
            "El Quisco, El Tabo y Santo Domingo). Sus conexiones por cada 1.000 habitantes se **sobrestiman** "
            "por segundas viviendas y población flotante estacional.",
            icon="ℹ️",
        )

    # --- Horizonte y Modelo ---
    h_col1, h_col2, h_col3 = st.columns([1.9, 1.8, 2.3])
    with h_col1:
        horizon_choice = st.radio(
            "📅 Escenario temporal disponible:",
            options=[
                "Jun 2026 (Proyección real 2022–2024)",
                "2024 (Modelo estructural sin rezagos)",
            ],
            key="horizon_choice",
            horizontal=False,
            help=(
                "Las series reales de SUBTEL terminan en Junio 2026 y el modelo usa rezagos fijos (2022–2024), "
                "por lo que no existen datos para proyectar Dic 2026 ni 2027."
            ),
        )
    horizon_key = "jun_2026" if "Jun 2026" in horizon_choice else "estructural_2024"
    horizon_short = "Jun 2026" if horizon_key == "jun_2026" else "2024 (Estructural)"

    with h_col2:
        selected_model = st.radio(
            "🤖 Modelo predictivo:",
            options=["Gradient Boosting", "ElasticNet (L1+L2)"],
            key="model_choice",
            horizontal=False,
            help=(
                "En Jun 2026: Gradient Boosting (RMSE Test = 32,8 · R² = 0,92) y ElasticNet (RMSE Test = 40,5 · R² = 0,88). "
                "En 2024 sin rezagos: ElasticNet (RMSE = 66,0 · R² = 0,64)."
            ),
        )
    with h_col3:
        st.selectbox(
            "🎯 Meta de referencia para calcular brecha:",
            options=["Mediana macrozona", "Otra comuna", "Valor manual"],
            key="goal_mode",
        )
        if st.session_state["goal_mode"] == "Mediana macrozona":
            col_med = "conexiones_x1000hab_2026" if horizon_key == "jun_2026" else "conexiones_x1000hab"
            target_rate = float(df_com[col_med].median())
            target_label = f"Mediana {horizon_short}"
        elif st.session_state["goal_mode"] == "Otra comuna":
            g_com = st.selectbox("Comuna meta:", options=COMUNA_LIST, key="goal_comuna")
            col_med = "conexiones_x1000hab_2026" if horizon_key == "jun_2026" else "conexiones_x1000hab"
            target_rate = float(df_com.loc[df_com["nombre_comuna"] == g_com, col_med].iloc[0])
            target_label = g_com
        else:
            target_rate = float(
                st.number_input(
                    "Meta manual (conex./1.000 hab.):",
                    min_value=10.0,
                    max_value=600.0,
                    step=5.0,
                    key="goal_manual",
                )
            )
            target_label = "Meta manual"

    if horizon_key == "jun_2026":
        st.caption(
            "⏳ **Sobre horizontes futuros (Dic 2026 / 2027):** El modelo temporal del proyecto predice únicamente **Junio 2026** "
            "a partir de rezagos fijos 2022–2024 y covariables (las series SUBTEL terminan en Jun 2026); no se extrapolan años posteriores. "
            "Si quieres ver cómo influyen pobreza, población y antenas sin el peso de los rezagos históricos, cambia al escenario **2024 (Modelo estructural)**."
        )
    else:
        st.caption(
            "🧱 **Escenario Estructural 2024 (Tarea A):** Modela la conectividad esperada únicamente con variables socioeconómicas, "
            "demográficas y de infraestructura móvil (sin rezagos 2022–2024), permitiendo observar con claridad el efecto ceteris paribus de pobreza, población y antenas."
        )

    # --- Strip de Situación Actual de la Comuna ---
    rank_show = int(row["rank_2026"]) if horizon_key == "jun_2026" else int(row["rank_2024"])
    st.markdown(
        f"### 📍 Situación actual: **{row['nombre_comuna']}** ({row['region_nombre']})"
    )
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-title">Conectividad Fija Real</div>
            <div class="kpi-value">{row['conexiones_x1000hab']:.1f} <span style="font-size:0.95rem;font-weight:600;">/ 1k hab. (2024)</span></div>
            <div class="kpi-sub">Jun 2026 real: <strong>{row['conexiones_x1000hab_2026']:.1f}</strong> / 1k · {fmt_int(row['conexiones_recientes'])} conex.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    k2.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-title">Ranking en Macrozona</div>
            <div class="kpi-value">#{rank_show} <span style="font-size:1rem;font-weight:600;">de 105</span></div>
            <div class="kpi-sub">En {horizon_short} · Población: {fmt_int(row['poblacion_2024'])} hab.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    k3.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-title">Perfil Territorial</div>
            <div class="kpi-value" style="font-size:1.2rem;margin-top:0.2rem;">{row['cluster_kmeans_label']}</div>
            <div class="kpi-sub">Ward k=4: <strong>{row['cluster_ward_k4_label']}</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    k4.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-title">Infraestructura y Red Móvil</div>
            <div class="kpi-value">{int(row['antenas_movil'])} <span style="font-size:0.95rem;font-weight:600;">antenas ({row['antenas_x1000hab']:.2f}/1k)</span></div>
            <div class="kpi-sub">📶 Red móvil (tráfico/planes): <strong>próximamente</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("📋 Ver todas las variables reales que entran al modelo en esta comuna", expanded=False):
        v1, v2, v3 = st.columns(3)
        v1.markdown(
            f"""
            **Socioeconómico (CASEN 2020/2022)**
            - Pobreza por ingresos 2022: **{row['pobreza_ingresos_pct']:.2f}%**
            - Pobreza multidimensional 2022: **{row['pobreza_multidim_pct']:.2f}%**
            - Δ Pobreza 2020→2022: **{row['delta_pobreza_20_22']:+.2f} pp**
            """
        )
        v2.markdown(
            f"""
            **Demografía (INE)**
            - Población 2024: **{fmt_int(row['poblacion_2024'])} hab.**
            - Adulto mayor (65+): **{row['pct_adulto_mayor']:.2f}%**
            - Razón de dependencia: **{row['razon_dependencia']:.1f}** / 100 activos
            - Crecimiento pob. 2020–24: **{row['crecimiento_pob_20_24']:+.2f}%**
            """
        )
        v3.markdown(
            f"""
            **Conectividad e Infraestructura (SUBTEL)**
            - Fija 2022 / 2023 / 2024: **{row['fija_2022']:.1f}** / **{row['fija_2023']:.1f}** / **{row['fija_2024']:.1f}**
            - Antenas (1988–2015): **{int(row['antenas_movil'])}** ({row['antenas_x1000hab']:.2f}/1k)
            - Operadores móviles (grupos): **{int(row['operadores_movil'])}**
            - % Antenas ≥ 2010: **{row['pct_antenas_post2010']:.1f}%**
            """
        )

    st.divider()

    # ============================================================
    # COLUMNAS DEL SIMULADOR: CONTROLES (IZQ) vs RESULTADOS (DER)
    # ============================================================
    left_col, right_col = st.columns([1.02, 1.25], gap="large")

    with left_col:
        st.subheader("🎚️ Panel «¿Y si...?» (cambios relativos)")

        # Escenarios rápidos
        st.markdown("**Escenarios rápidos (1 clic):**")
        sc_cols = st.columns(3)
        sc_names = list(QUICK_SCENARIOS.keys())
        for idx_s, sc_name in enumerate(sc_names):
            sc_cols[idx_s % 3].button(
                sc_name,
                key=f"sc_btn_{idx_s}",
                on_click=apply_quick_scenario,
                args=(sc_name,),
                help=QUICK_SCENARIOS[sc_name]["desc"],
                width="stretch",
            )
        sc_cols[2].button(
            "↩️ Reiniciar todo",
            key="btn_reset_all_vars",
            on_click=reset_sim_sliders,
            width="stretch",
        )

        # Presets rápidos (+10%, +25%, -10%) sobre variable elegida
        active_specs = [
            s for s in EDITABLE_VARS
            if (not s.only_jun_2026) or (horizon_key == "jun_2026")
        ]
        if st.session_state["preset_target_var"] not in [s.key for s in active_specs]:
            st.session_state["preset_target_var"] = active_specs[0].key

        p_col1, p_col2, p_col3, p_col4 = st.columns([2.1, 0.8, 0.8, 0.8])
        with p_col1:
            st.selectbox(
                "Aplicar ajuste rápido a:",
                options=[s.key for s in active_specs],
                key="preset_target_var",
                format_func=lambda k: next(s.label for s in EDITABLE_VARS if s.key == k),
                label_visibility="collapsed",
            )
        p_col2.button("+10%", key="preset_p10", on_click=apply_preset_to_selected_var, args=(10,), width="stretch")
        p_col3.button("+25%", key="preset_p25", on_click=apply_preset_to_selected_var, args=(25,), width="stretch")
        p_col4.button("-10%", key="preset_m10", on_click=apply_preset_to_selected_var, args=(-10,), width="stretch")

        st.write("")
        actual_vals = get_actual_editable_values(row)

        for spec in active_specs:
            base_val = actual_vals[spec.key]
            cur_delta = int(st.session_state[_slider_key(spec.key)])
            sim_val = base_val * (1.0 + cur_delta / 100.0)
            if spec.is_percentage:
                sim_val = float(np.clip(sim_val, 0.0, 100.0))
            elif spec.is_integer:
                sim_val = float(max(1, round(sim_val)))

            lbl_row_l, lbl_row_r = st.columns([3.8, 0.7])
            with lbl_row_l:
                badge = f"**{cur_delta:+d}%**" if cur_delta != 0 else "0%"
                st.markdown(
                    f"**{spec.label}**: {fmt_val(base_val, spec.key)} → **{fmt_val(sim_val, spec.key)}** ({badge})",
                    help=spec.help_text,
                )
            with lbl_row_r:
                st.button(
                    "↺",
                    key=f"rst_{spec.key}",
                    on_click=reset_single_slider,
                    args=(spec.key,),
                    help=f"Reiniciar {spec.label}",
                    width="stretch",
                )

            st.slider(
                label=f"Variación % {spec.label}",
                min_value=spec.min_pct,
                max_value=spec.max_pct,
                step=spec.step_pct,
                key=_slider_key(spec.key),
                format="%d%%",
                label_visibility="collapsed",
            )

    # --- Ejecutar simulación en vivo ---
    pct_deltas = {spec.key: st.session_state[_slider_key(spec.key)] for spec in EDITABLE_VARS}
    sim_res = run_simulation(
        row=row,
        pct_deltas=pct_deltas,
        horizon_key=horizon_key,
        selected_model_name=selected_model,
        target_rate=target_rate,
        models_bundle=models_bundle,
        observed_ranges=observed_ranges,
    )

    with right_col:
        st.subheader(f"📊 Escenario {horizon_short}: si todo lo demás se mantiene")
        sel = sim_res["sel"]
        delta_val = sel["delta"]
        arrow = "▲" if delta_val > 0.05 else ("▼" if delta_val < -0.05 else "▶")
        delta_color = "#0F9D58" if delta_val > 0.05 else ("#DC2626" if delta_val < -0.05 else "#475569")

        # 3 tarjetas principales: (a) Actual, (b) Sin cambios, (c) Con cambios + Δ grande
        m1, m2, m3 = st.columns(3)
        m1.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-title">(a) Actual real (2024)</div>
                <div class="kpi-value">{sim_res['tasa_actual_2024']:.1f}</div>
                <div class="kpi-sub">conex./1.000 hab.<br>Jun 2026 real: {sim_res['tasa_actual_2026']:.1f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        m2.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-title">(b) Proyectada SIN cambios</div>
                <div class="kpi-value">{sel['base']:.1f}</div>
                <div class="kpi-sub">{selected_model}<br>{fmt_int(sim_res['conex_esp_sin_cambios'])} conex. esperadas</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        m3.markdown(
            f"""
            <div class="kpi-card" style="border-color:{delta_color};border-width:2px;">
                <div class="kpi-title">(c) Proyectada CON cambios</div>
                <div class="kpi-value" style="color:{delta_color};">{sel['sim']:.1f} <span style="font-size:1.15rem;">({arrow} {delta_val:+.1f})</span></div>
                <div class="kpi-sub">Banda ±RMSE Test: <strong>{sel['band_low']:.1f} – {sel['band_high']:.1f}</strong><br>{fmt_int(sim_res['conex_esp_sim'])} conex. esperadas</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Respuesta central: ¿hacen falta más conexiones fijas?
        brecha = sim_res["brecha_conex"]
        if brecha > 0:
            st.markdown(
                f"""
                <div class="gap-box-deficit">
                    <div style="font-size:1.18rem;font-weight:800;color:#991B1B;">
                        ⚠️ Faltarían {fmt_int(brecha)} conexiones fijas para llegar a la meta ({target_label}: {target_rate:.1f}/1k)
                    </div>
                    <div style="font-size:0.93rem;color:#7F1D1D;margin-top:0.2rem;">
                        Conexiones esperadas en el escenario: <strong>{fmt_int(sim_res['conex_esp_sim'])}</strong> ·
                        Conexiones necesarias para la meta (pob. {fmt_int(sim_res['sim_vals']['poblacion'])}): <strong>{fmt_int(sim_res['conex_meta_sim'])}</strong>.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="gap-box-surplus">
                    <div style="font-size:1.18rem;font-weight:800;color:#065F46;">
                        ✅ Sobran {fmt_int(abs(brecha))} conexiones fijas sobre la meta ({target_label}: {target_rate:.1f}/1k)
                    </div>
                    <div style="font-size:0.93rem;color:#064E3B;margin-top:0.2rem;">
                        Conexiones esperadas en el escenario: <strong>{fmt_int(sim_res['conex_esp_sim'])}</strong> ·
                        Meta requerida (pob. {fmt_int(sim_res['sim_vals']['poblacion'])}): <strong>{fmt_int(sim_res['conex_meta_sim'])}</strong>.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Mostrar ambos modelos (Gradient Boosting y ElasticNet)
        en_p = sim_res["preds_by_model"]["ElasticNet (L1+L2)"]
        gb_p = sim_res["preds_by_model"]["Gradient Boosting"]
        c_mod1, c_mod2 = st.columns(2)
        c_mod1.caption(
            f"🔹 **Gradient Boosting**: {gb_p['base']:.1f} → **{gb_p['sim']:.1f}** ({gb_p['delta']:+.1f}) · Rango ±{gb_p['rmse_test']:.1f}"
        )
        c_mod2.caption(
            f"🔸 **ElasticNet (L1+L2)**: {en_p['base']:.1f} → **{en_p['sim']:.1f}** ({en_p['delta']:+.1f}) · Rango ±{en_p['rmse_test']:.1f}"
        )

        # Doble lectura si se movió la Población
        if pct_deltas["poblacion"] != 0:
            st.markdown("**👥 Efecto Población — Dos lecturas:**")
            dcol1, dcol2 = st.columns(2)
            dcol1.info(
                f"**(a) Lectura del modelo ({selected_model})**\n\n"
                f"Tasa asociada: **{sel['sim']:.1f}** / 1k hab. ({sel['delta']:+.1f})\n\n"
                f"Refleja asociación estadística entre escala urbana y mayor penetración.",
            )
            arit_delta = sim_res["tasa_aritmetica"] - sim_res["tasa_arit_base"]
            dcol2.warning(
                f"**(b) Lectura aritmética (stock 2024 constante)**\n\n"
                f"Tasa recalculada: **{sim_res['tasa_aritmetica']:.1f}** / 1k hab. ({arit_delta:+.1f})\n\n"
                f"Divide {fmt_int(sim_res['stock_ref'])} conexiones fijas actuales entre {fmt_int(sim_res['sim_vals']['poblacion'])} hab.",
            )

        # Alerta de reasignación de perfil (K-Means)
        if sim_res["cluster_changed"]:
            st.markdown(
                f"""
                <div class="cluster-alert">
                    🎉 ¡Tu comuna cambió de perfil! Según K-Means pasó de
                    <u>{sim_res['cluster_base_label']}</u> → <u>{sim_res['cluster_sim_label']}</u>.
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Validaciones de extrapolación / cota negativa
        if sim_res["was_clipped_negative"]:
            st.warning(
                "El modelo lineal arrojó un valor negativo fuera de rango físico; se acotó a **0,0 conex./1.000 hab.**",
                icon="⚠️",
            )
        if sim_res["extrapolations"]:
            st.warning(
                "⚠️ **Advertencia de extrapolación (fuera del rango observado en las 105 comunas):**\n- "
                + "\n- ".join(sim_res["extrapolations"]),
                icon="⚠️",
            )

    # --- Visualizaciones debajo ---
    st.markdown("### 📈 Visualizaciones del escenario")
    vtab1, vtab2, vtab3 = st.tabs([
        "📊 Base vs. Simulada",
        "🏅 Posición en las 105 comunas",
        "🗺️ Mapa territorial local (sin internet)",
    ])
    with vtab1:
        st.plotly_chart(
            chart_base_vs_simulada(
                row["nombre_comuna"], sim_res, selected_model, target_rate, target_label, horizon_short
            ),
            width="stretch",
        )
    with vtab2:
        st.plotly_chart(
            chart_ranking_position(
                df_com,
                row["nombre_comuna"],
                horizon_key,
                sim_res["tasa_actual_2024"],
                sel["sim"],
                target_rate,
                target_label,
            ),
            width="stretch",
        )
    with vtab3:
        zoom_opt = st.radio(
            "Vista del mapa local:",
            options=["Macrozona completa", "Gran Santiago (RM)", "Valparaíso (V)", "Coquimbo (IV)"],
            horizontal=True,
        )
        st.plotly_chart(
            chart_local_geo_map(df_com, df_geo, row["nombre_comuna"], horizon_key, zoom_opt),
            width="stretch",
        )
        st.caption(
            "Nota insular: Isla de Pascua (4 antenas · 138,4 fijas/1k en 2024 · 283,3 en Jun 2026) y "
            "Juan Fernández (3 antenas · 135,0 fijas/1k en 2024) están fuera de escala continental."
        )

    st.markdown(
        f"""
        <div class="honesty-footer">
            ⚖️ <strong>Escenario {horizon_short}: si todo lo demás se mantiene.</strong>
            Simulación basada en un modelo predictivo; muestra asociaciones estadísticas, no causalidad garantizada.
            Catastro móvil histórico SUBTEL (1988–2015); <strong>Red móvil: próximamente</strong>.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# TAB 2: MODO DESAFÍO (GAMIFICACIÓN)
# ============================================================
with tab_chal:
    st.subheader("🏆 Desafío de Feria: ¡Lleva una comuna rezagada hasta la mediana regional!")
    st.markdown(
        "Elige una de las comunas rezagadas del póster, ajusta sus variables con un **presupuesto máximo de 250% acumulados** "
        "(suma de |Δ%|) y registra tu resultado en el ranking de la sesión."
    )

    ch_top1, ch_top2 = st.columns([2.2, 2.8])
    with ch_top1:
        st.selectbox(
            "Comuna del desafío:",
            options=COMUNAS_REZAGADAS_POSTER + [c for c in COMUNA_LIST if c not in COMUNAS_REZAGADAS_POSTER],
            key="chal_comuna",
            on_change=reset_challenge_sliders,
        )
        st.markdown("**Sugeridas del póster:**")
        s_cols = st.columns(4)
        for i, cname in enumerate(COMUNAS_REZAGADAS_POSTER):
            s_cols[i].button(
                cname,
                key=f"ch_pick_{cname}",
                on_click=select_challenge_comuna,
                args=(cname,),
                width="stretch",
            )

    with ch_top2:
        chal_horizon = st.radio(
            "Modo de evaluación del desafío:",
            options=[
                "2024 (Modelo estructural ElasticNet — recomendado para palancas sociales/antenas)",
                "Jun 2026 (Proyección ElasticNet — incluye Base fija 2024)",
            ],
            key="chal_mode_radio",
        )
        ch_hkey = "estructural_2024" if "2024" in chal_horizon else "jun_2026"
        col_meta_ch = "conexiones_x1000hab" if ch_hkey == "estructural_2024" else "conexiones_x1000hab_2026"
        ch_meta = float(df_com[col_meta_ch].median())

    ch_row = df_com[df_com["nombre_comuna"] == st.session_state["chal_comuna"]].iloc[0]
    ch_specs = [s for s in EDITABLE_VARS if (not s.only_jun_2026) or (ch_hkey == "jun_2026")]
    ch_actual = get_actual_editable_values(ch_row)

    ch_l, ch_r = st.columns([1.05, 1.15], gap="large")
    with ch_l:
        st.markdown("#### Tus intervenciones:")
        for spec in ch_specs:
            bval = ch_actual[spec.key]
            dval = int(st.session_state[_challenge_key(spec.key)])
            sval = bval * (1.0 + dval / 100.0)
            if spec.is_percentage:
                sval = float(np.clip(sval, 0.0, 100.0))
            elif spec.is_integer:
                sval = float(max(1, round(sval)))
            st.markdown(f"**{spec.label}**: {fmt_val(bval, spec.key)} → **{fmt_val(sval, spec.key)}** ({dval:+d}%)")
            st.slider(
                f"Desafío {spec.label}",
                min_value=spec.min_pct,
                max_value=spec.max_pct,
                step=spec.step_pct,
                key=_challenge_key(spec.key),
                format="%d%%",
                label_visibility="collapsed",
            )
        st.button("↩️ Reiniciar intento", on_click=reset_challenge_sliders)

    ch_deltas = {s.key: st.session_state[_challenge_key(s.key)] for s in ch_specs}
    budget_used = sum(abs(v) for v in ch_deltas.values())
    budget_limit = 250

    ch_res = run_simulation(
        row=ch_row,
        pct_deltas=ch_deltas,
        horizon_key=ch_hkey,
        selected_model_name="ElasticNet (L1+L2)",
        target_rate=ch_meta,
        models_bundle=models_bundle,
        observed_ranges=observed_ranges,
    )
    ch_rate = ch_res["sel"]["sim"]
    closeness = max(0.0, 100.0 - abs(ch_rate - ch_meta) / ch_meta * 100.0)
    if ch_rate >= ch_meta:
        closeness = min(100.0, 90.0 + max(0.0, (budget_limit - budget_used) / budget_limit) * 10.0)
    over_budget = budget_used > budget_limit
    final_score = round(closeness * (0.65 if over_budget else 1.0), 1)

    with ch_r:
        b1, b2, b3 = st.columns(3)
        b1.metric("Tu tasa simulada", f"{ch_rate:.1f} / 1k", delta=f"{ch_res['sel']['delta']:+.1f}")
        b2.metric("Meta (Mediana)", f"{ch_meta:.1f} / 1k", delta=f"{ch_rate - ch_meta:+.1f} vs meta")
        b3.metric("Puntaje", f"{final_score:.1f} / 100")

        st.progress(min(1.0, budget_used / budget_limit))
        if over_budget:
            st.error(f"Presupuesto excedido: **{budget_used}% / {budget_limit}%** (penalización aplicada al puntaje).")
        else:
            st.success(f"Presupuesto usado: **{budget_used}% / {budget_limit}%**")

        if ch_rate >= ch_meta and not over_budget:
            st.balloons()
            st.success(f"🎉 ¡Meta lograda! Llevaste a **{ch_row['nombre_comuna']}** hasta la mediana regional.")

        if ch_res["cluster_changed"]:
            st.info(f"🔄 Cambió de perfil K-Means: **{ch_res['cluster_base_label']} → {ch_res['cluster_sim_label']}**")

        reg_col1, reg_col2 = st.columns([2.2, 1.3])
        with reg_col1:
            st.text_input("Tu nombre o alias:", key="chal_alias")
        with reg_col2:
            st.write("")
            if st.button("🏅 Registrar intento", type="primary", width="stretch"):
                st.session_state["chal_board"].append({
                    "Participante": st.session_state["chal_alias"] or "Anónimo",
                    "Comuna": ch_row["nombre_comuna"],
                    "Tasa lograda": round(ch_rate, 1),
                    "Meta": round(ch_meta, 1),
                    "Presupuesto (%)": int(budget_used),
                    "Puntaje": final_score,
                })

        st.markdown("#### 🏅 Ranking de la sesión (solo en memoria)")
        if st.session_state["chal_board"]:
            df_board = (
                pd.DataFrame(st.session_state["chal_board"])
                .sort_values(["Puntaje", "Presupuesto (%)"], ascending=[False, True])
                .reset_index(drop=True)
            )
            df_board.index = df_board.index + 1
            st.dataframe(df_board, width="stretch")
        else:
            st.caption("Aún no hay intentos registrados en esta sesión. ¡Sé el primero!")


# ============================================================
# TAB 3: MODO COMPARACIÓN (DOS COMUNAS LADO A LADO)
# ============================================================
with tab_comp:
    st.subheader("⚖️ Comparación de Comunas Lado a Lado")
    cc1, cc2 = st.columns(2)
    with cc1:
        com_a = st.selectbox("Comuna A:", options=COMUNA_LIST, key="comp_comuna_a")
    with cc2:
        com_b = st.selectbox("Comuna B:", options=COMUNA_LIST, key="comp_comuna_b")

    ra = df_com[df_com["nombre_comuna"] == com_a].iloc[0]
    rb = df_com[df_com["nombre_comuna"] == com_b].iloc[0]

    med_26 = float(df_com["conexiones_x1000hab_2026"].median())
    col_a, col_b = st.columns(2, gap="large")
    for col_ui, r_side, tag in [(col_a, ra, "Comuna A"), (col_b, rb, "Comuna B")]:
        with col_ui:
            comp_sim = run_simulation(
                row=r_side,
                pct_deltas={},
                horizon_key="jun_2026",
                selected_model_name="Gradient Boosting",
                target_rate=med_26,
                models_bundle=models_bundle,
                observed_ranges=observed_ranges,
            )
            pred_en_side = comp_sim["preds_by_model"]["ElasticNet (L1+L2)"]["base"]
            pred_gb_side = comp_sim["preds_by_model"]["Gradient Boosting"]["base"]
            gap_side = (med_26 - float(r_side["conexiones_x1000hab_2026"])) * float(r_side["poblacion_2026"]) / 1000.0
            gap_txt = f"Faltan {fmt_int(gap_side)} conex." if gap_side > 0 else f"Supera por {fmt_int(abs(gap_side))} conex."
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-title">{tag} · {r_side['region_nombre']}</div>
                    <div class="kpi-value">{r_side['nombre_comuna']}</div>
                    <div class="kpi-sub">
                        <strong>Fija 2024:</strong> {r_side['conexiones_x1000hab']:.1f} / 1k (#{int(r_side['rank_2024'])}/105)<br>
                        <strong>Fija Jun 2026:</strong> {r_side['conexiones_x1000hab_2026']:.1f} / 1k (#{int(r_side['rank_2026'])}/105) · {gap_txt}<br>
                        <strong>Proyección Jun 2026 (ElasticNet / GBR):</strong> {pred_en_side:.1f} / {pred_gb_side:.1f}<br>
                        <strong>Población 2024:</strong> {fmt_int(r_side['poblacion_2024'])} hab.<br>
                        <strong>Pobreza ingresos / multidim.:</strong> {r_side['pobreza_ingresos_pct']:.1f}% / {r_side['pobreza_multidim_pct']:.1f}%<br>
                        <strong>Adulto mayor (65+):</strong> {r_side['pct_adulto_mayor']:.1f}%<br>
                        <strong>Antenas móviles (1988–2015):</strong> {int(r_side['antenas_movil'])} ({r_side['antenas_x1000hab']:.2f}/1k · {int(r_side['operadores_movil'])} operadores)<br>
                        <strong>Perfil K-Means / Ward:</strong> {r_side['cluster_kmeans_label']} · {r_side['cluster_ward_k4_label']}<br>
                        <strong>Red móvil (tráfico):</strong> próximamente
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if bool(r_side["es_balneario"]):
                st.caption("🏖️ Balneario costero: tasa influida por segundas viviendas.")

    st.write("")
    st.plotly_chart(chart_comparison_series(df_series, com_a, com_b), width="stretch")


# ============================================================
# TAB 4: CÓMO FUNCIONA (RESUMEN VISUAL Y HONESTIDAD METODOLÓGICA)
# ============================================================
with tab_how:
    st.subheader("🧠 Cómo funciona el proyecto (CRISP-DM)")
    p1, p2, p3, p4 = st.columns(4)
    p1.markdown(
        """
        <div class="pipe-step">
            <h4 style="color:#5B2C8D;margin-top:0;">1. Datos oficiales</h4>
            <p><strong>105 comunas</strong> (11,3M hab.) de Coquimbo, Valparaíso y RM:</p>
            <ul>
                <li><strong>SUBTEL:</strong> Conexiones fijas 2019–Jun 2026 y 13.823 antenas (1988–2015).</li>
                <li><strong>INE:</strong> Población y % adulto mayor (65+).</li>
                <li><strong>CASEN:</strong> Pobreza ingresos y multidimensional.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
    p2.markdown(
        """
        <div class="pipe-step">
            <h4 style="color:#5B2C8D;margin-top:0;">2. Preparación</h4>
            <ul>
                <li>Integración desde fuentes crudas con <strong>0 nulos</strong>.</li>
                <li>Sin proxies sintéticos ni fuga de datos.</li>
                <li>Homologación de operadores en 5 grupos reales.</li>
                <li>División estratificada por región: <strong>80% Train (84) / 20% Test (21)</strong>.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
    p3.markdown(
        """
        <div class="pipe-step">
            <h4 style="color:#5B2C8D;margin-top:0;">3. Modelos</h4>
            <ul>
                <li><strong>Clustering:</strong> K-Means (k=3) + Jerárquico Ward (k=4), que detecta 6 balnearios costeros.</li>
                <li><strong>Proyección Jun 2026:</strong> ElasticNetCV y Gradient Boosting desde rezagos 2022–2024 + covariables.</li>
                <li><strong>Explicación 2024:</strong> ElasticNetCV sin rezagos.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
    p4.markdown(
        """
        <div class="pipe-step">
            <h4 style="color:#5B2C8D;margin-top:0;">4. Validación</h4>
            <ul>
                <li><strong>Proyección Jun 2026:</strong> GBR Test RMSE = <strong>32,83</strong> (R² = <strong>0,92</strong>); ElasticNet RMSE = <strong>40,53</strong> (R² = <strong>0,88</strong>, MAPE = <strong>7,7%</strong>).</li>
                <li><strong>OLS (sin penal.):</strong> RMSE sube a 44,81 (R² = 0,85).</li>
                <li><strong>Transversal 2024:</strong> ElasticNet MAE = 45,42 (R² = 0,64) vs Referencia mediana (89,20).</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    st.markdown("### 📊 Métricas oficiales reproducidas (Test independiente n=21 y CV 5-Fold)")
    tcol1, tcol2 = st.columns(2)
    with tcol1:
        st.markdown("**Tarea B · Proyección a Junio 2026**")
        df_tb = datasets["tab_temporal"][["Modelo", "CV_RMSE", "Test_MAE", "Test_RMSE", "Test_MAPE_pct", "Test_R2"]].copy()
        df_tb.columns = ["Modelo", "CV RMSE", "Test MAE", "Test RMSE", "Test MAPE (%)", "Test R²"]
        st.dataframe(df_tb.round(2), width="stretch", hide_index=True)
    with tcol2:
        st.markdown("**Tarea A · Explicación Estructural 2024 (sin rezagos)**")
        df_ta = datasets["tab_transversal"][["Modelo", "CV_RMSE", "Test_MAE", "Test_RMSE", "Test_MAPE_pct", "Test_R2"]].copy()
        df_ta.columns = ["Modelo", "CV RMSE", "Test MAE", "Test RMSE", "Test MAPE (%)", "Test R²"]
        st.dataframe(df_ta.round(2), width="stretch", hide_index=True)

    st.markdown("### 🧩 Perfiles Jerárquicos Ward (k=4)")
    df_tw = datasets["tab_ward"].copy()
    df_tw["tasa_pobreza_ingresos"] = (df_tw["tasa_pobreza_ingresos"] * 100).round(1)
    df_tw.columns = [
        "Perfil Ward (k=4)", "N° Comunas", "Fijas / 1k hab.", "Antenas / 1k hab.",
        "Pobreza Ingresos (%)", "Población Media", "% Adulto Mayor (65+)"
    ]
    st.dataframe(df_tw.round(2), width="stretch", hide_index=True)

    st.markdown(
        """
        ### 🔍 Honestidad metodológica y limitaciones
        1. **Asociación estadística, no causalidad:** El simulador muestra qué predicen los modelos entrenados bajo el supuesto *ceteris paribus* ("si todo lo demás se mantiene").
        2. **Por qué no se simula Dic 2026 ni 2027:** El modelo de proyección usa rezagos fijos (2022–2024) para predecir Junio 2026 y no tiene una variable temporal de entrada; además, los datos oficiales de SUBTEL incluidos en el repositorio llegan hasta Junio 2026.
        3. **Efecto segundas viviendas en 6 balnearios:** En *Algarrobo, Zapallar, Papudo, El Quisco, El Tabo y Santo Domingo*, dividir conexiones fijas por población residente sobrestima la conectividad real por población flotante estacional.
        4. **Solo internet fija · Red móvil próximamente:** Las bases comunales móviles de SUBTEL disponibles aquí corresponden solo al catastro histórico de antenas (1988–2015, pre-5G), sin series comunales de conexiones o tráfico móvil.
        """
    )
