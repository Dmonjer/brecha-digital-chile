"""
Motor de datos, simulación ceteris paribus, clustering y evaluación
para la interfaz web local del proyecto:
"Brecha Digital y Calidad de Red en Chile" (UDP Data Science).

Reutiliza los datasets procesados y los modelos serializados en outputs/models/
sin modificar el pipeline original ni inventar datos externos.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = BASE_DIR / "data" / "processed"
MOD_DIR = BASE_DIR / "outputs" / "models"
TAB_DIR = BASE_DIR / "outputs" / "tables"
FIG_DIR = BASE_DIR / "outputs" / "figures"

FEATS_A = [
    "tasa_pobreza_ingresos",
    "tasa_pobreza_multidimensional",
    "delta_pobreza_20_22",
    "log_poblacion",
    "pct_adulto_mayor",
    "razon_dependencia",
    "crecimiento_pob_20_24",
    "log_antenas",
    "operadores_movil",
    "pct_antenas_post2010",
    "reg_coquimbo",
    "reg_valparaiso",
]
FEATS_B = ["fija_2022", "fija_2023", "fija_2024"] + FEATS_A

CLUSTER_COLS = [
    "conexiones_x1000hab",
    "log_antenas",
    "tasa_pobreza_ingresos",
    "log_poblacion",
    "pct_adulto_mayor",
]

BALNEARIOS_SEGUNDA_VIVIENDA = {
    "Algarrobo",
    "Zapallar",
    "Papudo",
    "El Quisco",
    "El Tabo",
    "Santo Domingo",
}

COMUNAS_REZAGADAS_POSTER = [
    "Río Hurtado",
    "María Pinto",
    "Catemu",
    "Isla de Pascua",
]

# Métricas RMSE de prueba independiente (n=21) observadas en outputs/tables/
MODEL_METRICS = {
    "jun_2026": {
        "ElasticNet (L1+L2)": {"rmse_test": 40.53, "rmse_cv": 19.12, "mae_test": 18.06, "mape_test": 7.71, "r2_test": 0.88},
        "Gradient Boosting": {"rmse_test": 32.83, "rmse_cv": 29.76, "mae_test": 21.85, "mape_test": 10.55, "r2_test": 0.92},
        "OLS (Sin penalización)": {"rmse_test": 44.81, "rmse_cv": 18.56, "mae_test": 18.71, "mape_test": 7.71, "r2_test": 0.85},
    },
    "estructural_2024": {
        "ElasticNet (L1+L2)": {"rmse_test": 65.95, "rmse_cv": 53.80, "mae_test": 45.42, "mape_test": 25.30, "r2_test": 0.64},
        "Gradient Boosting": {"rmse_test": 68.40, "rmse_cv": 57.69, "mae_test": 50.57, "mape_test": 38.97, "r2_test": 0.62},
        "OLS (Sin penalización)": {"rmse_test": 65.16, "rmse_cv": 54.90, "mae_test": 47.43, "mape_test": 27.25, "r2_test": 0.65},
    },
}


@dataclass(frozen=True)
class EditableVarSpec:
    """Especificación de cada variable editable en el simulador."""
    key: str
    label: str
    unit: str
    help_text: str
    is_percentage: bool
    min_pct: int
    max_pct: int
    step_pct: int
    range_col: str
    is_integer: bool = False
    only_jun_2026: bool = False


EDITABLE_VARS: list[EditableVarSpec] = [
    EditableVarSpec(
        key="poblacion",
        label="Población comunal",
        unit="hab.",
        help_text="Entra como log1p(población) y actualiza el denominador de antenas por 1.000 hab.",
        is_percentage=False,
        min_pct=-50,
        max_pct=100,
        step_pct=5,
        range_col="poblacion_2024",
        is_integer=True,
    ),
    EditableVarSpec(
        key="pobreza_ingresos",
        label="Pobreza por ingresos",
        unit="%",
        help_text="Tasa SAE CASEN 2022 (%). Limitada entre 0% y 100%.",
        is_percentage=True,
        min_pct=-80,
        max_pct=100,
        step_pct=5,
        range_col="pobreza_ingresos_pct",
    ),
    EditableVarSpec(
        key="pobreza_multidimensional",
        label="Pobreza multidimensional",
        unit="%",
        help_text="Tasa SAE CASEN 2022 (%). Limitada entre 0% y 100%.",
        is_percentage=True,
        min_pct=-80,
        max_pct=100,
        step_pct=5,
        range_col="pobreza_multidim_pct",
    ),
    EditableVarSpec(
        key="pct_adulto_mayor",
        label="Adulto mayor (65+)",
        unit="%",
        help_text="Porcentaje de habitantes de 65 años o más (INE). Limitado entre 0% y 100%.",
        is_percentage=True,
        min_pct=-50,
        max_pct=100,
        step_pct=5,
        range_col="pct_adulto_mayor",
    ),
    EditableVarSpec(
        key="antenas_movil",
        label="Antenas móviles",
        unit="antenas",
        help_text="Cantidad histórica de estaciones base (1988–2015). Recalcula densidad por 1.000 hab.",
        is_percentage=False,
        min_pct=-50,
        max_pct=100,
        step_pct=5,
        range_col="antenas_movil",
        is_integer=True,
    ),
    EditableVarSpec(
        key="fija_2024",
        label="Base fija reciente (2024)",
        unit="conex./1k",
        help_text="Tasa fija observada en 2024 usada como rezago principal en el modelo a Jun 2026.",
        is_percentage=False,
        min_pct=-50,
        max_pct=200,
        step_pct=5,
        range_col="fija_2024",
        only_jun_2026=True,
    ),
]


QUICK_SCENARIOS: dict[str, dict[str, Any]] = {
    "Antenas +100%": {
        "desc": "Duplica las estaciones base móviles de la comuna.",
        "deltas": {"antenas_movil": 100},
    },
    "Pobreza -50%": {
        "desc": "Reduce a la mitad la pobreza por ingresos y multidimensional.",
        "deltas": {"pobreza_ingresos": -50, "pobreza_multidimensional": -50},
    },
    "Población +10%": {
        "desc": "Aumenta la población en 10% manteniendo infraestructura fija.",
        "deltas": {"poblacion": 10},
    },
    "Envejecimiento extremo": {
        "desc": "Eleva en +60% la proporción de adultos mayores (65+).",
        "deltas": {"pct_adulto_mayor": 60},
    },
    "Efecto balneario": {
        "desc": "Simula menor población residente (-40%), más adultos mayores (+35%), más antenas (+50%) y alza en base fija (+60%).",
        "deltas": {
            "poblacion": -40,
            "pct_adulto_mayor": 35,
            "antenas_movil": 50,
            "fija_2024": 60,
        },
    },
}


def _norm_comuna(s: str) -> str:
    s = "".join(
        c for c in unicodedata.normalize("NFD", str(s).lower().strip())
        if unicodedata.category(c) != "Mn"
    )
    s = " ".join(s.replace("-", " ").replace("'", " ").split())
    return {"paiguano": "paihuano", "tiltil": "til til", "llayllay": "llay llay"}.get(s, s)


def load_datasets() -> dict[str, pd.DataFrame]:
    """Carga los datasets procesados y tablas de resultados."""
    df = pd.read_csv(PROC_DIR / "dataset_comunas_con_clusters.csv", encoding="utf-8-sig")
    df = df.drop_duplicates(subset=["cut_comuna"]).sort_values("cut_comuna").reset_index(drop=True)

    # Columnas porcentuales amigables (0-100) y rankings
    df["pobreza_ingresos_pct"] = df["tasa_pobreza_ingresos"] * 100.0
    df["pobreza_multidim_pct"] = df["tasa_pobreza_multidimensional"] * 100.0
    df["rank_2024"] = df["conexiones_x1000hab"].rank(ascending=False, method="min").astype(int)
    df["rank_2026"] = df["conexiones_x1000hab_2026"].rank(ascending=False, method="min").astype(int)
    df["es_balneario"] = df["nombre_comuna"].isin(BALNEARIOS_SEGUNDA_VIVIENDA)
    df["etiqueta_selector"] = df.apply(
        lambda r: f"{r['nombre_comuna']} ({r['region_nombre']})", axis=1
    )

    df_series = pd.read_csv(PROC_DIR / "series_fija_anual_macrozona.csv", encoding="utf-8-sig")
    df_geo = pd.read_csv(PROC_DIR / "antenas_geo_macrozona.csv", encoding="utf-8-sig")

    # Centroides comunales a partir de antenas georreferenciadas locales
    com_coords = df_geo.groupby("comuna_canon", as_index=False)[["lat", "lon"]].median()
    df["comuna_canon"] = df["nombre_comuna"].apply(_norm_comuna)
    df = df.merge(com_coords, on="comuna_canon", how="left")

    tab_trans = pd.read_csv(TAB_DIR / "resultados_regresion_transversal.csv")
    tab_temp = pd.read_csv(TAB_DIR / "resultados_regresion_temporal.csv")
    tab_k = pd.read_csv(TAB_DIR / "clustering_evaluacion_k.csv")
    tab_ward = pd.read_csv(TAB_DIR / "perfiles_clustering_ward_k4.csv")

    return {
        "comunas": df,
        "series": df_series,
        "antenas_geo": df_geo,
        "tab_transversal": tab_trans,
        "tab_temporal": tab_temp,
        "tab_k": tab_k,
        "tab_ward": tab_ward,
    }


def load_models() -> dict[str, Any]:
    """Carga los modelos entrenados (y genera los faltantes si aún no existen en disco)."""
    required_files = [
        "kmeans_model.pkl",
        "scaler_clustering.pkl",
        "modelo_regresion_transversal.pkl",
        "modelo_regresion_temporal.pkl",
        "modelo_gbr_temporal.pkl",
        "modelo_ols_temporal.pkl",
        "modelo_gbr_transversal.pkl",
        "modelo_ols_transversal.pkl",
    ]
    missing = [f for f in required_files if not (MOD_DIR / f).exists()]
    if missing:
        from src.entrenar_modelos_demo import entrenar_modelos_faltantes
        entrenar_modelos_faltantes(force=False)

    km_model = joblib.load(MOD_DIR / "kmeans_model.pkl")
    scaler_cl = joblib.load(MOD_DIR / "scaler_clustering.pkl")

    # Mapa exacto cluster_id -> etiqueta semántica observada en el entrenamiento
    df_ref = pd.read_csv(PROC_DIR / "dataset_comunas_con_clusters.csv", encoding="utf-8-sig")
    km_label_map = (
        df_ref[["cluster_kmeans", "cluster_kmeans_label"]]
        .drop_duplicates()
        .set_index("cluster_kmeans")["cluster_kmeans_label"]
        .to_dict()
    )

    return {
        "kmeans": km_model,
        "scaler_clustering": scaler_cl,
        "kmeans_label_map": km_label_map,
        "models": {
            "jun_2026": {
                "ElasticNet (L1+L2)": joblib.load(MOD_DIR / "modelo_regresion_temporal.pkl"),
                "Gradient Boosting": joblib.load(MOD_DIR / "modelo_gbr_temporal.pkl"),
                "OLS (Sin penalización)": joblib.load(MOD_DIR / "modelo_ols_temporal.pkl"),
            },
            "estructural_2024": {
                "ElasticNet (L1+L2)": joblib.load(MOD_DIR / "modelo_regresion_transversal.pkl"),
                "Gradient Boosting": joblib.load(MOD_DIR / "modelo_gbr_transversal.pkl"),
                "OLS (Sin penalización)": joblib.load(MOD_DIR / "modelo_ols_transversal.pkl"),
            },
        },
    }


def compute_observed_ranges(df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Calcula el rango mínimo y máximo observado en las 105 comunas para validación."""
    ranges = {}
    for spec in EDITABLE_VARS:
        col = spec.range_col
        ranges[spec.key] = (float(df[col].min()), float(df[col].max()))
    ranges["antenas_x1000hab"] = (float(df["antenas_x1000hab"].min()), float(df["antenas_x1000hab"].max()))
    return ranges


def get_actual_editable_values(row: pd.Series) -> dict[str, float]:
    """Extrae los valores reales actuales de las variables editables en unidades humanas."""
    return {
        "poblacion": float(row["poblacion_2024"]),
        "pobreza_ingresos": float(row["pobreza_ingresos_pct"]),
        "pobreza_multidimensional": float(row["pobreza_multidim_pct"]),
        "pct_adulto_mayor": float(row["pct_adulto_mayor"]),
        "antenas_movil": float(row["antenas_movil"]),
        "fija_2024": float(row["fija_2024"]),
    }


def apply_pct_changes(actual: dict[str, float], pct_deltas: dict[str, int | float]) -> dict[str, float]:
    """Aplica cambios porcentuales ceteris paribus respetando cotas físicas y [0, 100]%."""
    sim = {}
    for spec in EDITABLE_VARS:
        base_val = actual[spec.key]
        delta_pct = float(pct_deltas.get(spec.key, 0.0))
        val = base_val * (1.0 + delta_pct / 100.0)
        if spec.is_percentage:
            val = float(np.clip(val, 0.0, 100.0))
        elif spec.is_integer:
            val = float(max(1, round(val)))
        else:
            val = float(max(0.0, val))
        sim[spec.key] = val
    return sim


def build_feature_vectors(row: pd.Series, sim_vals: dict[str, float]) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """
    Construye los vectores de entrada X_A (12 features) y X_B (15 features)
    aplicando exactamente las transformaciones de modelado.py.
    """
    pob_sim = max(1.0, sim_vals["poblacion"])
    ant_sim = max(0.0, sim_vals["antenas_movil"])
    ant_x1000_sim = (ant_sim / pob_sim) * 1000.0

    log_pob_sim = float(np.log1p(pob_sim))
    log_ant_sim = float(np.log1p(ant_x1000_sim))
    pob_ing_prop = float(np.clip(sim_vals["pobreza_ingresos"] / 100.0, 0.0, 1.0))
    pob_md_prop = float(np.clip(sim_vals["pobreza_multidimensional"] / 100.0, 0.0, 1.0))
    am_pct = float(np.clip(sim_vals["pct_adulto_mayor"], 0.0, 100.0))

    feature_map = {
        "fija_2022": float(row["fija_2022"]),
        "fija_2023": float(row["fija_2023"]),
        "fija_2024": float(sim_vals["fija_2024"]),
        "tasa_pobreza_ingresos": pob_ing_prop,
        "tasa_pobreza_multidimensional": pob_md_prop,
        "delta_pobreza_20_22": float(row["delta_pobreza_20_22"]),
        "log_poblacion": log_pob_sim,
        "pct_adulto_mayor": am_pct,
        "razon_dependencia": float(row["razon_dependencia"]),
        "crecimiento_pob_20_24": float(row["crecimiento_pob_20_24"]),
        "log_antenas": log_ant_sim,
        "operadores_movil": float(row["operadores_movil"]),
        "pct_antenas_post2010": float(row["pct_antenas_post2010"]),
        "reg_coquimbo": float(row["reg_coquimbo"]),
        "reg_valparaiso": float(row["reg_valparaiso"]),
    }

    x_a = np.array([[feature_map[c] for c in FEATS_A]], dtype=float)
    x_b = np.array([[feature_map[c] for c in FEATS_B]], dtype=float)

    derived = {
        "antenas_x1000hab": ant_x1000_sim,
        "log_poblacion": log_pob_sim,
        "log_antenas": log_ant_sim,
        "tasa_pobreza_ingresos": pob_ing_prop,
        "pct_adulto_mayor": am_pct,
    }
    return x_a, x_b, derived


def predict_kmeans_profile(
    models_bundle: dict[str, Any],
    tasa_fija_sim: float,
    derived: dict[str, float],
) -> tuple[int, str]:
    """Reclasifica la comuna simulada usando el scaler y K-Means ya entrenados."""
    x_cl = np.array([[
        max(0.0, float(tasa_fija_sim)),
        derived["log_antenas"],
        derived["tasa_pobreza_ingresos"],
        derived["log_poblacion"],
        derived["pct_adulto_mayor"],
    ]], dtype=float)
    x_scaled = models_bundle["scaler_clustering"].transform(x_cl)
    cid = int(models_bundle["kmeans"].predict(x_scaled)[0])
    label = models_bundle["kmeans_label_map"][cid]
    return cid, label


def check_extrapolations(
    sim_vals: dict[str, float],
    derived: dict[str, float],
    observed_ranges: dict[str, tuple[float, float]],
    horizon_key: str,
) -> list[str]:
    """Detecta qué variables simuladas salen del rango observado en las 105 comunas."""
    warnings_list = []
    for spec in EDITABLE_VARS:
        if spec.only_jun_2026 and horizon_key != "jun_2026":
            continue
        vmin, vmax = observed_ranges[spec.key]
        val = sim_vals[spec.key]
        if val < vmin - 1e-6 or val > vmax + 1e-6:
            if spec.is_integer:
                warnings_list.append(
                    f"**{spec.label}** ({val:,.0f} {spec.unit}) sale del rango observado ({vmin:,.0f} – {vmax:,.0f})."
                )
            else:
                warnings_list.append(
                    f"**{spec.label}** ({val:.1f} {spec.unit}) sale del rango observado ({vmin:.1f} – {vmax:.1f})."
                )

    ant_min, ant_max = observed_ranges["antenas_x1000hab"]
    ant_sim = derived["antenas_x1000hab"]
    if ant_sim < ant_min - 1e-6 or ant_sim > ant_max + 1e-6:
        warnings_list.append(
            f"**Densidad de antenas** ({ant_sim:.2f} / 1k hab.) sale del rango observado ({ant_min:.2f} – {ant_max:.2f})."
        )
    return warnings_list


def run_simulation(
    row: pd.Series,
    pct_deltas: dict[str, int | float],
    horizon_key: str,
    selected_model_name: str,
    target_rate: float,
    models_bundle: dict[str, Any],
    observed_ranges: dict[str, tuple[float, float]],
) -> dict[str, Any]:
    """Ejecuta simulación ceteris paribus completa para una comuna."""
    actual = get_actual_editable_values(row)
    sim_vals = apply_pct_changes(actual, pct_deltas)

    x_a_base, x_b_base, _ = build_feature_vectors(row, actual)
    x_a_sim, x_b_sim, derived_sim = build_feature_vectors(row, sim_vals)

    x_base = x_b_base if horizon_key == "jun_2026" else x_a_base
    x_sim = x_b_sim if horizon_key == "jun_2026" else x_a_sim

    model_dict = models_bundle["models"][horizon_key]
    preds_by_model: dict[str, dict[str, float]] = {}

    for m_name, pipe in model_dict.items():
        raw_base = float(pipe.predict(x_base)[0])
        raw_sim = float(pipe.predict(x_sim)[0])
        # Tasa física no negativa
        pred_base = max(0.0, raw_base)
        pred_sim = max(0.0, raw_sim)
        rmse_test = MODEL_METRICS[horizon_key][m_name]["rmse_test"]
        preds_by_model[m_name] = {
            "base": pred_base,
            "sim": pred_sim,
            "raw_sim": raw_sim,
            "delta": pred_sim - pred_base,
            "band_low": max(0.0, pred_sim - rmse_test),
            "band_high": pred_sim + rmse_test,
            "rmse_test": rmse_test,
        }

    sel_pred = preds_by_model[selected_model_name]

    # Tasa actual de referencia según vista
    tasa_actual_2024 = float(row["conexiones_x1000hab"])
    tasa_actual_2026 = float(row["conexiones_x1000hab_2026"])
    tasa_actual_ref = tasa_actual_2024

    pob_actual = actual["poblacion"]
    pob_sim = sim_vals["poblacion"]

    conex_actuales_2024 = float(row["conexiones_prom2024"])
    conex_actuales_2026 = float(row["conexiones_recientes"])
    conex_esp_sin_cambios = sel_pred["base"] * pob_actual / 1000.0
    conex_esp_sim = sel_pred["sim"] * pob_sim / 1000.0
    conex_meta_sim = float(target_rate) * pob_sim / 1000.0
    brecha_conex = conex_meta_sim - conex_esp_sim

    # Lectura aritmética cuando varía la población (stock actual constante)
    stock_ref = conex_actuales_2024
    tasa_aritmetica = (stock_ref / pob_sim) * 1000.0
    tasa_arit_base = tasa_actual_2024

    # Reasignación de cluster K-Means
    cluster_base_id = int(row["cluster_kmeans"])
    cluster_base_label = str(row["cluster_kmeans_label"])
    cluster_sim_id, cluster_sim_label = predict_kmeans_profile(
        models_bundle, sel_pred["sim"], derived_sim
    )

    extrapolations = check_extrapolations(sim_vals, derived_sim, observed_ranges, horizon_key)

    return {
        "actual": actual,
        "sim_vals": sim_vals,
        "derived_sim": derived_sim,
        "tasa_actual_2024": tasa_actual_2024,
        "tasa_actual_2026": tasa_actual_2026,
        "tasa_actual_ref": tasa_actual_ref,
        "preds_by_model": preds_by_model,
        "sel": sel_pred,
        "conex_actuales_2024": conex_actuales_2024,
        "conex_actuales_2026": conex_actuales_2026,
        "conex_esp_sin_cambios": conex_esp_sin_cambios,
        "conex_esp_sim": conex_esp_sim,
        "conex_meta_sim": conex_meta_sim,
        "brecha_conex": brecha_conex,
        "tasa_aritmetica": tasa_aritmetica,
        "tasa_arit_base": tasa_arit_base,
        "stock_ref": stock_ref,
        "cluster_base_id": cluster_base_id,
        "cluster_base_label": cluster_base_label,
        "cluster_sim_id": cluster_sim_id,
        "cluster_sim_label": cluster_sim_label,
        "cluster_changed": cluster_sim_label != cluster_base_label,
        "extrapolations": extrapolations,
        "was_clipped_negative": sel_pred["raw_sim"] < 0.0,
    }
