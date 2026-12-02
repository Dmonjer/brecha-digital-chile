"""
Script auxiliar para serializar los modelos complementarios del proyecto
(Gradient Boosting y OLS) manteniendo exactamente el mismo split,
preprocesamiento e hiperparámetros definidos en src/modelado.py.

No sobrescribe los modelos ya serializados (kmeans_model.pkl,
scaler_clustering.pkl, modelo_regresion_transversal.pkl y
modelo_regresion_temporal.pkl), sino que completa los faltantes para
la interfaz local.

Ejecutar con: py -3 src/entrenar_modelos_demo.py
"""
import io
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = BASE_DIR / "data" / "processed"
MOD_DIR = BASE_DIR / "outputs" / "models"
MOD_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42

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


def cargar_base_modelado() -> pd.DataFrame:
    """Carga el dataset maestro con el orden exacto usado en modelado.py."""
    df = pd.read_csv(PROC_DIR / "dataset_comunas_chile.csv", encoding="utf-8-sig")
    df = df.drop_duplicates(subset=["cut_comuna"]).sort_values("cut_comuna").reset_index(drop=True)
    df_series = pd.read_csv(PROC_DIR / "series_fija_anual_macrozona.csv", encoding="utf-8-sig")

    piv = df_series.pivot(index="cut_comuna", columns="anio", values="conexiones_x1000hab").reset_index()
    piv.columns = ["cut_comuna"] + [f"fija_{c}" for c in piv.columns[1:]]
    df = df.merge(piv, on="cut_comuna", how="left")

    df["log_poblacion"] = np.log1p(df["poblacion_2024"])
    df["log_antenas"] = np.log1p(df["antenas_x1000hab"])
    df["reg_coquimbo"] = (df["num_region"] == 4).astype(float)
    df["reg_valparaiso"] = (df["num_region"] == 5).astype(float)
    return df


def _make_gbr_pipe() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", GradientBoostingRegressor(
            n_estimators=80,
            max_depth=2,
            learning_rate=0.05,
            subsample=0.8,
            random_state=RANDOM_SEED,
        )),
    ])


def _make_ols_pipe() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LinearRegression()),
    ])


def evaluar_y_guardar(nombre: str, pipe: Pipeline, X: np.ndarray, y: np.ndarray,
                      idx_tr: np.ndarray, idx_te: np.ndarray, out_path: Path, fit: bool = True):
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    scoring = ("neg_mean_absolute_error", "neg_root_mean_squared_error", "r2")
    res_cv = cross_validate(pipe, X[idx_tr], y[idx_tr], cv=cv, scoring=scoring)
    if fit:
        pipe.fit(X[idx_tr], y[idx_tr])
        joblib.dump(pipe, out_path)
    y_pred = pipe.predict(X[idx_te])
    print(
        f"  {nombre:26s} | CV RMSE={-res_cv['test_neg_root_mean_squared_error'].mean():5.2f} "
        f"| Test MAE={mean_absolute_error(y[idx_te], y_pred):5.2f} "
        f"| Test RMSE={root_mean_squared_error(y[idx_te], y_pred):5.2f} "
        f"| Test MAPE={mean_absolute_percentage_error(y[idx_te], y_pred)*100:5.2f}% "
        f"| Test R²={r2_score(y[idx_te], y_pred):5.3f}"
    )


def entrenar_modelos_faltantes(force: bool = True):
    df = cargar_base_modelado()
    idx_all = np.arange(len(df))
    idx_tr, idx_te = train_test_split(
        idx_all, test_size=0.20, random_state=RANDOM_SEED, stratify=df["num_region"].values
    )

    XA = df[FEATS_A].values
    yA = df["conexiones_x1000hab"].values
    XB = df[FEATS_B].values
    yB = df["conexiones_x1000hab_2026"].values

    print("Verificando modelos existentes y completando modelos de la demo...")
    en_A = joblib.load(MOD_DIR / "modelo_regresion_transversal.pkl")
    en_B = joblib.load(MOD_DIR / "modelo_regresion_temporal.pkl")

    print("\n[Tarea A: Explicación Estructural 2024]")
    evaluar_y_guardar("ElasticNetCV (cargado)", en_A, XA, yA, idx_tr, idx_te, MOD_DIR / "modelo_regresion_transversal.pkl", fit=False)

    ols_A_path = MOD_DIR / "modelo_ols_transversal.pkl"
    if force or not ols_A_path.exists():
        evaluar_y_guardar("OLS (guardado)", _make_ols_pipe(), XA, yA, idx_tr, idx_te, ols_A_path, fit=True)

    gbr_A_path = MOD_DIR / "modelo_gbr_transversal.pkl"
    if force or not gbr_A_path.exists():
        evaluar_y_guardar("GradientBoosting (guard.)", _make_gbr_pipe(), XA, yA, idx_tr, idx_te, gbr_A_path, fit=True)

    print("\n[Tarea B: Proyección Temporal Jun 2026]")
    evaluar_y_guardar("ElasticNetCV (cargado)", en_B, XB, yB, idx_tr, idx_te, MOD_DIR / "modelo_regresion_temporal.pkl", fit=False)

    ols_B_path = MOD_DIR / "modelo_ols_temporal.pkl"
    if force or not ols_B_path.exists():
        evaluar_y_guardar("OLS (guardado)", _make_ols_pipe(), XB, yB, idx_tr, idx_te, ols_B_path, fit=True)

    gbr_B_path = MOD_DIR / "modelo_gbr_temporal.pkl"
    if force or not gbr_B_path.exists():
        evaluar_y_guardar("GradientBoosting (guard.)", _make_gbr_pipe(), XB, yB, idx_tr, idx_te, gbr_B_path, fit=True)

    print("\nModelos disponibles en outputs/models/:")
    for p in sorted(MOD_DIR.glob("*.pkl")):
        print(f"  - {p.name} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    entrenar_modelos_faltantes(force=True)
