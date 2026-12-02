"""
Prueba rápida del motor de la demo y de la interfaz Streamlit.
Verifica que:
  1. Se cargan los datasets procesados (105 comunas) y todos los modelos .pkl.
  2. Los modelos reproducen las métricas del póster (ElasticNet y Gradient Boosting).
  3. Cada una de las 105 comunas produce predicciones válidas en ambos horizontes y modelos.
  4. Las validaciones (cotas 0-100%, extrapolación, lectura aritmética vs modelo, K-Means) funcionan.
  5. La app Streamlit (app.py) renderiza sin excepciones mediante AppTest.

Ejecutar con: py -3 tests/test_demo.py
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.demo_engine import (  # noqa: E402
    FEATS_B,
    QUICK_SCENARIOS,
    compute_observed_ranges,
    load_datasets,
    load_models,
    run_simulation,
)


def test_modelos_y_105_comunas():
    ds = load_datasets()
    mb = load_models()
    df = ds["comunas"]
    ranges = compute_observed_ranges(df)

    assert len(df) == 105, f"Se esperaban 105 comunas, hay {len(df)}"
    assert len(ds["series"]) == 840, f"Se esperaban 840 filas de serie, hay {len(ds['series'])}"
    assert len(ds["antenas_geo"]) > 13000, "Se esperaban >13.000 antenas geolocalizadas"

    # Verificar reproducción de métricas del póster en el Test Set (n=21)
    idx_all = np.arange(len(df))
    _, idx_te = train_test_split(
        idx_all, test_size=0.20, random_state=42, stratify=df["num_region"].values
    )
    X_te = df[FEATS_B].values[idx_te]
    y_te = df["conexiones_x1000hab_2026"].values[idx_te]

    pred_en = mb["models"]["jun_2026"]["ElasticNet (L1+L2)"].predict(X_te)
    pred_gb = mb["models"]["jun_2026"]["Gradient Boosting"].predict(X_te)

    rmse_en = root_mean_squared_error(y_te, pred_en)
    r2_en = r2_score(y_te, pred_en)
    rmse_gb = root_mean_squared_error(y_te, pred_gb)
    r2_gb = r2_score(y_te, pred_gb)

    assert abs(rmse_en - 40.53) < 0.2, f"ElasticNet RMSE Test inesperado: {rmse_en:.2f}"
    assert abs(r2_en - 0.875) < 0.01, f"ElasticNet R2 Test inesperado: {r2_en:.3f}"
    assert abs(rmse_gb - 32.83) < 0.2, f"GBR RMSE Test inesperado: {rmse_gb:.2f}"
    assert abs(r2_gb - 0.918) < 0.01, f"GBR R2 Test inesperado: {r2_gb:.3f}"

    med_2026 = float(df["conexiones_x1000hab_2026"].median())
    med_2024 = float(df["conexiones_x1000hab"].median())

    # Predicción sin errores en las 105 comunas para ambos horizontes y modelos
    for _, row in df.iterrows():
        for hkey, meta in [("jun_2026", med_2026), ("estructural_2024", med_2024)]:
            for mname in ["Gradient Boosting", "ElasticNet (L1+L2)"]:
                res = run_simulation(row, {}, hkey, mname, meta, mb, ranges)
                assert np.isfinite(res["sel"]["sim"]), f"NaN/Inf en {row['nombre_comuna']} ({hkey}, {mname})"
                assert res["sel"]["sim"] >= 0.0, f"Tasa negativa en {row['nombre_comuna']}"
                assert abs(res["sel"]["delta"]) < 1e-9, "Delta sin cambios debe ser 0"

    # Validar cotas porcentuales [0, 100], extrapolación, escenarios y lectura aritmética
    rio = df[df["nombre_comuna"] == "Río Hurtado"].iloc[0]
    res_ext = run_simulation(
        rio,
        {"pobreza_ingresos": 1000, "poblacion": 200},
        "estructural_2024",
        "ElasticNet (L1+L2)",
        med_2024,
        mb,
        ranges,
    )
    assert 0.0 <= res_ext["sim_vals"]["pobreza_ingresos"] <= 100.0
    assert len(res_ext["extrapolations"]) >= 1
    assert res_ext["tasa_aritmetica"] < res_ext["tasa_arit_base"]

    for sc_name, sc in QUICK_SCENARIOS.items():
        res_sc = run_simulation(
            rio, sc["deltas"], "jun_2026", "Gradient Boosting", med_2026, mb, ranges
        )
        assert np.isfinite(res_sc["conex_esp_sim"]), f"Escenario {sc_name} inválido"

    print(
        f"[OK] 105 comunas verificadas | Jun 2026 ElasticNet RMSE={rmse_en:.2f} (R²={r2_en:.2f}) "
        f"| GBR RMSE={rmse_gb:.2f} (R²={r2_gb:.2f})"
    )


def test_streamlit_apptest():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception, f"Excepción inicial en app.py: {at.exception}"

    # Aplicar escenario rápido y cambiar a modelo estructural 2024
    at.button(key="sc_btn_1").click().run()
    assert not at.exception, f"Excepción tras escenario rápido: {at.exception}"

    at.radio(key="horizon_choice").set_value("2024 (Modelo estructural sin rezagos)").run()
    assert not at.exception, f"Excepción tras cambiar horizonte: {at.exception}"

    # Registrar intento en Modo Desafío y luego reiniciar toda la demo
    reg_btns = [b for b in at.button if b.label == "🏅 Registrar intento"]
    assert len(reg_btns) == 1
    reg_btns[0].click().run()
    assert not at.exception, f"Excepción al registrar intento: {at.exception}"
    assert len(at.session_state["chal_board"]) == 1

    rst_btns = [b for b in at.button if b.label == "🔄 Reiniciar demo"]
    assert len(rst_btns) == 1
    rst_btns[0].click().run()
    assert not at.exception, f"Excepción al reiniciar demo: {at.exception}"
    assert len(at.session_state["chal_board"]) == 0
    print("[OK] Streamlit AppTest ejecutó flujos interactivos de app.py sin excepciones.")


if __name__ == "__main__":
    test_modelos_y_105_comunas()
    test_streamlit_apptest()
