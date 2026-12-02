# Demo Web Local · Brecha Digital y Calidad de Red en Chile

Interfaz interactiva en **Streamlit** para demostrar en vivo el proyecto de Data Science (EIT · Universidad Diego Portales) sobre las **105 comunas** de Coquimbo, Valparaíso y la Región Metropolitana.

## Instalación y ejecución (en 1 comando)

1. Instala las dependencias (si aún no están instaladas):
```bash
pip install -r requirements.txt
```

2. *(Opcional)* Si faltan los modelos complementarios (`Gradient Boosting` / `OLS`) en `outputs/models/`, la app los genera automáticamente al iniciar, o puedes ejecutar manualmente:
```bash
python src/entrenar_modelos_demo.py
```

3. Ejecuta la demo local (sin internet ni base de datos):
```bash
streamlit run app.py
```
*(En Windows, si `streamlit` no está en el `PATH`, usa `py -3 -m streamlit run app.py`.)*

## Estructura de la demo
- `app.py` — Interfaz web Streamlit (Simulador `¿Y si...?`, Modo Desafío, Comparación de comunas y Cómo funciona).
- `src/demo_engine.py` — Carga cacheada de datos y modelos, simulación *ceteris paribus*, cálculo de brecha de conexiones y reclasificación K-Means.
- `src/charts_demo.py` — Gráficos interactivos Plotly 100% offline (incluyendo mapa territorial local de las 13.791 antenas).
- `src/entrenar_modelos_demo.py` — Serializa `GradientBoostingRegressor` y `LinearRegression` con exactamente el mismo split e hiperparámetros de `src/modelado.py`.
- `tests/test_demo.py` — Prueba automática que verifica carga de modelos, métricas del póster y predicciones sin errores para las 105 comunas.

## Prueba rápida
```bash
python tests/test_demo.py
```
