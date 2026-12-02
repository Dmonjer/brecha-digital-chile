# 🌐 Análisis de la Brecha Digital y Calidad de Red en Chile
### Proyecto Semestral – Data Science 2026-02 | Universidad Diego Portales (UDP)

**Integrantes:** Diego Lara · Cristóbal Castillo  
**Profesor:** Jorge Rozas | **Asignatura:** Data Science  
**Área de Estudio:** Macrozona Centro-Norte (Regiones de Coquimbo [IV], Valparaíso [V] y Metropolitana [RM])

---

## 📌 Descripción del Proyecto

Este proyecto analiza la **brecha digital comunal en Chile** integrando datos oficiales de **SUBTEL, INE y CASEN (2020 y 2022)** bajo la metodología **CRISP-DM**.

En esta versión consolidada (incorporando la auditoría técnica completa y las mejoras metodológicas tras la presentación de Etapa 3), el estudio cubre las **105 comunas** de la Macrozona Centro-Norte (11,3 millones de habitantes) mediante:
1. **Reconstrucción reproducible desde fuentes crudas** (sin proxies sintéticos), incorporando estructura etaria del INE (`% adulto mayor 65+`), pobreza por ingresos y multidimensional (CASEN), trayectoria fija residencial **2019–Junio 2026** y catastro georreferenciado de **13.823 estaciones base móviles** (corte histórico oficial 1988–2015, homologado a 5 grupos corporativos reales).
2. **Clustering Dual (K-Means + Clustering Jerarquizado Aglomerativo):** Comparación de métodos de enlace (`Ward`, `Complete`, `Average`) con **Dendrograma**, **Correlación Cofenética**, **Silueta por muestra** y selección penalizada de $k$ (**Calinski-Harabasz**, **Davies-Bouldin** y **GMM BIC**).
3. **Modelado Supervisado No Circular con Penalización (`MAE`, `RMSE`, `MAPE`):** Reemplazo del esquema circular anterior por **Regresión con Penalización** (`OLS` sin penalización vs. `Ridge L2`, `Lasso L1`, `ElasticNet L1+L2`, `Ridge + log1p`, `RandomForest` podado y `GradientBoosting` regularizado) en dos formulaciones: explicación transversal (2024) y proyección temporal (2022–2024 → Junio 2026).

---

## 📊 Resultados Clave

### 1. Segmentación Dual (K-Means $k=3$ vs. Ward Jerárquico $k=4$)

| Perfil Jerárquico (Ward $k=4$) | N° Comunas | Conex. Fijas / 1k hab. | Antenas Móviles / 1k hab. | Pobreza Ingresos | Población Media | % Adulto Mayor 65+ |
|---|---:|---:|---:|---:|---:|---:|
| 🟢 **Alta urbana consolidada** | 16 | **313.1** | 1.82 | **3.2%** | 186.739 | 16.7% |
| 🩵 **Alta costera / balnearios** | 6 | **337.0** | **4.91** | 6.0% | 12.924 | 20.6% |
| 🔵 **Media urbano-residencial** | 43 | 197.8 | 0.80 | 5.6% | 170.546 | 12.5% |
| 🟠 **Baja / rural-periférica** | 40 | **127.6** | 1.84 | **8.5%** | 23.171 | 16.1% |

> **Hallazgo clave del Clustering Jerarquizado:** Al cortar el dendrograma de Ward en $k=4$, el modelo separa automáticamente los **6 balnearios costeros de Valparaíso** (`Papudo`, `Zapallar`, `Algarrobo`, `El Quisco`, `El Tabo`, `Santo Domingo`, distorsionados por segundas viviendas) de las **16 comunas urbanas de alta conectividad y mínima pobreza**, lo que `K-Means` en $k=3$ (`Silhouette = 0.3297`) no lograba distinguir.

### 2. Regresión Supervisada con Penalización (`MAE`, `RMSE`, `MAPE`)

| Tarea | Mejor Modelo Penalizado | CV MAE | CV RMSE | CV MAPE | Test MAE ($n=21$) | Test RMSE ($n=21$) | Test MAPE ($n=21$) | Test $R^2$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **A. Transversal (2024)** | `ElasticNetCV (L1+L2)` | **42.48** | **53.80** | 49.59% | **45.42** | 65.95 | **25.30%** | 0.64 |
| *(Comparación OLS sin penal.)* | `LinearRegression` | 44.56 | 54.90 | 49.02% | 47.43 | 65.16 | 27.25% | 0.65 |
| *(Optimización log / MAPE)* | `RidgeCV + log1p(y)` | 51.27 | 63.22 | **46.20%** | 51.37 | 73.14 | 30.70% | 0.56 |
| **B. Proyección (Jun 2026)** | `ElasticNetCV (L1+L2)` | 14.13 | 19.12 | 8.73% | **18.06** | **40.53** | 7.71% | **0.88** |
| *(Comparación OLS sin penal.)* | `LinearRegression` | 13.69 | 18.56 | 8.49% | 18.71 | 44.81 | 7.71% | 0.85 |
| *(Ensamble regularizado)* | `GradientBoosting (Reg.)` | 21.62 | 29.76 | 13.91% | 21.85 | **32.83** | 10.55% | **0.92** |

---

## 📁 Estructura del Repositorio

```text
proyecto-brecha-digital/
├── notebooks/
│   ├── etapa3_brecha_digital_chile.ipynb   ← Notebook oficial ejecutado bajo CRISP-DM
│   └── etapa2_brecha_digital_chile.ipynb   ← Avance preliminar Etapa 2 (referencia histórica)
├── src/
│   ├── preparar_datos.py     ← ETL completo 100% reproducible desde data/raw/
│   ├── modelado.py           ← EDA, Clustering Dual (K-Means + Ward), Regresión Penalizada y 10 figuras
│   ├── build_notebook.py     ← Generador y ejecutor reproducible del notebook oficial
│   ├── buscar_subtel.py      ← Utilidad de inspección de enlaces SUBTEL
│   └── descarga_datos.py     ← Script base de descarga inicial
├── data/
│   ├── raw/                  ← Fuentes oficiales brutas (SUBTEL, INE, CASEN)
│   └── processed/
│       ├── dataset_comunas_nacional.csv        ← 346 comunas oficiales de Chile
│       ├── dataset_comunas_chile.csv           ← 105 comunas Macrozona Centro-Norte (31 vars)
│       ├── series_fija_anual_macrozona.csv     ← Panel longitudinal 2019–Jun 2026 (840 filas)
│       ├── antenas_geo_macrozona.csv           ← 13.791 estaciones base geolocalizadas limpias
│       └── dataset_comunas_con_clusters.csv    ← Dataset final con clusters, predicciones y residuos
├── outputs/
│   ├── figures/              ← 10 visualizaciones analíticas de alta resolución (01 a 10)
│   ├── models/               ← Modelos serializados (.pkl): K-Means, scaler y regresores ElasticNet
│   └── tables/               ← Tablas CSV exportadas con métricas CV/Test y perfiles Ward
├── INFORME_ETAPA_3.md        ← Informe técnico detallado con resultados finales
├── requirements.txt          ← Dependencias exactas de Python
└── README.md
```

---

## 🚀 Cómo Reproducir el Proyecto

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Reconstruir datasets desde fuentes oficiales crudas (INE, CASEN, SUBTEL)
python src/preparar_datos.py

# 3. Ejecutar clustering jerarquizado/K-Means, regresión penalizada y generar las 10 figuras
python src/modelado.py

# 4. (Opcional) Regenerar y ejecutar de cero el notebook oficial
python src/build_notebook.py

# 5. Ejecutar la demo interactiva local (Feria de Proyectos)
streamlit run app.py
```

Para detalles de instalación rápida, arquitectura y pruebas de la interfaz, ver [README_DEMO.md](README_DEMO.md).

---

*Universidad Diego Portales · Facultad de Ingeniería y Ciencias / Escuela de Informática y Telecomunicaciones · 2026*
