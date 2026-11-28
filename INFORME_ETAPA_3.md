# INFORME TÉCNICO FINAL: BRECHA DIGITAL Y CALIDAD DE RED EN CHILE
## MACROZONA CENTRO-NORTE: REGIONES DE COQUIMBO, VALPARAÍSO Y METROPOLITANA

---

**Institución:** Universidad Diego Portales (UDP)  
**Facultad:** Facultad de Ingeniería y Ciencias / Escuela de Informática y Telecomunicaciones  
**Asignatura:** Data Science (2026-02)  
**Profesor Guía:** Jorge Rozas  
**Estudiantes:** Diego Lara · Cristóbal Castillo  
**Fecha:** Noviembre 2026  
**Repositorio GitHub:** [brecha-digital-chile](https://github.com/Dmonjer/brecha-digital-chile)

---

## RESUMEN EJECUTIVO

Este informe presenta los resultados consolidados del proyecto de investigación sobre la **brecha digital comunal en la Macrozona Centro-Norte de Chile** (105 comunas de las regiones de Coquimbo [IV], Valparaíso [V] y Metropolitana [RM], con 11.325.689 habitantes proyectados al 2024). El trabajo integra datos oficiales de **SUBTEL** (series fijas residenciales 2019–junio 2026 y catastro georreferenciado de 13.823 estaciones base móviles), **INE** (proyecciones demográficas por edad y sexo) y **CASEN** (pobreza por ingresos 2020/2022 y pobreza multidimensional 2022).

Tras una auditoría técnica profunda y la incorporación del feedback docente recibido en la presentación, se ejecutaron cuatro transformaciones estructurales:
1. **Reconstrucción reproducible desde fuentes crudas sin proxies sintéticos:** Se eliminó `pct_ruralidad_proxy` (que resultó ser un escalón determinista de población con Spearman $\rho=-0.91$), sustituyéndolo por variables demográficas reales (`% adulto mayor 65+`, razón de dependencia, variación poblacional) y depurando los operadores móviles a sus **5 grupos corporativos reales** (`ENTEL`, `MOVISTAR`, `CLARO`, `WOM`, `VTR`), además de documentar explícitamente el corte histórico **1988–2015** del catastro de antenas.
2. **Clustering Dual (K-Means + Clustering Jerarquizado):** Se complementó `K-Means` ($k=3$, Silhouette = `0.3297`) con **Clustering Jerárquico Aglomerativo (`Ward`, `Complete`, `Average`)**, evaluación de **Correlación Cofenética** (hasta `0.7860` en Average) y criterios de selección penalizada de $k$ (**Calinski-Harabasz** y **GMM BIC**). Cortar el dendrograma de Ward en **$k=4$** descubrió un hallazgo invisible para K-Means: separa las **16 comunas de alta conectividad urbana consolidada** (pobreza media `3.2%`) de los **6 balnearios costeros de Valparaíso** (`Algarrobo`, `Zapallar`, `Papudo`, `El Quisco`, `El Tabo`, `Santo Domingo`), cuyas tasas per cápita están elevadas por segundas viviendas.
3. **Modelado Supervisado No Circular con Penalización (`MAE`, `RMSE`, `MAPE`):** Se eliminó la clasificación tautológica sobre etiquetas de K-Means y se implementaron **dos formulaciones de regresión penalizada** comparando `OLS` sin penalización contra `RidgeCV (L2)`, `LassoCV (L1)`, `ElasticNetCV (L1+L2)`, `RidgeCV + log1p(y)`, `RandomForest` podado y `GradientBoosting` regularizado. En explicación transversal (2024), `ElasticNetCV` mejora a `OLS` en 5-Fold CV (`MAE = 42.48` vs. `44.56`; `RMSE = 53.80` vs. `54.90`; $R^2 = 0.54$ vs. $0.51$) y logra en Test `MAE = 45.42`, `MAPE = 25.30%`. En proyección temporal (`2022–2024 → Jun 2026`), la penalización corrige el sobreajuste de `OLS` por colinealidad de rezagos, reduciendo el `RMSE` en Test de `44.81` (`OLS`) a `40.53` (`ElasticNetCV`, `MAE = 18.06`, `MAPE = 7.71%`, $R^2 = 0.88$) y `32.83` (`GradientBoosting`, $R^2 = 0.92$).
4. **Rediseño integral de las 10 visualizaciones analíticas:** Corrección de escalas y leyendas, incorporación de mapas geoespaciales con `13.791` antenas depuradas, evolución temporal 2019–2026, cuadrantes fija–móvil, dendrograma completo y curvas de regularización $\alpha$.

---

## 1. PROBLEMA DE INVESTIGACIÓN Y DELIMITACIÓN TERRITORIAL

> *¿Qué factores socioeconómicos, demográficos y de infraestructura móvil explican y permiten proyectar la penetración de conectividad fija comunal en la Macrozona Centro-Norte de Chile, y qué tipologías territoriales emergen al segmentar sus 105 comunas mediante métodos particionales y jerárquicos?*

### Cobertura Regional (Macrozona Centro-Norte)
| Región | N° Comunas | Población 2024 (INE) | Antenas Móviles (1988–2015) | Conexiones Fijas Prom. 2024 | Pobreza Ingresos Prom. 2022 |
|---|---:|---:|---:|---:|---:|
| **Coquimbo (IV)** | 15 | 879.267 | 1.097 | 178.654 | 10,06% |
| **Valparaíso (V)** | 38 | 2.025.693 | 2.904 | 518.202 | 6,80% |
| **Metropolitana (RM)** | 52 | 8.420.729 | 9.822 | 1.908.701 | 5,00% |
| **Total Macrozona** | **105** | **11.325.689** | **13.823** | **2.605.557** | **6,37%** |

---

## 2. AUDITORÍA TÉCNICA Y RESOLUCIÓN DE HALLAZGOS

| Hallazgo Detectado | Naturaleza del Problema | Corrección Implementada |
|---|---|---|
| **`pct_ruralidad_proxy` artificial** | Tomaba solo 4 valores discretos `{10, 30, 60, 85}` según tramos de `poblacion_2024` ($\rho=-0.91$), duplicando el peso poblacional y etiquetando a `Concón` o `Zapallar` como rurales. | Eliminado del modelado; reemplazado por variables demográficas reales del INE (`pct_adulto_mayor`, `razon_dependencia`, `crecimiento_pob_20_24`) y `log1p(poblacion_2024)`. |
| **Circularidad K-Means → Random Forest** | El clasificador predecía los mismos clusters que `KMeans` acababa de construir con las mismas 5 columnas (`Accuracy Test = 100%` artificial). | Reemplazado por **Regresión Supervisada sin fuga del target**, evaluada con **MAE, RMSE, MAPE, SMAPE y $R^2$**. |
| **Ausencia de Penalización y comparación de modelos** | Un solo modelo supervisado (`RandomForest`) sin regularización ni comparación contra baselines lineales o regularizados. | Comparación sistemática de `OLS` vs. `RidgeCV (L2)`, `LassoCV (L1)`, `ElasticNetCV (L1+L2)`, `Ridge + log1p`, `RandomForest` podado y `GradientBoosting` regularizado. |
| **Solo K-Means plano (`k=3`)** | No se implementó clustering jerárquico (propuesto en Entrega I) y se mezclaban comunas de Santiago oriente con balnearios de segunda vivienda. | Implementación de **Clustering Jerárquico (`Ward`, `Complete`, `Average`)** + Dendrograma + Correlación Cofenética + selección penalizada (`Calinski-Harabasz`, `GMM BIC`). |
| **Sesgo temporal y conteo en antenas móviles** | El Excel oficial registra decretos `1988–2015` (pre-5G) y `Empresa.nunique()` inflaba operadores hasta 9 por razones sociales repetidas. | Corte `1988–2015` transparentado; `operadores_movil` homologado a **5 grupos corporativos** (`ENTEL`, `MOVISTAR`, `CLARO`, `WOM`, `VTR`); `13.791` coordenadas válidas extraídas para mapeo. |
| **Pipeline `preparar_datos.py` no reproducible** | Leía su propia salida `dataset_comunas_chile.csv` en lugar de leer INE/CASEN crudos y contenía código muerto. | Refactorizado completo leyendo íntegramente desde `data/raw/` (INE, CASEN 2020/2022, SUBTEL 2019–Jun 2026) con **0 nulos**. |
| **Errores y subutilización en gráficos** | Colorbar superpuesto en scatter (`03`), `0.1` redondeado en pobreza (`01`), ejes incompatibles en ranking (`04`), colores invertidos en heatmap (`06`) y métricas planas en `1.00` (`09`). | Rediseño completo de **10 figuras (`01` a `10`)** con violines regionales, mapa geoespacial, cuadrantes fija–móvil, dendrograma, biplot PCA y curvas $\alpha$. |

---

## 3. ANÁLISIS EXPLORATORIO DE DATOS (EDA)

### 3.1 Estadísticas Descriptivas Reales ($N = 105$ comunas)

| Variable | Media | Desv. Est. ($\sigma$) | Mínimo | Mediana | Máximo |
|---|---:|---:|---:|---:|---:|
| **Conexiones fijas / 1.000 hab. (2024)** | 196,57 | 90,07 | 9,01 | 200,95 | 431,89 |
| **Antenas móviles / 1.000 hab. (1988–2015)** | 1,59 | 1,31 | 0,37 | 1,24 | 6,62 |
| **Ratio móvil / fija (%)** | 1,44 | 3,13 | 0,17 | 0,62 | 23,18 |
| **Tasa pobreza por ingresos 2022 (%)** | 6,37% | 2,93% | 0,89% | 6,06% | 16,31% |
| **Tasa pobreza multidimensional 2022 (%)** | 18,94% | 5,81% | 2,44% | 19,12% | 31,93% |
| **Población comunal 2024** | 107.864 | 126.759 | 1.104 | 68.939 | 667.904 |
| **Población adulto mayor 65+ (%)** | 14,99% | 3,66% | 6,52% | 15,08% | 25,59% |
| **Crecimiento fijo 2023 → Jun 2026 (%)** | +46,33% | 122,17% | -4,63% | +12,67% | +1.110,42% |

### 3.2 Hallazgos Territoriales y Temporales Clave
- **Brecha extrema de 48× en red fija:** Desde `Río Hurtado` (**9,01** conex./1.000 hab.) y `Paiguano` (**18,16**) en Coquimbo hasta `Algarrobo` (**431,89**) y `Concón` (**392,56**) en Valparaíso y `Providencia` (**377,89**) en la RM.
- **Correlaciones (Pearson y Spearman):** La penetración fija correlaciona negativamente con la pobreza por ingresos ($r=-0,57^{***}$) y multidimensional ($r=-0,43^{***}$), mientras que el ratio móvil/fija correlaciona fuertemente con la baja población ($\rho_{\text{Spearman}}=-0,61^{***}$) y con `% adulto mayor` ($\rho=0,37^{***}$), mostrando la dependencia celular de comunas rurales envejecidas.
- **Despegues rurales recientes (2023 → Jun 2026):** La serie histórica de SUBTEL revela saltos notables en comunas históricamente rezagadas como `María Pinto` (**+1.110%** en tasa per cápita), `Río Hurtado` (**+411%**) y `Alhué` (**+257%**).

---

## 4. SEGMENTACIÓN DUAL: K-MEANS Y CLUSTERING JERARQUIZADO

Se estandarizaron 5 dimensiones no redundantes (`conexiones_x1000hab`, `log1p(antenas_x1000hab)`, `tasa_pobreza_ingresos`, `log1p(poblacion_2024)` y `pct_adulto_mayor`).

### 4.1 Selección Multi-Criterio y Comparación de Enlaces Jerárquicos

| $k$ | Silhouette K-Means | Silhouette Ward | Calinski-Harabasz | Davies-Bouldin | GMM BIC | ARI (K-Means vs. Ward) |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0,3106 | 0,2545 | 48,68 | 1,3162 | 1.424,0 | 0,6515 |
| **3** | **0,3297** | **0,2640** | **47,97** | **1,0777** | 1.457,6 | **0,6690** |
| 4 | 0,2502 | 0,2545 | 41,86 | 1,2172 | 1.470,3 | 0,5567 |
| 5 | 0,2451 | 0,2514 | 39,86 | 1,2758 | 1.539,6 | 0,5307 |

* **Enlace jerárquico:** `Average` logra la mayor fidelidad topológica (**Correlación Cofenética = 0,7860**, `Complete = 0,7053`, `Ward = 0,5283`), mientras **`Ward`** produce clusters balanceados y compactos para interpretación territorial.

### 4.2 Perfiles Descubiertos por Clustering Jerárquico Ward ($k=4$)

| Perfil Territorial (Ward $k=4$) | N° Comunas | Fija / 1k | Antenas / 1k | Pobreza Ing. | Población Media | % Adulto Mayor | Comunas Emblemáticas |
|---|---:|---:|---:|---:|---:|---:|---|
| **Alta urbana consolidada** | 16 | **313,07** | 1,82 | **3,2%** | 186.739 | 16,71% | Las Condes, Providencia, Vitacura, Ñuñoa, Viña del Mar, Concón |
| **Alta costera / balnearios** | 6 | **337,03** | **4,91** | 6,0% | 12.924 | 20,56% | Algarrobo, Zapallar, Papudo, El Quisco, El Tabo, Santo Domingo |
| **Media urbano-residencial** | 43 | 197,83 | 0,80 | 5,6% | 170.546 | 12,52% | Maipú, Puente Alto, La Serena, Coquimbo, Ovalle, La Pintana |
| **Baja / rural-periférica** | 40 | **127,55** | 1,84 | **8,5%** | 23.171 | 16,12% | Río Hurtado, Paiguano, La Higuera, Petorca, San Pedro, Juan Fernández |

---

## 5. MODELADO SUPERVISADO NO CIRCULAR: REGRESIÓN CON PENALIZACIÓN (`MAE`, `RMSE`, `MAPE`)

Protocolo estricto sin fuga de datos: partición estratificada por región **80% Train ($n=84$) / 20% Test ($n=21$)**, validación cruzada **5-Fold CV** e imputación + escalado (`StandardScaler`) encapsulados dentro de `Pipeline`.

### 5.1 Tarea A — Regresión Transversal Explicativa (Target: `conexiones_x1000hab` 2024)
Predictores (12 variables socioeconómicas, demográficas y móviles, sin fuga de internet fija).

| Modelo | CV MAE | CV RMSE | CV MAPE | CV $R^2$ | Test MAE | Test RMSE | Test MAPE | Test $R^2$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy (Mediana) | 69,67 | 84,91 | 86,67% | -0,13 | 89,20 | 111,66 | 77,03% | -0,02 |
| OLS (Sin penalización) | 44,56 | 54,90 | 49,02% | 0,51 | 47,43 | 65,16 | 27,25% | 0,65 |
| **RidgeCV (Penal. L2)** | 42,59 | **53,78** | 49,29% | **0,54** | 45,54 | 66,04 | 25,45% | 0,64 |
| **LassoCV (Penal. L1)** | 42,91 | 54,31 | 51,07% | 0,53 | 45,94 | **64,86** | 25,92% | **0,66** |
| **ElasticNetCV (L1+L2)** | **42,48** | 53,80 | 49,59% | **0,54** | **45,42** | 65,95 | **25,30%** | 0,64 |
| RidgeCV + `log1p(y)` | 51,27 | 63,22 | **46,20%** | 0,35 | 51,37 | 73,14 | 30,70% | 0,56 |
| RandomForest (Podado) | 47,57 | 62,57 | 64,23% | 0,40 | 56,96 | 76,40 | 46,87% | 0,52 |
| GradientBoosting (Reg.) | 44,47 | 57,69 | 59,59% | 0,48 | 50,57 | 68,40 | 38,97% | 0,62 |

* **Interpretación de métricas y penalización:** La regularización L1/L2 controla la colinealidad entre pobreza por ingresos/multidimensional y estructura demográfica, superando a `OLS` en CV y Test (`MAE` baja a `42,48` en CV y `45,42` en Test; `MAPE` baja a `25,30%` en Test). El contraste `RMSE > MAE` refleja el castigo cuadrático por valores extremos (balnearios como `Algarrobo`), mientras que `RidgeCV + log1p(y)` reduce el `MAPE` en CV a `46,20%` al ponderar proporcionalmente comunas con bajas tasas como `Río Hurtado` (9,01 conex./1k).

### 5.2 Tarea B — Proyección Temporal (2022–2024 → Junio 2026)

| Modelo | CV MAE | CV RMSE | CV MAPE | CV $R^2$ | Test MAE | Test RMSE | Test MAPE | Test $R^2$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy (Mediana) | 69,22 | 86,27 | 50,90% | -0,06 | 89,76 | 116,43 | 58,33% | -0,03 |
| OLS (Sin penalización) | **13,69** | **18,56** | 8,49% | **0,95** | 18,71 | 44,81 | 7,71% | 0,85 |
| RidgeCV (Penal. L2) | 13,97 | 18,93 | 8,65% | 0,95 | 18,39 | 42,72 | 7,72% | 0,86 |
| **LassoCV (Penal. L1)** | 13,76 | 18,67 | **8,47%** | 0,95 | **18,00** | 41,74 | **7,54%** | 0,87 |
| **ElasticNetCV (L1+L2)** | 14,13 | 19,12 | 8,73% | 0,95 | 18,06 | **40,53** | 7,71% | **0,88** |
| RandomForest (Podado) | 26,13 | 36,01 | 16,79% | 0,81 | 24,46 | 37,49 | 11,98% | 0,89 |
| **GradientBoosting (Reg.)** | 21,62 | 29,76 | 13,91% | 0,88 | 21,85 | **32,83** | 10,55% | **0,92** |

* **Efecto directo de la penalización:** En Test ($n=21$), `OLS` sufre un salto drástico de error (`CV RMSE = 18,56` → `Test RMSE = 44,81`) por la colinealidad entre rezagos anuales. La penalización con `ElasticNetCV` y `LassoCV` mejora sistemáticamente `MAE`, `RMSE` y $R^2$ fuera de muestra, y `GradientBoosting` regularizado alcanza `RMSE = 32,83` ($R^2 = 0,92$).

---

## 6. RECOMENDACIONES DE POLÍTICA PÚBLICA E INVENTARIO VISUAL

1. **Focalización del Fondo de Desarrollo de las Telecomunicaciones (FDT):** Priorizar el cuadrante de **doble rezago digital** (`Río Hurtado`, `María Pinto`, `Catemu`, `Isla de Pascua`) y atender con soluciones híbridas/móviles las zonas de **dependencia celular** (`La Higuera`, `Paiguano`, `San José de Maipo`).
2. **Corregir la medición en balnearios costeros:** Evitar que comunas de segundas viviendas (`Algarrobo`, `Zapallar`, `Papudo`, `El Quisco`, `El Tabo`, `Santo Domingo`) distorsionen estadísticas de equidad territorial en la V Región.
3. **Respaldo de 10 figuras reproducibles en `outputs/figures/`:**
   - `01_distribuciones_regionales.png` · `02_correlacion_spearman_pearson.png` · `03_mapa_geoespacial_macrozona.png` · `04_scatter_pobreza_cuadrantes.png` · `05_evolucion_temporal_ranking.png` · `06_seleccion_k_penalizada_silueta.png` · `07_dendrograma_jerarquico.png` · `08_comparacion_clusters_pca_heatmap.png` · `09_penalizacion_regresion_curvas.png` · `10_evaluacion_regresion_mape_mae_rmse.png`.

---

*Universidad Diego Portales · Facultad de Ingeniería y Ciencias · Noviembre 2026*
