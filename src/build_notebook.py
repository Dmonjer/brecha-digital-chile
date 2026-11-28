"""
Generador y Ejecutor del Notebook Oficial de la Etapa 3/4:
notebooks/etapa3_brecha_digital_chile.ipynb

Ejecuta cada celda en el entorno Python real, captura outputs y gráficos en base64,
y genera un archivo .ipynb completamente renderizado y reproducible bajo CRISP-DM.
"""
import base64
import contextlib
import io
import json
import os
import sys
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
import matplotlib
matplotlib.use("Agg")

BASE_DIR = Path(__file__).parent.parent
NOTEBOOK_PATH = BASE_DIR / "notebooks" / "etapa3_brecha_digital_chile.ipynb"

if hasattr(sys.stdout, 'buffer'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

cells = []


def add_md(text):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().split("\n")]
    })


def add_code(source_code):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source_code.strip().split("\n")]
    })


# ============================================================
# CELDAS DEL NOTEBOOK OFICIAL CRISP-DM
# ============================================================

add_md(r"""# 🌐 Análisis de la Brecha Digital y Calidad de Red en Chile
## Iteración CRISP-DM Completa – Macrozona Centro-Norte (Coquimbo, Valparaíso y Metropolitana)

**Institución:** Universidad Diego Portales (UDP)  
**Facultad:** Facultad de Ingeniería y Ciencias / Escuela de Informática y Telecomunicaciones  
**Asignatura:** Data Science (2026-02) | **Profesor:** Jorge Rozas  
**Estudiantes:** Diego Lara · Cristóbal Castillo  
**Repositorio GitHub:** [brecha-digital-chile](https://github.com/Dmonjer/brecha-digital-chile)

---

### 📋 Propósito Metodológico
Este notebook implementa el flujo completo de Ciencia de Datos desde fuentes oficiales (**SUBTEL, INE y CASEN**), incorporando las mejoras derivadas de la auditoría técnica y del feedback docente de la Presentación Técnica:
1. **Datos 100% reales sin proxies sintéticos:** Eliminación de `pct_ruralidad_proxy` (que era un escalón determinista de población) e incorporación de estructura etaria real del INE (`% adulto mayor 65+`, razón de dependencia), pobreza multidimensional 2022, variación de pobreza 2020–2022, series fijas 2019–Junio 2026 y depuración corporativa de operadores móviles (5 grupos reales) y coordenadas de estaciones base (catastro histórico 1988–2015).
2. **Clustering Dual (K-Means + Clustering Jerarquizado):** Comparación rigurosa de K-Means frente a Clustering Jerárquico Aglomerativo (`Ward`, `Complete`, `Average`) con **Dendrograma**, **Correlación Cofenética**, **Silueta por muestra** y selección penalizada de $k$ (**Calinski-Harabasz** y **GMM BIC**).
3. **Modelado Supervisado No Circular con Penalización y Métricas `MAE`, `RMSE` y `MAPE`:** Reemplazo del esquema circular (donde Random Forest predecía etiquetas de K-Means) por **Regresión Supervisada con Penalización** (`OLS` sin penalización vs. `Ridge L2`, `Lasso L1`, `ElasticNet L1+L2`, `Ridge + log1p`, `RandomForest` podado y `GradientBoosting` regularizado) en dos formulaciones: explicación transversal (2024) y proyección temporal (2022–2024 → Junio 2026).
4. **Visualizaciones analíticas de alto impacto:** Gráficos regionales violín+boxplot, correlación dual Pearson/Spearman con significancia, mapa geoespacial de 13.791 antenas, cuadrantes fija–móvil, trayectorias longitudinales 2019–2026, dendrograma, biplot PCA y curvas de regularización.""")

add_md(r"""---
# SECCIÓN 1: Configuración del Entorno y Carga de Datasets Procesados""")

add_code(r"""import os
import sys
import warnings
import unicodedata
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
from scipy.cluster.hierarchy import cophenet, dendrogram, fcluster, linkage
from scipy.spatial.distance import pdist
from scipy.stats import pearsonr, spearmanr

from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import (
    ElasticNetCV, Lasso, LassoCV, LinearRegression, Ridge, RidgeCV
)
from sklearn.metrics import (
    adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
    mean_absolute_error, mean_absolute_percentage_error, r2_score,
    root_mean_squared_error, silhouette_samples, silhouette_score
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

plt.rcParams.update({
    'figure.figsize': (13, 6),
    'axes.grid': True,
    'grid.alpha': 0.25,
    'font.size': 10,
    'axes.titlesize': 11.5,
    'axes.labelsize': 10.5,
})
sns.set_style('whitegrid')

REGION_COLORS = {4: '#d95f02', 5: '#2b8cbe', 13: '#1b9e77'}
REGION_NAMES = {4: 'Coquimbo (IV)', 5: 'Valparaíso (V)', 13: 'Metropolitana (RM)'}
WARD4_COLORS = {
    'Alta urbana consolidada': '#1b9e77',
    'Alta costera / balnearios': '#00a8cc',
    'Media urbano-residencial': '#386cb0',
    'Baja / rural-periférica': '#d95f02',
}

def smape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    mask = denom > 0
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask]) / denom[mask]) * 100.0)

print(f"Python: {sys.version.split()[0]} | Pandas: {pd.__version__} | Semilla: {RANDOM_SEED}")""")

add_code(r"""PROC_DIR = os.path.join('..', 'data', 'processed')
if not os.path.exists(PROC_DIR):
    PROC_DIR = os.path.join('data', 'processed')

df = pd.read_csv(os.path.join(PROC_DIR, 'dataset_comunas_chile.csv'), encoding='utf-8-sig')
df = df.drop_duplicates(subset=['cut_comuna']).sort_values('cut_comuna').reset_index(drop=True)
df_series = pd.read_csv(os.path.join(PROC_DIR, 'series_fija_anual_macrozona.csv'), encoding='utf-8-sig')
df_geo = pd.read_csv(os.path.join(PROC_DIR, 'antenas_geo_macrozona.csv'), encoding='utf-8-sig')

print(f"Dataset macrozona: {df.shape[0]} comunas x {df.shape[1]} variables | Nulos: {int(df.isnull().sum().sum())}")
print(f"Panel temporal 2019-2026: {len(df_series)} registros | Estaciones geolocalizadas: {len(df_geo):,}")

res_reg = df.groupby(['num_region', 'region_nombre']).agg(
    n_comunas=('nombre_comuna', 'count'),
    poblacion_2024=('poblacion_2024', 'sum'),
    antenas_movil=('antenas_movil', 'sum'),
    conexiones_2024=('conexiones_prom2024', 'sum'),
    pobreza_ing_pct=('tasa_pobreza_ingresos', lambda s: s.mean() * 100),
    pobreza_md_pct=('tasa_pobreza_multidimensional', lambda s: s.mean() * 100),
).reset_index().round(2)
print("\nResumen por región:")
print(res_reg.to_string(index=False))""")

add_md(r"""---
# SECCIÓN 2: Análisis Exploratorio de Datos (EDA) y Gráficos Avanzados

Exploramos las distribuciones por región, las correlaciones lineales y monotónicas (Pearson vs. Spearman), la distribución espacial de las estaciones base, la tipología estratégica de 4 cuadrantes (fija vs. móvil) y la trayectoria longitudinal 2019–2026.""")

add_code(r"""# Estadísticas descriptivas reales (sin truncar)
df_eda = df.copy()
df_eda['pobreza_ing_pct'] = df_eda['tasa_pobreza_ingresos'] * 100.0
df_eda['pobreza_md_pct'] = df_eda['tasa_pobreza_multidimensional'] * 100.0

resumen_cols = [
    'conexiones_x1000hab', 'antenas_x1000hab', 'ratio_movil_fija',
    'pobreza_ing_pct', 'pobreza_md_pct', 'poblacion_2024',
    'pct_adulto_mayor', 'operadores_movil', 'crecimiento_fija_23_26'
]
print("Estadísticas descriptivas (N=105 comunas):")
print(df_eda[resumen_cols].describe().round(2).to_string())

# 1. Distribuciones por región (Violín + Boxplot)
panel_vars = [
    ('conexiones_x1000hab', 'Conexiones fijas / 1.000 hab.', False),
    ('antenas_x1000hab', 'Antenas móviles / 1.000 hab. (log)', True),
    ('pobreza_ing_pct', 'Pobreza por ingresos 2022 (%)', False),
    ('pobreza_md_pct', 'Pobreza multidimensional 2022 (%)', False),
    ('poblacion_2024', 'Población comunal 2024 (log)', True),
    ('pct_adulto_mayor', 'Población Adulto Mayor 65+ (%)', False),
]
reg_order = [4, 5, 13]
reg_labels = ['Coquimbo\n(n=15)', 'Valparaíso\n(n=38)', 'Metropolitana\n(n=52)']
palette_reg = [REGION_COLORS[r] for r in reg_order]

fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
axes = axes.flatten()
for ax, (col, title, use_log) in zip(axes, panel_vars):
    data_by_reg = [df_eda.loc[df_eda['num_region'] == r, col].values for r in reg_order]
    sns.violinplot(data=data_by_reg, ax=ax, palette=palette_reg, inner=None, alpha=0.28, linewidth=0.8)
    sns.boxplot(data=data_by_reg, ax=ax, palette=palette_reg, width=0.26, showfliers=False,
                boxprops=dict(alpha=0.85), medianprops=dict(color='black', linewidth=1.8))
    sns.stripplot(data=data_by_reg, ax=ax, palette=palette_reg, size=3.5, alpha=0.65, jitter=0.18)
    if use_log:
        ax.set_yscale('log')
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(reg_labels, fontsize=9)
    ax.set_title(title, fontweight='bold')
    med_global = df_eda[col].median()
    mean_global = df_eda[col].mean()
    ax.axhline(med_global, color='#444444', linestyle='--', linewidth=1.1, alpha=0.8)
    unit = '%' if 'pct' in col else ''
    ax.text(0.98, 0.96, f'Mediana: {med_global:.2f}{unit}\nMedia: {mean_global:.2f}{unit}',
            transform=ax.transAxes, ha='right', va='top', fontsize=8.3,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.85, edgecolor='#cccccc'))

plt.suptitle('Distribución Territorial de Indicadores Reales por Región (Macrozona Centro-Norte)',
             fontsize=13.5, fontweight='bold')
plt.tight_layout()
plt.show()""")

add_code(r"""# 2. Correlación dual Pearson (triángulo inferior) vs Spearman (triángulo superior)
corr_cols = [
    'conexiones_x1000hab', 'antenas_x1000hab', 'ratio_movil_fija',
    'operadores_movil', 'pobreza_ing_pct', 'pobreza_md_pct',
    'poblacion_2024', 'pct_adulto_mayor', 'crecimiento_fija_23_26'
]
pretty_names = [
    'Fija / 1.000 hab.', 'Antenas / 1.000 hab.', 'Ratio Móvil/Fija',
    'Operadores Móvil', 'Pobreza Ingresos (%)', 'Pobreza Multidim. (%)',
    'Población 2024', '% Adulto Mayor 65+', 'Crec. Fija 23-26 (%)'
]
sub_c = df_eda[corr_cols]
corr_p = sub_c.corr(method='pearson').values
corr_s = sub_c.corr(method='spearman').values
combined = np.tril(corr_p, k=-1) + np.triu(corr_s, k=1) + np.eye(len(corr_cols))
annot_mat = np.empty_like(combined, dtype=object)

for i in range(len(corr_cols)):
    for j in range(len(corr_cols)):
        if i == j:
            annot_mat[i, j] = '1.00'
        elif i > j:
            r_val, p_val = pearsonr(sub_c.iloc[:, i], sub_c.iloc[:, j])
            star = '***' if p_val < 0.001 else ('**' if p_val < 0.01 else ('*' if p_val < 0.05 else ''))
            annot_mat[i, j] = f'{r_val:.2f}{star}'
        else:
            r_val, p_val = spearmanr(sub_c.iloc[:, i], sub_c.iloc[:, j])
            star = '***' if p_val < 0.001 else ('**' if p_val < 0.01 else ('*' if p_val < 0.05 else ''))
            annot_mat[i, j] = f'{r_val:.2f}{star}'

fig, ax = plt.subplots(figsize=(11.5, 9))
sns.heatmap(combined, annot=annot_mat, fmt='', cmap='coolwarm', center=0, vmin=-1, vmax=1,
            xticklabels=pretty_names, yticklabels=pretty_names, linewidths=0.6, square=True, ax=ax,
            cbar_kws={'label': 'Coeficiente de Correlación'})
ax.plot([0, len(corr_cols)], [0, len(corr_cols)], color='black', linewidth=1.4)
ax.set_title('Correlación Multidimensional: Pearson (triángulo inferior) vs. Spearman (triángulo superior)\n'
             '(* p<0.05, ** p<0.01, *** p<0.001 | N=105 comunas)', fontweight='bold', fontsize=12)
plt.xticks(rotation=35, ha='right')
plt.tight_layout()
plt.show()""")

add_code(r"""# 3. Mapa geoespacial con estaciones base geolocalizadas y penetración fija comunal
def _n(s):
    s = ''.join(c for c in unicodedata.normalize('NFD', str(s).lower().strip()) if unicodedata.category(c) != 'Mn')
    s = ' '.join(s.replace('-', ' ').replace("'", ' ').split())
    return {'paiguano': 'paihuano', 'tiltil': 'til til', 'llayllay': 'llay llay'}.get(s, s)

df_cont_geo = df_geo[(df_geo['lat'] > -34.5) & (df_geo['lon'] > -73.0)].copy()
com_coords = df_cont_geo.groupby('comuna_canon', as_index=False)[['lat', 'lon']].median()
df_map = df_eda.copy()
df_map['comuna_canon'] = df_map['nombre_comuna'].apply(_n)
df_map = df_map.merge(com_coords, on='comuna_canon', how='inner')

fig, axes = plt.subplots(1, 2, figsize=(16, 7.5))
axes[0].scatter(df_cont_geo['lon'], df_cont_geo['lat'], s=3, alpha=0.14, color='#7f8c8d',
                label='Estaciones base (1988-2015, n=13.784 cont.)')
sc_m = axes[0].scatter(
    df_map['lon'], df_map['lat'], c=df_map['conexiones_x1000hab'], cmap='RdYlGn',
    s=np.clip(np.sqrt(df_map['poblacion_2024']) * 0.25, 25, 220),
    edgecolors='black', linewidth=0.6, alpha=0.92, vmin=30, vmax=400, zorder=4
)
plt.colorbar(sc_m, ax=axes[0], fraction=0.04, pad=0.02, label='Conexiones fijas / 1.000 hab.')

etiquetas_mapa = [
    ('La Higuera', (0.10, 0.04)), ('La Serena', (-0.56, 0.04)), ('Río Hurtado', (0.10, -0.05)),
    ('Ovalle', (-0.45, -0.09)), ('Petorca', (0.10, 0.05)), ('Valparaíso', (-0.60, 0.09)),
    ('Algarrobo', (-0.62, -0.10)), ('Santiago', (0.18, -0.22)), ('San Pedro', (-0.58, -0.10)),
]
for nom, (dx, dy) in etiquetas_mapa:
    sub = df_map[df_map['nombre_comuna'] == nom]
    if len(sub) > 0:
        x0, y0 = sub['lon'].values[0], sub['lat'].values[0]
        axes[0].annotate(nom, xy=(x0, y0), xytext=(x0 + dx, y0 + dy),
                         fontsize=8.2, fontweight='bold',
                         arrowprops=dict(arrowstyle='-', color='#333333', lw=0.7),
                         bbox=dict(boxstyle='round,pad=0.18', facecolor='white', alpha=0.82, edgecolor='#bbbbbb'))

axes[0].set_xlim(-72.1, -69.9)
axes[0].set_ylim(-34.35, -29.15)
axes[0].set_xlabel('Longitud (°)')
axes[0].set_ylabel('Latitud (°)')
axes[0].set_title('Macrozona Centro-Norte Continental (IV, V y RM)\nAntenas Móviles + Penetración Fija Comunal', fontweight='bold')
axes[0].legend(loc='lower right', fontsize=8.5, frameon=True)
axes[0].text(0.02, 0.03,
             'Nota insular (fuera de escala):\n• Isla de Pascua: 4 antenas | 138.4 fijas/1k\n• Juan Fernández: 3 antenas | 135.0 fijas/1k',
             transform=axes[0].transAxes, fontsize=8, va='bottom',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='#f8f9fa', edgecolor='#bbbbbb'))

df_rm_geo = df_cont_geo[(df_cont_geo['lon'].between(-71.45, -70.25)) & (df_cont_geo['lat'].between(-34.05, -32.95))]
df_map_rm = df_map[(df_map['lon'].between(-71.45, -70.25)) & (df_map['lat'].between(-34.05, -32.95))]
axes[1].scatter(df_rm_geo['lon'], df_rm_geo['lat'], s=5, alpha=0.18, color='#34495e',
                label='Antenas móviles geolocalizadas')
sc_rm = axes[1].scatter(
    df_map_rm['lon'], df_map_rm['lat'], c=df_map_rm['conexiones_x1000hab'], cmap='RdYlGn',
    s=np.clip(np.sqrt(df_map_rm['poblacion_2024']) * 0.28, 35, 250),
    edgecolors='black', linewidth=0.7, alpha=0.92, vmin=30, vmax=400, zorder=4
)
plt.colorbar(sc_rm, ax=axes[1], fraction=0.04, pad=0.02, label='Conexiones fijas / 1.000 hab.')

etiquetas_rm = [
    ('Las Condes', (0.10, 0.08)), ('Providencia', (-0.28, 0.16)), ('La Pintana', (-0.22, -0.11)),
    ('Puente Alto', (0.08, -0.10)), ('Maipú', (-0.20, 0.03)), ('María Pinto', (-0.14, 0.07)),
    ('San José de Maipo', (-0.30, -0.10)), ('Tiltil', (0.05, 0.04)), ('Alhué', (0.05, 0.02)),
]
for nom, (dx, dy) in etiquetas_rm:
    sub = df_map_rm[df_map_rm['nombre_comuna'] == nom]
    if len(sub) > 0:
        x0, y0 = sub['lon'].values[0], sub['lat'].values[0]
        axes[1].annotate(nom, xy=(x0, y0), xytext=(x0 + dx, y0 + dy),
                         fontsize=8.2, fontweight='bold',
                         arrowprops=dict(arrowstyle='-', color='#333333', lw=0.7),
                         bbox=dict(boxstyle='round,pad=0.18', facecolor='white', alpha=0.84, edgecolor='#bbbbbb'))

axes[1].set_xlim(-71.45, -70.25)
axes[1].set_ylim(-34.05, -32.95)
axes[1].set_xlabel('Longitud (°)')
axes[1].set_ylabel('Latitud (°)')
axes[1].set_title('Zoom Gran Santiago y Periferia Rural RM\nContraste Centro-Oriente vs. Periferia Sur/Poniente', fontweight='bold')
axes[1].legend(loc='lower left', fontsize=8.5, frameon=True)
plt.suptitle('Distribución Espacial de la Brecha Digital e Infraestructura Celular (SUBTEL)', fontsize=13.5, fontweight='bold')
plt.tight_layout()
plt.show()""")

add_code(r"""# 4. Pobreza vs Conectividad y Cuadrantes Estratégicos Fija vs Móvil
fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))

for reg in [4, 5, 13]:
    sub = df_eda[df_eda['num_region'] == reg]
    axes[0].scatter(sub['pobreza_ing_pct'], sub['conexiones_x1000hab'],
                    c=REGION_COLORS[reg], label=REGION_NAMES[reg],
                    s=np.clip(np.sqrt(sub['poblacion_2024']) * 0.25, 30, 220),
                    alpha=0.78, edgecolors='white', linewidth=0.7)

x_p = df_eda['pobreza_ing_pct'].values
y_f = df_eda['conexiones_x1000hab'].values
z_fit = np.polyfit(x_p, y_f, 1)
x_line = np.linspace(x_p.min(), x_p.max(), 100)
r_pf, _ = pearsonr(x_p, y_f)
axes[0].plot(x_line, np.polyval(z_fit, x_line), color='#222222', linestyle='--', lw=1.8,
             label=f'Tendencia lineal (r = {r_pf:.2f}, R² = {r_pf**2:.2f})')

anot_a = [
    ('Algarrobo', (0.4, 8)), ('Concón', (0.4, 8)), ('Providencia', (0.5, -14)),
    ('Río Hurtado', (0.5, 4)), ('Paiguano', (0.6, 18)), ('Petorca', (0.5, -10)),
    ('Canela', (-1.8, 12)), ('La Pintana', (0.5, -12)),
]
for nom, (dx, dy) in anot_a:
    row = df_eda[df_eda['nombre_comuna'] == nom].iloc[0]
    axes[0].annotate(nom, (row['pobreza_ing_pct'], row['conexiones_x1000hab']),
                     xytext=(row['pobreza_ing_pct'] + dx, row['conexiones_x1000hab'] + dy),
                     fontsize=8.2, fontweight='bold',
                     arrowprops=dict(arrowstyle='-', color='#555555', lw=0.6))

axes[0].set_xlabel('Tasa de Pobreza por Ingresos 2022 (%)')
axes[0].set_ylabel('Conexiones fijas / 1.000 hab. (2024)')
axes[0].set_title('Pobreza por Ingresos vs. Penetración Fija\n(Tamaño proporcional a población)', fontweight='bold')
axes[0].legend(loc='upper right', fontsize=8.8, frameon=True)

med_fija = df_eda['conexiones_x1000hab'].median()
med_ant = df_eda['antenas_x1000hab'].median()
for reg in [4, 5, 13]:
    sub = df_eda[df_eda['num_region'] == reg]
    axes[1].scatter(sub['conexiones_x1000hab'], sub['antenas_x1000hab'],
                    c=REGION_COLORS[reg], label=REGION_NAMES[reg],
                    s=np.clip(np.sqrt(sub['poblacion_2024']) * 0.25, 30, 220),
                    alpha=0.78, edgecolors='white', linewidth=0.7)
axes[1].axvline(med_fija, color='#444444', linestyle='--', lw=1.3)
axes[1].axhline(med_ant, color='#444444', linestyle='--', lw=1.3)
axes[1].set_yscale('log')
axes[1].set_ylim(0.26, 9.5)

axes[1].text(0.97, 0.97, 'Q1: Cobertura Dual\n(Oriente RM + Balnearios)', transform=axes[1].transAxes,
             ha='right', va='top', fontsize=8.3, fontweight='bold', color='#1b9e77',
             bbox=dict(boxstyle='round,pad=0.25', facecolor='white', alpha=0.88))
axes[1].text(0.03, 0.97, 'Q2: Dependencia Móvil / Vial\n(Baja fija, alta densidad antenas)', transform=axes[1].transAxes,
             ha='left', va='top', fontsize=8.3, fontweight='bold', color='#d95f02',
             bbox=dict(boxstyle='round,pad=0.25', facecolor='white', alpha=0.88))
axes[1].text(0.97, 0.03, 'Q3: Urbano Fijo Denso\n(Gran Santiago / Gran Valp.)', transform=axes[1].transAxes,
             ha='right', va='bottom', fontsize=8.3, fontweight='bold', color='#2b8cbe',
             bbox=dict(boxstyle='round,pad=0.25', facecolor='white', alpha=0.88))
axes[1].text(0.03, 0.03, 'Q4: Doble Rezago Digital\n(Prioridad de política pública)', transform=axes[1].transAxes,
             ha='left', va='bottom', fontsize=8.3, fontweight='bold', color='#c0392b',
             bbox=dict(boxstyle='round,pad=0.25', facecolor='white', alpha=0.88))

anot_b = [
    ('La Higuera', (18, -1.8)), ('Santo Domingo', (-85, 0.8)), ('Algarrobo', (-78, -1.6)),
    ('Las Condes', (12, -0.4)), ('Providencia', (10, 0.9)), ('Puente Alto', (14, 0.14)),
    ('Río Hurtado', (14, 0.35)), ('María Pinto', (28, 0.18)), ('Isla de Pascua', (16, 0.12)),
    ('San José de Maipo', (14, 0.4)),
]
for nom, (dx, dy) in anot_b:
    row = df_eda[df_eda['nombre_comuna'] == nom].iloc[0]
    axes[1].annotate(nom, (row['conexiones_x1000hab'], row['antenas_x1000hab']),
                     xytext=(row['conexiones_x1000hab'] + dx, max(0.35, row['antenas_x1000hab'] + dy)),
                     fontsize=8, fontweight='bold',
                     arrowprops=dict(arrowstyle='-', color='#555555', lw=0.6))

axes[1].set_xlabel('Conexiones fijas / 1.000 hab. (2024)')
axes[1].set_ylabel('Antenas móviles / 1.000 hab. (escala log)')
axes[1].set_title(f'Tipología Estratégica en 4 Cuadrantes: Red Fija vs. Red Móvil\n(Medianas: {med_fija:.1f} fijas/1k | {med_ant:.2f} antenas/1k)', fontweight='bold')
plt.suptitle('Relación Socioeconómica y Complementariedad Tecnológica Fija–Móvil', fontsize=13.5, fontweight='bold')
plt.tight_layout()
plt.show()""")

add_code(r"""# 5. Evolución longitudinal 2019-2026 y Ranking homologado
fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))

reg_med = df_series.groupby(['num_region', 'anio'])['conexiones_x1000hab'].median().reset_index()
for reg in [4, 5, 13]:
    sub_r = reg_med[reg_med['num_region'] == reg]
    axes[0].plot(sub_r['anio'], sub_r['conexiones_x1000hab'], marker='o', lw=2.5,
                 color=REGION_COLORS[reg], label=f'Mediana {REGION_NAMES[reg]}')

casos_salto = [('María Pinto', '--', '#8e44ad'), ('Alhué', '-.', '#16a085'), ('Río Hurtado', ':', '#c0392b')]
for nom, ls, col in casos_salto:
    sub_c_ts = df_series[df_series['nombre_comuna'] == nom].sort_values('anio')
    pct_c = df_eda.loc[df_eda['nombre_comuna'] == nom, 'crecimiento_fija_23_26'].values[0]
    axes[0].plot(sub_c_ts['anio'], sub_c_ts['conexiones_x1000hab'], linestyle=ls, marker='s', ms=4.5, lw=1.8,
                 color=col, label=f'{nom} ({pct_c:+.0f}% desde 2023)')

axes[0].set_xticks(sorted(df_series['anio'].unique()))
axes[0].set_xticklabels(['2019', '2020', '2021', '2022', '2023', '2024', '2025', 'Jun\n2026'])
axes[0].set_ylabel('Conexiones fijas residenciales / 1.000 hab.')
axes[0].set_title('Trayectoria Longitudinal 2019–2026\nMedianas Regionales y Despegues Rurales Acelerados', fontweight='bold')
axes[0].legend(loc='upper left', fontsize=8.5, frameon=True)

df_sort = df_eda.sort_values('conexiones_x1000hab')
extremos = pd.concat([df_sort.head(10), df_sort.tail(10)])
y_pos = np.arange(len(extremos))
bar_colors = [REGION_COLORS[r] for r in extremos['num_region']]
axes[1].barh(y_pos, extremos['conexiones_x1000hab'], color=bar_colors, alpha=0.88, edgecolor='white')
axes[1].axvline(df_eda['conexiones_x1000hab'].median(), color='#222222', linestyle='--', lw=1.5)
axes[1].axhline(9.5, color='#888888', linestyle=':', lw=1.2)
axes[1].set_yticks(y_pos)
axes[1].set_yticklabels(extremos['nombre_comuna'], fontsize=8.8)
axes[1].set_xlim(0, 485)
axes[1].set_xlabel('Conexiones fijas / 1.000 hab. (2024)')
axes[1].set_title('Top 10 Mayor vs. Top 10 Menor Conectividad Fija\n(Mismo eje X para comparación visual sin distorsión)', fontweight='bold')

for i, (_, row) in enumerate(extremos.iterrows()):
    axes[1].text(row['conexiones_x1000hab'] + 5, i,
                 f"{row['conexiones_x1000hab']:.1f}  (ant: {row['antenas_x1000hab']:.1f}/1k)",
                 va='center', fontsize=7.6)

axes[1].text(270, 3.0, 'Brecha extrema 48×:\nRío Hurtado (9.0) vs.\nAlgarrobo (431.9, efecto\nsegundas viviendas)',
             fontsize=8.3, bbox=dict(boxstyle='round,pad=0.35', facecolor='#fff8e7', edgecolor='#d95f02'))
legend_regs = [Line2D([0], [0], color=REGION_COLORS[r], lw=6, label=REGION_NAMES[r]) for r in [4, 5, 13]]
legend_regs.append(Line2D([0], [0], color='#222222', linestyle='--', lw=1.5, label='Mediana macrozona'))
axes[1].legend(handles=legend_regs, loc='lower right', fontsize=8.2, frameon=True)

plt.suptitle('Dinámica Temporal (2019–2026) y Extremos de la Brecha Digital Comunal', fontsize=13.5, fontweight='bold')
plt.tight_layout()
plt.show()""")

add_md(r"""---
# SECCIÓN 3: Clustering Dual — K-Means vs. Clustering Jerarquizado (Ward, Complete, Average)

Construimos la matriz de segmentación con **5 variables reales no redundantes** (`conexiones_x1000hab`, `log1p(antenas_x1000hab)`, `tasa_pobreza_ingresos`, `log1p(poblacion_2024)` y `pct_adulto_mayor`), estandarizadas mediante `StandardScaler`. Evaluamos:
- Criterios de selección penalizada de $k$: **Codo ($k=1..8$)**, **Calinski-Harabasz**, **Silhouette** y **GMM BIC**.
- **Clustering Jerarquizado:** Comparación de enlaces (`Ward`, `Complete`, `Average`) mediante **Correlación Cofenética**, **ARI** vs. K-Means, **Dendrograma** y **Silueta por muestra**.
- **Hallazgo clave:** Al cortar el dendrograma de Ward en **$k=4$**, emerge la separación entre **Alta conectividad urbana consolidada** ($n=16$, menor pobreza `3.2%`) y **Alta conectividad costera / balnearios** ($n=6$, `Algarrobo`, `Zapallar`, `Papudo`, `El Quisco`, `El Tabo`, `Santo Domingo`), desenmascarando el efecto de segundas viviendas.""")

add_code(r"""df_cl = df.copy()
df_cl['log_poblacion'] = np.log1p(df_cl['poblacion_2024'])
df_cl['log_antenas'] = np.log1p(df_cl['antenas_x1000hab'])

cluster_cols = [
    'conexiones_x1000hab', 'log_antenas', 'tasa_pobreza_ingresos',
    'log_poblacion', 'pct_adulto_mayor'
]
scaler_cl = StandardScaler()
X_cl = scaler_cl.fit_transform(df_cl[cluster_cols].values)

ks_all = list(range(1, 9))
ks_eval = list(range(2, 9))
wcss, km_sil, km_ch, km_db, ward_sil, gmm_bic, ari_scores = [], [], [], [], [], [], []
Z_ward = linkage(X_cl, method='ward')

for k in ks_all:
    km = KMeans(n_clusters=k, init='k-means++', n_init=40, max_iter=500, random_state=RANDOM_SEED).fit(X_cl)
    wcss.append(km.inertia_)
    if k >= 2:
        w_lbl = fcluster(Z_ward, k, criterion='maxclust')
        gmm = GaussianMixture(n_components=k, n_init=10, random_state=RANDOM_SEED).fit(X_cl)
        km_sil.append(silhouette_score(X_cl, km.labels_))
        km_ch.append(calinski_harabasz_score(X_cl, km.labels_))
        km_db.append(davies_bouldin_score(X_cl, km.labels_))
        ward_sil.append(silhouette_score(X_cl, w_lbl))
        gmm_bic.append(gmm.bic(X_cl))
        ari_scores.append(adjusted_rand_score(km.labels_, w_lbl))

df_k_eval = pd.DataFrame({
    'k': ks_eval,
    'KMeans_Silhouette': np.round(km_sil, 4),
    'Ward_Silhouette': np.round(ward_sil, 4),
    'Calinski_Harabasz': np.round(km_ch, 2),
    'Davies_Bouldin': np.round(km_db, 4),
    'GMM_BIC': np.round(gmm_bic, 1),
    'ARI_KM_vs_Ward': np.round(ari_scores, 4),
})
print("Evaluación multi-criterio por k:")
print(df_k_eval.to_string(index=False))

# Comparación de enlaces jerárquicos
linkage_rows = []
for method in ['ward', 'complete', 'average']:
    Z_m = linkage(X_cl, method=method)
    coph_r, _ = cophenet(Z_m, pdist(X_cl))
    linkage_rows.append({
        'Metodo_Enlace': method.capitalize(),
        'Correlacion_Cofenetica': round(float(coph_r), 4),
        'Silhouette_k3': round(float(silhouette_score(X_cl, fcluster(Z_m, 3, criterion='maxclust'))), 4),
        'Silhouette_k4': round(float(silhouette_score(X_cl, fcluster(Z_m, 4, criterion='maxclust'))), 4),
    })
df_link = pd.DataFrame(linkage_rows)
print("\nMétodos de enlace jerárquico:")
print(df_link.to_string(index=False))

# K-Means k=3 y Jerárquico Ward k=4
km_final = KMeans(n_clusters=3, init='k-means++', n_init=40, max_iter=500, random_state=RANDOM_SEED)
km_labels = km_final.fit_predict(X_cl)
df_cl['cluster_kmeans'] = km_labels
raw_cols = ['conexiones_x1000hab', 'antenas_x1000hab', 'tasa_pobreza_ingresos', 'poblacion_2024', 'pct_adulto_mayor']
stats_km = df_cl.groupby('cluster_kmeans')[raw_cols].mean()
z_km = (stats_km - stats_km.mean()) / stats_km.std()
sc_km = z_km['conexiones_x1000hab'] + z_km['antenas_x1000hab'] - z_km['tasa_pobreza_ingresos']
rank_km = sc_km.rank()
et_km = {c: ('Alta conectividad' if r == rank_km.max() else ('Baja conectividad' if r == rank_km.min() else 'Conectividad media'))
         for c, r in rank_km.items()}
df_cl['cluster_kmeans_label'] = df_cl['cluster_kmeans'].map(et_km)
df_cl['dist_centroide'] = [float(np.linalg.norm(X_cl[i] - km_final.cluster_centers_[km_labels[i]])) for i in range(len(X_cl))]

agg_k4 = AgglomerativeClustering(n_clusters=4, linkage='ward')
w4_raw = agg_k4.fit_predict(X_cl)
df_cl['cluster_ward_k3'] = fcluster(Z_ward, 3, criterion='maxclust')
df_cl['cluster_ward_k4'] = w4_raw

stats_w4 = df_cl.groupby('cluster_ward_k4')[raw_cols].mean()
alta_dos = stats_w4.nlargest(2, 'conexiones_x1000hab').index.tolist()
c_costa, c_urb_alta = (alta_dos[0], alta_dos[1]) if stats_w4.loc[alta_dos[0], 'poblacion_2024'] < stats_w4.loc[alta_dos[1], 'poblacion_2024'] else (alta_dos[1], alta_dos[0])
rest = [c for c in stats_w4.index if c not in alta_dos]
c_baja, c_media = (rest[0], rest[1]) if stats_w4.loc[rest[0], 'conexiones_x1000hab'] < stats_w4.loc[rest[1], 'conexiones_x1000hab'] else (rest[1], rest[0])
et_w4 = {c_urb_alta: 'Alta urbana consolidada', c_costa: 'Alta costera / balnearios',
         c_media: 'Media urbano-residencial', c_baja: 'Baja / rural-periférica'}
df_cl['cluster_ward_k4_label'] = df_cl['cluster_ward_k4'].map(et_w4)

orden_w4 = ['Alta urbana consolidada', 'Alta costera / balnearios', 'Media urbano-residencial', 'Baja / rural-periférica']
prof_w4 = df_cl.groupby('cluster_ward_k4_label')[raw_cols].agg('mean').round(2)
prof_w4['n_comunas'] = df_cl['cluster_ward_k4_label'].value_counts()
print("\nPerfiles Clustering Jerárquico Ward (k=4, medias reales):")
print(prof_w4.loc[orden_w4, ['n_comunas'] + raw_cols].to_string())""")

add_code(r"""# 6. Selección penalizada de k y Silueta por muestra
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
axes[0].plot(ks_all, wcss, 'o-', color='#2b8cbe', lw=2.3, ms=7, label='Inercia (WCSS)')
axes[0].axvline(3, color='#1b9e77', linestyle='--', lw=1.4, label='Quiebre k=3')
axes[0].set_xlabel('Número de Clusters (k)')
axes[0].set_ylabel('Inercia (WCSS)', color='#2b8cbe')
axes[0].set_xticks(ks_all)
ax0_r = axes[0].twinx()
ax0_r.plot(ks_eval, km_ch, 's--', color='#d95f02', lw=2.0, ms=6, label='Calinski-Harabasz (penaliza k)')
ax0_r.set_ylabel('Índice Calinski-Harabasz', color='#d95f02')
axes[0].set_title('Codo (k=1..8) y Penalización Calinski-Harabasz', fontweight='bold')
h1, l1 = axes[0].get_legend_handles_labels()
h2, l2 = ax0_r.get_legend_handles_labels()
axes[0].legend(h1 + h2, l1 + l2, loc='upper right', fontsize=8.2)

axes[1].plot(ks_eval, km_sil, 'o-', color='#1b9e77', lw=2.3, ms=7, label='Silhouette K-Means')
axes[1].plot(ks_eval, ward_sil, '^-', color='#7570b3', lw=2.1, ms=7, label='Silhouette Ward Jerárquico')
axes[1].axvline(3, color='#1b9e77', linestyle=':', lw=1.4)
axes[1].axvline(4, color='#7570b3', linestyle=':', lw=1.4)
axes[1].set_xlabel('Número de Clusters (k)')
axes[1].set_ylabel('Silhouette Score')
axes[1].set_xticks(ks_eval)
ax1_r = axes[1].twinx()
ax1_r.plot(ks_eval, gmm_bic, 'd--', color='#e7298a', lw=1.8, ms=6, label='GMM BIC (menor = mejor)')
ax1_r.set_ylabel('GMM BIC', color='#e7298a')
axes[1].set_title('Silueta (K-Means vs. Ward) y Criterio BIC', fontweight='bold')
h1, l1 = axes[1].get_legend_handles_labels()
h2, l2 = ax1_r.get_legend_handles_labels()
axes[1].legend(h1 + h2, l1 + l2, loc='lower left', fontsize=8.0)

sil_vals = silhouette_samples(X_cl, df_cl['cluster_ward_k4'])
df_cl['silhouette_ward4'] = sil_vals
sil_short = {'Alta urbana consolidada': 'Alta Urbana', 'Alta costera / balnearios': 'Alta Costera',
             'Media urbano-residencial': 'Media', 'Baja / rural-periférica': 'Baja'}
y_lower = 10
for lbl_name in orden_w4:
    mask = df_cl['cluster_ward_k4_label'] == lbl_name
    vals = np.sort(sil_vals[mask.values])
    size_c = vals.shape[0]
    y_upper = y_lower + size_c
    col = WARD4_COLORS[lbl_name]
    axes[2].fill_betweenx(np.arange(y_lower, y_upper), 0, vals, facecolor=col, edgecolor=col, alpha=0.82)
    axes[2].text(-0.04, y_lower + 0.5 * size_c, f'{sil_short[lbl_name]} ({size_c})', ha='right', va='center', fontsize=8)
    y_lower = y_upper + 6
mean_sil4 = float(np.mean(sil_vals))
axes[2].axvline(mean_sil4, color='red', linestyle='--', lw=1.6, label=f'Media = {mean_sil4:.3f}')
axes[2].axvline(0, color='black', lw=0.8)
axes[2].set_xlim(-0.33, 0.72)
axes[2].set_yticks([])
axes[2].set_xlabel('Coeficiente de Silueta por Comuna')
axes[2].set_title('Cohesión por Muestra – Ward Jerárquico (k=4)', fontweight='bold')
axes[2].legend(loc='lower right', fontsize=8.5)

plt.suptitle('Validación Multi-Criterio y Penalizada de la Segmentación Comunal', fontsize=13.5, fontweight='bold')
plt.tight_layout()
plt.show()""")

add_code(r"""# 7. Dendrograma jerárquico completo (N=105 comunas) y comparativa de enlaces
labels_dend = [f"{r['nombre_comuna']} ({'IV' if r['num_region']==4 else ('V' if r['num_region']==5 else 'RM')})"
               for _, r in df_cl.iterrows()]
h_cut_k4 = 0.5 * (Z_ward[-4, 2] + Z_ward[-3, 2])
h_cut_k3 = 0.5 * (Z_ward[-3, 2] + Z_ward[-2, 2])

fig = plt.figure(figsize=(18, 9.8))
gs = fig.add_gridspec(2, 1, height_ratios=[3.6, 1.0], hspace=0.65)
ax_d = fig.add_subplot(gs[0])
dendrogram(Z_ward, labels=labels_dend, color_threshold=h_cut_k4, above_threshold_color='#555555',
           leaf_font_size=7.2, leaf_rotation=90, ax=ax_d)
ax_d.axhline(h_cut_k4, color='#d95f02', linestyle='--', lw=1.8,
             label=f'Corte k=4 (h={h_cut_k4:.2f}): separa Balnearios Costeros vs. Alta Urbana RM')
ax_d.axhline(h_cut_k3, color='#1b9e77', linestyle=':', lw=1.8,
             label=f'Corte macro k=3 (h={h_cut_k3:.2f}): Alta / Media / Baja (ARI vs K-Means = {ari_scores[1]:.3f})')
ax_d.set_ylabel('Distancia Euclidiana de Ward')
ax_d.set_title('Dendrograma del Clustering Jerárquico Aglomerativo (Enlace de Ward, N=105 Comunas)', fontweight='bold', fontsize=12.5)
ax_d.legend(loc='upper right', fontsize=9.2, frameon=True)

ax_b = fig.add_subplot(gs[1])
x_m = np.arange(len(df_link))
w = 0.25
b1 = ax_b.bar(x_m - w, df_link['Correlacion_Cofenetica'], width=w, color='#2b8cbe', label='Correlación Cofenética')
b2 = ax_b.bar(x_m, df_link['Silhouette_k3'], width=w, color='#1b9e77', label='Silhouette (k=3)')
b3 = ax_b.bar(x_m + w, df_link['Silhouette_k4'], width=w, color='#7570b3', label='Silhouette (k=4)')
for bars in [b1, b2, b3]:
    for bar in bars:
        val = bar.get_height()
        ax_b.text(bar.get_x() + bar.get_width() / 2, val + 0.015, f'{val:.3f}', ha='center', fontsize=8.5, fontweight='bold')
ax_b.set_xticks(x_m)
ax_b.set_xticklabels(df_link['Metodo_Enlace'], fontsize=10, fontweight='bold')
ax_b.set_ylim(0, 0.95)
ax_b.set_ylabel('Score')
ax_b.set_title('Comparativa de Métodos de Enlace Jerárquico (Fidelidad Topológica vs. Cohesión)', fontweight='bold')
ax_b.legend(loc='upper left', ncol=3, fontsize=8.8)
plt.show()""")

add_code(r"""# 8. PCA Biplot con vectores de carga y Heatmap semántico de perfiles Ward k=4
pca = PCA(n_components=2, random_state=RANDOM_SEED)
X_pca = pca.fit_transform(X_cl)
var_exp = pca.explained_variance_ratio_
loadings = pca.components_.T

fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.8))
for lbl_name in orden_w4:
    mask = (df_cl['cluster_ward_k4_label'] == lbl_name).values
    axes[0].scatter(X_pca[mask, 0], X_pca[mask, 1], c=WARD4_COLORS[lbl_name],
                    label=f"{lbl_name} (n={mask.sum()})", s=58, alpha=0.82, edgecolors='white', lw=0.5)

var_short = ['Fija / 1k', 'log(Antenas/1k)', 'Pobreza Ing.', 'log(Población)', '% Adulto Mayor']
vec_offsets = [(0.15, 0.22), (-0.10, 0.28), (-0.25, -0.25), (0.35, 0.22), (-0.45, 0.12)]
for i, txt in enumerate(var_short):
    vx, vy = loadings[i, 0] * 2.6, loadings[i, 1] * 2.6
    dx_v, dy_v = vec_offsets[i]
    axes[0].arrow(0, 0, vx, vy, color='#222222', width=0.015, head_width=0.09, length_includes_head=True, zorder=5)
    axes[0].text(vx + dx_v, vy + dy_v, txt, color='#111111', fontsize=8.3, fontweight='bold', ha='center', va='center',
                 bbox=dict(boxstyle='round,pad=0.14', facecolor='#fffef2', alpha=0.88, edgecolor='#aaaaaa'))

umbral_d = np.percentile(df_cl['dist_centroide'], 94)
emblem = set(df_cl.loc[df_cl['dist_centroide'] > umbral_d, 'nombre_comuna'].tolist()) | {
    'Algarrobo', 'Zapallar', 'Río Hurtado', 'La Higuera', 'Juan Fernández', 'Las Condes', 'Puente Alto', 'Santiago'
}
pca_offsets = {
    'Algarrobo': (0.18, 0.05), 'El Quisco': (-0.75, 0.12), 'Zapallar': (0.18, 0.06),
    'Las Condes': (0.16, 0.14), 'Santiago': (0.15, 0.18), 'Puente Alto': (-0.65, 0.25),
    'Isla de Pascua': (-0.95, -0.28), 'Canela': (0.14, 0.22), 'La Higuera': (0.14, 0.18),
    'Río Hurtado': (0.15, -0.18), 'Juan Fernández': (0.15, -0.22),
}
for idx_r, row in df_cl[df_cl['nombre_comuna'].isin(emblem)].iterrows():
    axes[0].scatter(X_pca[idx_r, 0], X_pca[idx_r, 1], facecolors='none', edgecolors='black', s=110, lw=1.2, zorder=6)
    dx_p, dy_p = pca_offsets.get(row['nombre_comuna'], (0.12, 0.10))
    axes[0].annotate(row['nombre_comuna'], (X_pca[idx_r, 0], X_pca[idx_r, 1]),
                     xytext=(X_pca[idx_r, 0] + dx_p, X_pca[idx_r, 1] + dy_p),
                     fontsize=8.0, fontweight='bold',
                     arrowprops=dict(arrowstyle='-', color='#555555', lw=0.6),
                     bbox=dict(boxstyle='round,pad=0.15', facecolor='white', alpha=0.86, edgecolor='#bbbbbb'))

axes[0].axhline(0, color='#bbbbbb', lw=0.8, linestyle='--')
axes[0].axvline(0, color='#bbbbbb', lw=0.8, linestyle='--')
axes[0].set_xlim(-4.6, 3.1)
axes[0].set_ylim(-2.6, 4.4)
axes[0].set_xlabel(f'PC1 ({var_exp[0]:.1%} varianza explicada)')
axes[0].set_ylabel(f'PC2 ({var_exp[1]:.1%} varianza explicada)')
axes[0].set_title(f'PCA Biplot con Vectores de Carga y Perfiles Ward (k=4)\n(Varianza acumulada = {sum(var_exp):.1%})', fontweight='bold')
axes[0].legend(loc='upper left', fontsize=8.2, frameon=True)

hm_cols = ['conexiones_x1000hab', 'antenas_x1000hab', 'tasa_pobreza_ingresos',
           'tasa_pobreza_multidimensional', 'poblacion_2024', 'pct_adulto_mayor']
hm_labels = ['Conex. fijas / 1k', 'Antenas / 1k', 'Pobreza ingresos', 'Pobreza multidim.', 'Población 2024', '% Adulto mayor']
prof_hm = df_cl.groupby('cluster_ward_k4_label')[hm_cols].mean().loc[orden_w4]
prof_z = (prof_hm - prof_hm.mean()) / prof_hm.std()

annot_hm = np.empty(prof_z.T.shape, dtype=object)
for r_i, col in enumerate(hm_cols):
    for c_i, grp in enumerate(orden_w4):
        z_v = prof_z.loc[grp, col]
        raw_v = prof_hm.loc[grp, col]
        if col in ['tasa_pobreza_ingresos', 'tasa_pobreza_multidimensional']:
            raw_s = f'{raw_v*100:.1f}%'
        elif col == 'poblacion_2024':
            raw_s = f'{raw_v/1000:.0f}k'
        elif col == 'pct_adulto_mayor':
            raw_s = f'{raw_v:.1f}%'
        else:
            raw_s = f'{raw_v:.1f}'
        annot_hm[r_i, c_i] = f'{z_v:+.2f}\n({raw_s})'

short_cols = ['Alta\nUrbana (16)', 'Alta\nCostera (6)', 'Media\nUrbana (43)', 'Baja /\nRural (40)']
sns.heatmap(prof_z.T, annot=annot_hm, fmt='', cmap='coolwarm', center=0, vmin=-1.5, vmax=1.5,
            xticklabels=short_cols, yticklabels=hm_labels, linewidths=0.6, ax=axes[1],
            cbar_kws={'label': 'Z-score entre centroides (Azul=Menor, Rojo=Mayor)'})
axes[1].set_xlabel('Perfil Jerárquico Ward (k=4)')
axes[1].set_title('Perfiles Jerárquicos Ward (k=4): Z-Score y Promedio Real\n(Separa Élite Urbana RM de Balnearios Costeros)', fontweight='bold')
plt.suptitle('Interpretación Multidimensional de los Perfiles Territoriales (Ward Jerárquico k=4)', fontsize=13.5, fontweight='bold')
plt.tight_layout()
plt.show()""")

add_md(r"""---
# SECCIÓN 4: Modelado Supervisado No Circular — Regresión con Penalización (`MAE`, `RMSE`, `MAPE`)

En lugar de entrenar un clasificador sobre las etiquetas producidas por `K-Means` (enfoque circular que arrojaba un `100%` artificial), formulamos **dos tareas de regresión supervisada sin fuga de datos** bajo validación estricta (`Train 80% = 84`, `Test 20% = 21` estratificado por región, con imputación y `StandardScaler` dentro de `Pipeline`):
- **Tarea A (Transversal Explicativa):** Predecir `conexiones_x1000hab` (2024) usando únicamente factores socioeconómicos, demográficos e infraestructura móvil. Comparamos `OLS` (sin penalización) frente a `RidgeCV (L2)`, `LassoCV (L1)`, `ElasticNetCV (L1+L2)`, `RidgeCV + log1p(y)`, `RandomForest` podado y `GradientBoosting` regularizado.
- **Tarea B (Proyección Temporal):** Proyectar `conexiones_x1000hab_2026` (Junio 2026) a partir de rezagos 2022–2024 y covariables estructurales, demostrando cómo la penalización corrige el sobreajuste de `OLS` por colinealidad entre rezagos.""")

add_code(r"""piv = df_series.pivot(index='cut_comuna', columns='anio', values='conexiones_x1000hab').reset_index()
piv.columns = ['cut_comuna'] + [f'fija_{c}' for c in piv.columns[1:]]
df_reg = df_cl.merge(piv, on='cut_comuna', how='left')

df_reg['log_poblacion'] = np.log1p(df_reg['poblacion_2024'])
df_reg['log_antenas'] = np.log1p(df_reg['antenas_x1000hab'])
df_reg['reg_coquimbo'] = (df_reg['num_region'] == 4).astype(float)
df_reg['reg_valparaiso'] = (df_reg['num_region'] == 5).astype(float)

feats_A = [
    'tasa_pobreza_ingresos', 'tasa_pobreza_multidimensional', 'delta_pobreza_20_22',
    'log_poblacion', 'pct_adulto_mayor', 'razon_dependencia', 'crecimiento_pob_20_24',
    'log_antenas', 'operadores_movil', 'pct_antenas_post2010',
    'reg_coquimbo', 'reg_valparaiso',
]
feats_B = ['fija_2022', 'fija_2023', 'fija_2024'] + feats_A

idx_all = np.arange(len(df_reg))
idx_tr, idx_te = train_test_split(idx_all, test_size=0.20, random_state=RANDOM_SEED, stratify=df_reg['num_region'].values)

def evaluar_suite(X_tr, X_te, y_tr, y_te, nombre_tarea, include_log_target=True):
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    scoring = ('neg_mean_absolute_error', 'neg_root_mean_squared_error', 'neg_mean_absolute_percentage_error', 'r2')
    modelos = [
        ('Dummy (Mediana)', DummyRegressor(strategy='median')),
        ('OLS (Sin penalización)', LinearRegression()),
        ('RidgeCV (Penal. L2)', RidgeCV(alphas=np.logspace(-3, 3, 100))),
        ('LassoCV (Penal. L1)', LassoCV(alphas=np.logspace(-3, 2, 100), cv=5, random_state=RANDOM_SEED, max_iter=15000)),
        ('ElasticNetCV (L1+L2)', ElasticNetCV(l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9, 0.95], alphas=np.logspace(-3, 2, 80), cv=5, random_state=RANDOM_SEED, max_iter=15000)),
    ]
    if include_log_target:
        modelos.append(('RidgeCV + log1p(y)', TransformedTargetRegressor(regressor=RidgeCV(alphas=np.logspace(-3, 3, 100)), func=np.log1p, inverse_func=np.expm1)))
    modelos.extend([
        ('RandomForest (Podado)', RandomForestRegressor(n_estimators=300, max_depth=4, min_samples_leaf=4, ccp_alpha=10.0, random_state=RANDOM_SEED, n_jobs=-1)),
        ('GradientBoosting (Reg.)', GradientBoostingRegressor(n_estimators=80, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=RANDOM_SEED)),
    ])
    filas, pipes, oofs, tests = [], {}, {}, {}
    for nombre, est in modelos:
        pipe = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler()), ('model', est)])
        res = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=scoring)
        oof = cross_val_predict(pipe, X_tr, y_tr, cv=cv)
        pipe.fit(X_tr, y_tr)
        yp = pipe.predict(X_te)
        pipes[nombre], oofs[nombre], tests[nombre] = pipe, oof, yp
        filas.append({
            'Modelo': nombre,
            'CV_MAE': float(-res['test_neg_mean_absolute_error'].mean()),
            'CV_MAE_std': float(res['test_neg_mean_absolute_error'].std()),
            'CV_RMSE': float(-res['test_neg_root_mean_squared_error'].mean()),
            'CV_RMSE_std': float(res['test_neg_root_mean_squared_error'].std()),
            'CV_MAPE_pct': float(-res['test_neg_mean_absolute_percentage_error'].mean() * 100.0),
            'CV_SMAPE_pct': smape(y_tr, oof),
            'CV_R2': float(res['test_r2'].mean()),
            'Test_MAE': float(mean_absolute_error(y_te, yp)),
            'Test_RMSE': float(root_mean_squared_error(y_te, yp)),
            'Test_MAPE_pct': float(mean_absolute_percentage_error(y_te, yp) * 100.0),
            'Test_SMAPE_pct': smape(y_te, yp),
            'Test_R2': float(r2_score(y_te, yp)),
        })
    return pd.DataFrame(filas), pipes, oofs, tests

XA, yA = df_reg[feats_A].values, df_reg['conexiones_x1000hab'].values
res_A, pipes_A, oof_A, test_A = evaluar_suite(XA[idx_tr], XA[idx_te], yA[idx_tr], yA[idx_te], 'Transversal', True)

XB, yB = df_reg[feats_B].values, df_reg['conexiones_x1000hab_2026'].values
res_B, pipes_B, oof_B, test_B = evaluar_suite(XB[idx_tr], XB[idx_te], yB[idx_tr], yB[idx_te], 'Temporal', False)

cols_print = ['Modelo', 'CV_MAE', 'CV_RMSE', 'CV_MAPE_pct', 'CV_R2', 'Test_MAE', 'Test_RMSE', 'Test_MAPE_pct', 'Test_R2']
print("=== TAREA A: REGRESIÓN TRANSVERSAL (target = conexiones_x1000hab 2024) ===")
print(res_A[cols_print].round(2).to_string(index=False))
print("\n=== TAREA B: PROYECCIÓN TEMPORAL (target = conexiones_x1000hab_2026) ===")
print(res_B[cols_print].round(2).to_string(index=False))

pred_A_full = np.empty(len(df_reg))
pred_A_full[idx_tr] = oof_A['ElasticNetCV (L1+L2)']
pred_A_full[idx_te] = test_A['ElasticNetCV (L1+L2)']
df_reg['split_set'] = np.where(np.isin(idx_all, idx_te), 'Test', 'Train')
df_reg['pred_transversal'] = np.round(pred_A_full, 2)
df_reg['residuo_transversal'] = np.round(yA - pred_A_full, 2)

pred_B_full = np.empty(len(df_reg))
pred_B_full[idx_tr] = oof_B['ElasticNetCV (L1+L2)']
pred_B_full[idx_te] = test_B['ElasticNetCV (L1+L2)']
df_reg['pred_temporal_2026'] = np.round(pred_B_full, 2)
df_reg['residuo_temporal_2026'] = np.round(yB - pred_B_full, 2)""")

add_code(r"""# 9. Efecto de la Penalización (Curva Alpha + Trayectoria de Coeficientes)
alphas_r = np.logspace(-2, 3.5, 50)
alphas_l = np.logspace(-2, 1.8, 50)
cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
ridge_rmse, ridge_mae, lasso_rmse, lasso_mae = [], [], [], []

for a in alphas_r:
    p = Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler()), ('m', Ridge(alpha=a))])
    sc = cross_validate(p, XA[idx_tr], yA[idx_tr], cv=cv, scoring=('neg_root_mean_squared_error', 'neg_mean_absolute_error'))
    ridge_rmse.append(-sc['test_neg_root_mean_squared_error'].mean())
    ridge_mae.append(-sc['test_neg_mean_absolute_error'].mean())

for a in alphas_l:
    p = Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler()),
                  ('m', Lasso(alpha=a, max_iter=15000, random_state=RANDOM_SEED))])
    sc = cross_validate(p, XA[idx_tr], yA[idx_tr], cv=cv, scoring=('neg_root_mean_squared_error', 'neg_mean_absolute_error'))
    lasso_rmse.append(-sc['test_neg_root_mean_squared_error'].mean())
    lasso_mae.append(-sc['test_neg_mean_absolute_error'].mean())

best_a_r = alphas_r[int(np.argmin(ridge_rmse))]
best_a_l = alphas_l[int(np.argmin(lasso_rmse))]

fig, axes = plt.subplots(1, 2, figsize=(16, 6.2))
ols_rmse = res_A.loc[res_A['Modelo'] == 'OLS (Sin penalización)', 'CV_RMSE'].values[0]
axes[0].semilogx(alphas_r, ridge_rmse, color='#2b8cbe', lw=2.3, label=f'Ridge L2 RMSE (óptimo α={best_a_r:.1f})')
axes[0].semilogx(alphas_l, lasso_rmse, color='#d95f02', lw=2.3, label=f'Lasso L1 RMSE (óptimo α={best_a_l:.2f})')
axes[0].semilogx(alphas_r, ridge_mae, color='#2b8cbe', linestyle='--', lw=1.6, alpha=0.85, label='Ridge L2 MAE')
axes[0].semilogx(alphas_l, lasso_mae, color='#d95f02', linestyle='--', lw=1.6, alpha=0.85, label='Lasso L1 MAE')
axes[0].axhline(ols_rmse, color='#444444', linestyle=':', lw=1.7, label=f'OLS sin penalización RMSE ({ols_rmse:.2f})')
axes[0].scatter([best_a_r], [min(ridge_rmse)], color='#2b8cbe', s=70, zorder=5)
axes[0].scatter([best_a_l], [min(lasso_rmse)], color='#d95f02', s=70, zorder=5)
axes[0].set_xlabel('Parámetro de Penalización α (escala log)')
axes[0].set_ylabel('Error en Validación Cruzada 5-Fold (conex./1.000 hab.)')
axes[0].set_title('Curva de Validación de Penalización (Ridge L2 vs. Lasso L1)\nControl de Varianza Frente a OLS Sin Penalización', fontweight='bold')
axes[0].legend(loc='upper left', fontsize=8.4, frameon=True)

pretty_feat_A = [
    'Pobreza ingresos', 'Pobreza multidim.', 'Δ Pobreza 20-22',
    'log(Población)', '% Adulto mayor', 'Razón dependencia', 'Crec. pob. 20-24',
    'log(Antenas/1k)', 'Operadores móvil', '% Antenas >=2010',
    'Región Coquimbo', 'Región Valparaíso'
]
coef_df = pd.DataFrame({
    'Feature': pretty_feat_A,
    'OLS (Sin penal.)': pipes_A['OLS (Sin penalización)'].named_steps['model'].coef_,
    'RidgeCV (L2)': pipes_A['RidgeCV (Penal. L2)'].named_steps['model'].coef_,
    'ElasticNetCV (L1+L2)': pipes_A['ElasticNetCV (L1+L2)'].named_steps['model'].coef_,
    'LassoCV (L1)': pipes_A['LassoCV (Penal. L1)'].named_steps['model'].coef_,
}).sort_values('ElasticNetCV (L1+L2)', key=np.abs, ascending=True)

y_f_idx = np.arange(len(coef_df))
h = 0.2
axes[1].barh(y_f_idx + 1.5 * h, coef_df['OLS (Sin penal.)'], height=h, color='#999999', label='OLS (sin penal.)')
axes[1].barh(y_f_idx + 0.5 * h, coef_df['RidgeCV (L2)'], height=h, color='#2b8cbe', label='Ridge L2')
axes[1].barh(y_f_idx - 0.5 * h, coef_df['ElasticNetCV (L1+L2)'], height=h, color='#1b9e77', label='ElasticNet (L1+L2)')
axes[1].barh(y_f_idx - 1.5 * h, coef_df['LassoCV (L1)'], height=h, color='#d95f02', label='Lasso L1 (selección)')
axes[1].axvline(0, color='black', lw=1.0)
axes[1].set_yticks(y_f_idx)
axes[1].set_yticklabels(coef_df['Feature'], fontsize=8.8)
axes[1].set_xlabel('Coeficiente Estandarizado (β)')
axes[1].set_title('Efecto de la Penalización sobre Coeficientes\n(Contracción L2 y Selección Dispersa L1)', fontweight='bold')
axes[1].legend(loc='lower right', fontsize=8.5, frameon=True)
plt.suptitle('Análisis de Regularización y Penalización en Regresión Comunal (Tarea A)', fontsize=13.5, fontweight='bold')
plt.tight_layout()
plt.show()""")

add_code(r"""# 10. Evaluación Integral con MAE, RMSE, MAPE y Diagnóstico de Residuos
fig, axes = plt.subplots(1, 3, figsize=(18.5, 6.2))
res_plot = res_A[res_A['Modelo'] != 'Dummy (Mediana)'].copy()
x_m = np.arange(len(res_plot))
w = 0.36
axes[0].bar(x_m - w / 2, res_plot['CV_MAE'], yerr=res_plot['CV_MAE_std'], capsize=3, width=w, color='#2b8cbe', alpha=0.9, label='CV MAE')
axes[0].bar(x_m + w / 2, res_plot['CV_RMSE'], yerr=res_plot['CV_RMSE_std'], capsize=3, width=w, color='#d95f02', alpha=0.9, label='CV RMSE')
for i, (_, r) in enumerate(res_plot.iterrows()):
    axes[0].text(i, max(r['CV_MAE'] + r['CV_MAE_std'], r['CV_RMSE'] + r['CV_RMSE_std']) + 2.5,
                 f"MAPE:\n{r['CV_MAPE_pct']:.1f}%", ha='center', va='bottom', fontsize=7.6, fontweight='bold')
short_models = ['OLS\n(Sin pen.)', 'Ridge\n(L2)', 'Lasso\n(L1)', 'ElasticNet\n(L1+L2)', 'Ridge+\nlog1p', 'RF\nPodado', 'GBR\nReg.']
axes[0].set_xticks(x_m)
axes[0].set_xticklabels(short_models, fontsize=8.2)
axes[0].set_ylim(0, 93)
axes[0].set_ylabel('Error en conex./1.000 hab.')
axes[0].set_title('Comparativa de Modelos (Tarea A, 5-Fold CV)\nMAE, RMSE y MAPE (%)', fontweight='bold')
axes[0].legend(loc='upper left', fontsize=8.5)

axes[1].scatter(yA[idx_tr], pred_A_full[idx_tr], color='#2b8cbe', alpha=0.65, s=45, label='Train OOF (n=84)')
axes[1].scatter(yA[idx_te], pred_A_full[idx_te], color='#d95f02', marker='D', s=65, edgecolors='black', lw=0.6,
                label='Test Independiente (n=21)', zorder=5)
lims_a = [0, max(yA.max(), pred_A_full.max()) * 1.07]
axes[1].plot(lims_a, lims_a, 'k--', lw=1.5, label='Predicción perfecta (y = ŷ)')
rmse_en = res_A.loc[res_A['Modelo'] == 'ElasticNetCV (L1+L2)', 'CV_RMSE'].values[0]
axes[1].fill_between(lims_a, np.array(lims_a) - rmse_en, np.array(lims_a) + rmse_en,
                     color='#888888', alpha=0.14, label=f'Banda ±1 RMSE ({rmse_en:.1f})')
off_a = {'Algarrobo': (-85, -30), 'Pirque': (-35, 30), 'San José de Maipo': (25, -24),
         'Petorca': (15, 22), 'Alhué': (15, -24), 'Juan Fernández': (22, 22)}
for _, row in df_reg.iloc[np.argsort(np.abs(df_reg['residuo_transversal']))[-6:]].iterrows():
    dx_a, dy_a = off_a.get(row['nombre_comuna'], (-15, 18))
    axes[1].annotate(row['nombre_comuna'], (row['conexiones_x1000hab'], row['pred_transversal']),
                     xytext=(row['conexiones_x1000hab'] + dx_a, row['pred_transversal'] + dy_a),
                     fontsize=7.8, fontweight='bold', arrowprops=dict(arrowstyle='-', color='#555555', lw=0.6))
mae_t_a = res_A.loc[res_A['Modelo'] == 'ElasticNetCV (L1+L2)', 'Test_MAE'].values[0]
rmse_t_a = res_A.loc[res_A['Modelo'] == 'ElasticNetCV (L1+L2)', 'Test_RMSE'].values[0]
mape_t_a = res_A.loc[res_A['Modelo'] == 'ElasticNetCV (L1+L2)', 'Test_MAPE_pct'].values[0]
axes[1].set_xlim(lims_a)
axes[1].set_ylim(0, 395)
axes[1].set_xlabel('Valor Real: Conexiones fijas / 1.000 hab. (2024)')
axes[1].set_ylabel('Predicción ElasticNet (conex./1.000 hab.)')
axes[1].set_title(f'Diagnóstico Transversal (ElasticNetCV)\nTest: MAE={mae_t_a:.1f} | RMSE={rmse_t_a:.1f} | MAPE={mape_t_a:.1f}%', fontweight='bold')
axes[1].legend(loc='upper left', fontsize=8.0)

axes[2].scatter(yB[idx_tr], pred_B_full[idx_tr], color='#1b9e77', alpha=0.65, s=45, label='Train OOF (n=84)')
axes[2].scatter(yB[idx_te], pred_B_full[idx_te], color='#e7298a', marker='D', s=65, edgecolors='black', lw=0.6,
                label='Test Independiente (n=21)', zorder=5)
lims_b = [0, max(yB.max(), pred_B_full.max()) * 1.12]
axes[2].plot(lims_b, lims_b, 'k--', lw=1.5, label='Predicción perfecta')
off_b = {'Alhué': (-70, 22), 'Panquehue': (-65, 35), 'Isla de Pascua': (22, -32), 'Papudo': (-70, 28), 'Llaillay': (25, -28)}
for _, row in df_reg.iloc[np.argsort(np.abs(df_reg['residuo_temporal_2026']))[-5:]].iterrows():
    dx_b, dy_b = off_b.get(row['nombre_comuna'], (-25, 24))
    axes[2].annotate(row['nombre_comuna'], (row['conexiones_x1000hab_2026'], row['pred_temporal_2026']),
                     xytext=(row['conexiones_x1000hab_2026'] + dx_b, row['pred_temporal_2026'] + dy_b),
                     fontsize=7.8, fontweight='bold', arrowprops=dict(arrowstyle='-', color='#555555', lw=0.6))
mae_t_b = res_B.loc[res_B['Modelo'] == 'ElasticNetCV (L1+L2)', 'Test_MAE'].values[0]
rmse_t_b = res_B.loc[res_B['Modelo'] == 'ElasticNetCV (L1+L2)', 'Test_RMSE'].values[0]
mape_t_b = res_B.loc[res_B['Modelo'] == 'ElasticNetCV (L1+L2)', 'Test_MAPE_pct'].values[0]
r2_t_b = res_B.loc[res_B['Modelo'] == 'ElasticNetCV (L1+L2)', 'Test_R2'].values[0]
axes[2].set_xlim(lims_b)
axes[2].set_ylim(lims_b)
axes[2].set_xlabel('Valor Real: Conexiones fijas / 1.000 hab. (Jun 2026)')
axes[2].set_ylabel('Proyección ElasticNet (conex./1.000 hab.)')
axes[2].set_title(f'Proyección Temporal 2022–2024 → Jun 2026\nTest: MAE={mae_t_b:.1f} | RMSE={rmse_t_b:.1f} | MAPE={mape_t_b:.1f}% | R²={r2_t_b:.3f}', fontweight='bold')
axes[2].legend(loc='upper left', fontsize=8.0)

plt.suptitle('Evaluación de Regresión Penalizada mediante MAE, RMSE y MAPE (Sin Circularidad)', fontsize=13.5, fontweight='bold')
plt.tight_layout()
plt.show()""")

add_md(r"""---
# SECCIÓN 5: Conclusiones Técnicas e Implicancias de Política Pública

1. **Rigor de datos sin proxies artificiales:** Al sustituir `pct_ruralidad_proxy` por indicadores reales de edad (`% adulto mayor 65+`), pobreza multidimensional y series históricas 2019–2026, desaparece la doble ponderación poblacional y se transparenta el corte histórico `1988–2015` del catastro móvil de estaciones base.
2. **Aporte real del Clustering Jerarquizado (Ward k=4):** Mientras `K-Means` en `k=3` captura macro-perfiles (`Silhouette = 0.330`), el dendrograma de Ward revela un cuarto estrato clave: los **6 balnearios costeros de Valparaíso** (`Papudo`, `Zapallar`, `Algarrobo`, `El Quisco`, `El Tabo`, `Santo Domingo`), cuyas tasas per cápita están infladas por **segundas viviendas**, diferenciándolos de las **16 comunas de alta conectividad urbana consolidada** (`pobreza = 3.2%`).
3. **Penalización y Métricas `MAE`, `RMSE`, `MAPE` sin circularidad:**
   - En **regresión transversal** (sin rezagos de red fija), `ElasticNetCV (L1+L2)` y `RidgeCV (L2)` superan a `OLS` en 5-Fold CV (`MAE = 42.5 vs. 44.6`, `RMSE = 53.8 vs. 54.9`, `R² = 0.54 vs. 0.51`) y generalizan en Test con `MAE = 45.4` y `MAPE = 25.3%`. El contraste `RMSE > MAE` muestra cómo los balnearios atípicos castigan el error cuadrático, mientras `RidgeCV + log1p(y)` reduce el `MAPE` en CV a `46.2%` al suavizar denominadores bajos como `Río Hurtado` (9.01 conex./1k).
   - En **proyección temporal (2022–2024 → Jun 2026)**, la colinealidad entre rezagos provoca sobreajuste en `OLS` (`RMSE Test = 44.81`), el cual se reduce consistentemente mediante penalización L1/L2 (`ElasticNetCV Test RMSE = 40.53`, `MAE = 18.06`, `MAPE = 7.7%`, `R² = 0.88`) y regularización de ensamble (`GradientBoosting Test RMSE = 32.83`, `R² = 0.92`).
4. **Priorización territorial:** Los cuadrantes fija–móvil y el mapa espacial identifican comunas de **doble rezago** (`María Pinto`, `Río Hurtado`, `Catemu`, `Isla de Pascua`) y de **dependencia móvil/vial** (`La Higuera`, `Paiguano`, `San José de Maipo`) donde deben focalizarse los subsidios del Fondo de Desarrollo de las Telecomunicaciones (FDT).""")


# ============================================================
# EJECUCIÓN CELDA POR CELDA Y CAPTURA DE OUTPUTS
# ============================================================
print("Iniciando generación y ejecución del notebook oficial...")

exec_globals = {}
exec_count = 1
os.chdir(BASE_DIR)

for idx, cell in enumerate(cells):
    if cell["cell_type"] == "code":
        code = "".join(cell["source"])
        cell["execution_count"] = exec_count
        exec_count += 1

        stdout_capture = io.StringIO()
        figures_captured = []

        import matplotlib.pyplot as plt_mod

        def custom_show():
            fig = plt_mod.gcf()
            buf = io.BytesIO()
            fig.savefig(buf, format='png', dpi=130, bbox_inches='tight')
            buf.seek(0)
            figures_captured.append(base64.b64encode(buf.read()).decode('utf-8'))
            plt_mod.close(fig)

        old_show = plt_mod.show
        plt_mod.show = custom_show
        try:
            with contextlib.redirect_stdout(stdout_capture):
                exec(code, exec_globals)
        except Exception as e:
            print(f"Error ejecutando celda {idx}: {e}")
            raise
        finally:
            plt_mod.show = old_show

        stdout_str = stdout_capture.getvalue()
        if stdout_str:
            cell["outputs"].append({
                "name": "stdout",
                "output_type": "stream",
                "text": [line + "\n" for line in stdout_str.splitlines()]
            })
        for fig_b64 in figures_captured:
            cell["outputs"].append({
                "data": {"image/png": fig_b64, "text/plain": ["<Figure size ...>"]},
                "metadata": {},
                "output_type": "display_data"
            })
        print(f"  Celda {idx:02d} ejecutada con éxito (outputs: {len(cell['outputs'])})")

notebook_data = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": sys.version.split()[0],
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
    json.dump(notebook_data, f, indent=1, ensure_ascii=False)

print(f"\n[OK] Notebook generado y ejecutado: {NOTEBOOK_PATH} ({os.path.getsize(NOTEBOOK_PATH)/1024:.1f} KB)")
