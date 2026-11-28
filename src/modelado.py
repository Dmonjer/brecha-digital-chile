"""
Script de Modelado Estadístico y Machine Learning:
"Análisis de la Brecha Digital y Calidad de Red en Chile – Macrozona Centro-Norte"

Mejoras metodológicas integradas tras auditoría y feedback docente:
  1. Eliminación de proxy sintético redundante (pct_ruralidad_proxy) y uso de
     variables demográficas, socioeconómicas y móviles reales sin fuga de datos.
  2. Clustering dual: K-Means + Clustering Jerárquico Aglomerativo (Ward, Complete,
     Average) con Dendrograma, Correlación Cofenética, Silueta por muestra y
     selección penalizada de k (Calinski-Harabasz, Davies-Bouldin, GMM BIC/AIC).
  3. Modelado supervisado no circular mediante Regresión con Penalización
     (OLS vs Ridge L2, Lasso L1, ElasticNet L1+L2, Ridge log1p, RF y GBR
     regularizados), evaluado rigurosamente con MAE, RMSE, MAPE, SMAPE y R2.
  4. Dos formulaciones complementarias:
       - Tarea A (Transversal): explicar/predecir conexiones_x1000hab desde
         factores socioeconómicos, demográficos e infraestructura móvil.
       - Tarea B (Temporal): proyectar conexiones_x1000hab_2026 desde rezagos
         2022-2024 + covariables, evidenciando cómo la penalización controla el
         sobreajuste por colinealidad.
  5. Rediseño integral de 10 visualizaciones de alta resolución (incluyendo mapa
     geoespacial con 13.791 antenas, series 2019-2026, cuadrantes y curvas alpha).

Ejecutar con: py -3 src/modelado.py
"""
import io
import os
import sys
import warnings

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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
    ElasticNet,
    ElasticNetCV,
    Lasso,
    LassoCV,
    LinearRegression,
    Ridge,
    RidgeCV,
)
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
    silhouette_samples,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

if hasattr(sys.stdout, 'buffer'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURACIÓN GLOBAL Y RUTAS
# ============================================================
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
PROC_DIR = os.path.join(BASE_DIR, 'data', 'processed')
DATA_PATH = os.path.join(PROC_DIR, 'dataset_comunas_chile.csv')
SERIES_PATH = os.path.join(PROC_DIR, 'series_fija_anual_macrozona.csv')
GEO_PATH = os.path.join(PROC_DIR, 'antenas_geo_macrozona.csv')
FIG_PATH = os.path.join(BASE_DIR, 'outputs', 'figures')
MOD_PATH = os.path.join(BASE_DIR, 'outputs', 'models')
TAB_PATH = os.path.join(BASE_DIR, 'outputs', 'tables')

for p in [FIG_PATH, MOD_PATH, TAB_PATH]:
    os.makedirs(p, exist_ok=True)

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

REGION_COLORS = {
    4: '#d95f02',   # Coquimbo - Naranja
    5: '#2b8cbe',   # Valparaíso - Azul
    13: '#1b9e77',  # Metropolitana - Verde
}
REGION_NAMES = {4: 'Coquimbo (IV)', 5: 'Valparaíso (V)', 13: 'Metropolitana (RM)'}

WARD4_COLORS = {
    'Alta urbana consolidada': '#1b9e77',
    'Alta costera / balnearios': '#00a8cc',
    'Media urbano-residencial': '#386cb0',
    'Baja / rural-periférica': '#d95f02',
}


def smape(y_true, y_pred):
    """Symmetric Mean Absolute Percentage Error (%)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    mask = denom > 0
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask]) / denom[mask]) * 100.0)


def limpiar_salidas_previas():
    """Elimina figuras y modelos obsoletos de iteraciones previas."""
    for folder in [FIG_PATH, MOD_PATH]:
        for fname in os.listdir(folder):
            if fname.endswith(('.png', '.pkl')):
                os.remove(os.path.join(folder, fname))


# ============================================================
# 1. CARGA DE DATOS
# ============================================================
def cargar_datos():
    print("1. Cargando datasets procesados (Macrozona Centro-Norte)...")
    df = pd.read_csv(DATA_PATH, encoding='utf-8-sig')
    df = df.drop_duplicates(subset=['cut_comuna']).sort_values('cut_comuna').reset_index(drop=True)
    df_series = pd.read_csv(SERIES_PATH, encoding='utf-8-sig')
    df_geo = pd.read_csv(GEO_PATH, encoding='utf-8-sig')

    print(f"   - Comunas: {df.shape[0]} | Variables: {df.shape[1]} | Nulos: {int(df.isnull().sum().sum())}")
    print(f"   - Panel longitudinal: {len(df_series)} registros (2019-2026)")
    print(f"   - Estaciones base geolocalizadas: {len(df_geo):,}")
    return df, df_series, df_geo


# ============================================================
# 2. EDA Y VISUALIZACIONES EXPLORATORIAS REDISEÑADAS (FIGURAS 01-05)
# ============================================================
def eda_y_graficos(df, df_series, df_geo):
    print("\n2. Ejecutando EDA y generando visualizaciones mejoradas (01 a 05)...")

    # Estadísticas clave sin truncar
    df_eda = df.copy()
    df_eda['pobreza_ing_pct'] = df_eda['tasa_pobreza_ingresos'] * 100.0
    df_eda['pobreza_md_pct'] = df_eda['tasa_pobreza_multidimensional'] * 100.0

    resumen_cols = [
        'conexiones_x1000hab', 'antenas_x1000hab', 'ratio_movil_fija',
        'pobreza_ing_pct', 'pobreza_md_pct', 'poblacion_2024',
        'pct_adulto_mayor', 'operadores_movil', 'crecimiento_fija_23_26'
    ]
    print(df_eda[resumen_cols].describe().round(2).to_string())

    # ----------------------------------------------------------
    # FIGURA 01: Distribuciones Regionales (Violín + Boxplot)
    # ----------------------------------------------------------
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
    fig.savefig(os.path.join(FIG_PATH, '01_distribuciones_regionales.png'), dpi=160, bbox_inches='tight')
    plt.close(fig)
    print("   -> 01_distribuciones_regionales.png")

    # ----------------------------------------------------------
    # FIGURA 02: Correlación Dual (Spearman arriba / Pearson abajo)
    # ----------------------------------------------------------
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

    # Combinada: triángulo inferior = Pearson, triángulo superior = Spearman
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
                 '(* p<0.05, ** p<0.01, *** p<0.001 | N=105 comunas)',
                 fontweight='bold', fontsize=12)
    plt.xticks(rotation=35, ha='right')
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_PATH, '02_correlacion_spearman_pearson.png'), dpi=160, bbox_inches='tight')
    plt.close(fig)
    print("   -> 02_correlacion_spearman_pearson.png")

    # ----------------------------------------------------------
    # FIGURA 03: Mapa Geoespacial de Estaciones Base y Comunas
    # ----------------------------------------------------------
    # Calcular centroide mediano de cada comuna continental a partir de sus antenas
    df_cont_geo = df_geo[(df_geo['lat'] > -34.5) & (df_geo['lon'] > -73.0)].copy()
    com_coords = df_cont_geo.groupby('comuna_canon', as_index=False)[['lat', 'lon']].median()

    df_map = df_eda.copy()
    df_map['comuna_canon'] = df_map['nombre_comuna'].str.strip().str.lower()
    # Normalizar llaves para cruce exacto con geo
    import unicodedata
    def _n(s):
        s = ''.join(c for c in unicodedata.normalize('NFD', str(s).lower().strip()) if unicodedata.category(c) != 'Mn')
        s = ' '.join(s.replace('-', ' ').replace("'", ' ').split())
        return {'paiguano': 'paihuano', 'tiltil': 'til til', 'llayllay': 'llay llay'}.get(s, s)
    df_map['comuna_canon'] = df_map['nombre_comuna'].apply(_n)
    df_map = df_map.merge(com_coords, on='comuna_canon', how='inner')

    fig, axes = plt.subplots(1, 2, figsize=(16, 7.5))

    # Panel izquierdo: Macrozona continental completa
    axes[0].scatter(df_cont_geo['lon'], df_cont_geo['lat'], s=3, alpha=0.14, color='#7f8c8d',
                    label='Estaciones base (1988-2015, n=13.784 cont.)')
    sc_m = axes[0].scatter(
        df_map['lon'], df_map['lat'],
        c=df_map['conexiones_x1000hab'], cmap='RdYlGn',
        s=np.clip(np.sqrt(df_map['poblacion_2024']) * 0.25, 25, 220),
        edgecolors='black', linewidth=0.6, alpha=0.92, vmin=30, vmax=400, zorder=4
    )
    cbar_m = plt.colorbar(sc_m, ax=axes[0], fraction=0.04, pad=0.02)
    cbar_m.set_label('Conexiones fijas / 1.000 hab.')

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
    axes[0].set_title('Macrozona Centro-Norte Continental (IV, V y RM)\nAntenas Móviles + Penetración Fija Comunal',
                      fontweight='bold')
    axes[0].legend(loc='lower right', fontsize=8.5, frameon=True)
    axes[0].text(0.02, 0.03,
                 'Nota insular (fuera de escala):\n• Isla de Pascua: 4 antenas | 138.4 fijas/1k\n• Juan Fernández: 3 antenas | 135.0 fijas/1k',
                 transform=axes[0].transAxes, fontsize=8, va='bottom',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='#f8f9fa', edgecolor='#bbbbbb'))

    # Panel derecho: Zoom Región Metropolitana y Valles Periféricos
    df_rm_geo = df_cont_geo[(df_cont_geo['lon'].between(-71.45, -70.25)) & (df_cont_geo['lat'].between(-34.05, -32.95))]
    df_map_rm = df_map[(df_map['lon'].between(-71.45, -70.25)) & (df_map['lat'].between(-34.05, -32.95))]
    axes[1].scatter(df_rm_geo['lon'], df_rm_geo['lat'], s=5, alpha=0.18, color='#34495e',
                    label='Antenas móviles geolocalizadas')
    sc_rm = axes[1].scatter(
        df_map_rm['lon'], df_map_rm['lat'],
        c=df_map_rm['conexiones_x1000hab'], cmap='RdYlGn',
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
    axes[1].set_title('Zoom Gran Santiago y Periferia Rural RM\nContraste Centro-Oriente vs. Periferia Sur/Poniente',
                      fontweight='bold')
    axes[1].legend(loc='lower left', fontsize=8.5, frameon=True)

    plt.suptitle('Distribución Espacial de la Brecha Digital e Infraestructura Celular (SUBTEL)',
                 fontsize=13.5, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_PATH, '03_mapa_geoespacial_macrozona.png'), dpi=160, bbox_inches='tight')
    plt.close(fig)
    print("   -> 03_mapa_geoespacial_macrozona.png")

    # ----------------------------------------------------------
    # FIGURA 04: Pobreza vs Conectividad + Cuadrantes Fija/Móvil
    # ----------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))

    # Panel A: Pobreza vs Fija con leyenda categórica discreta (sin colorbar encimado)
    for reg in [4, 5, 13]:
        sub = df_eda[df_eda['num_region'] == reg]
        axes[0].scatter(
            sub['pobreza_ing_pct'], sub['conexiones_x1000hab'],
            c=REGION_COLORS[reg], label=REGION_NAMES[reg],
            s=np.clip(np.sqrt(sub['poblacion_2024']) * 0.25, 30, 220),
            alpha=0.78, edgecolors='white', linewidth=0.7
        )
    # Línea de tendencia OLS + R2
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

    # Panel B: Cuadrantes estratégicos Fija vs Móvil
    med_fija = df_eda['conexiones_x1000hab'].median()
    med_ant = df_eda['antenas_x1000hab'].median()

    for reg in [4, 5, 13]:
        sub = df_eda[df_eda['num_region'] == reg]
        axes[1].scatter(
            sub['conexiones_x1000hab'], sub['antenas_x1000hab'],
            c=REGION_COLORS[reg], label=REGION_NAMES[reg],
            s=np.clip(np.sqrt(sub['poblacion_2024']) * 0.25, 30, 220),
            alpha=0.78, edgecolors='white', linewidth=0.7
        )
    axes[1].axvline(med_fija, color='#444444', linestyle='--', lw=1.3)
    axes[1].axhline(med_ant, color='#444444', linestyle='--', lw=1.3)
    axes[1].set_yscale('log')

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
    axes[1].set_ylim(0.26, 9.5)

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
    axes[1].set_title('Tipología Estratégica en 4 Cuadrantes: Red Fija vs. Red Móvil\n'
                      f'(Medianas: {med_fija:.1f} fijas/1k | {med_ant:.2f} antenas/1k)', fontweight='bold')

    plt.suptitle('Relación Socioeconómica y Complementariedad Tecnológica Fija–Móvil',
                 fontsize=13.5, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_PATH, '04_scatter_pobreza_cuadrantes.png'), dpi=160, bbox_inches='tight')
    plt.close(fig)
    print("   -> 04_scatter_pobreza_cuadrantes.png")

    # ----------------------------------------------------------
    # FIGURA 05: Evolución Temporal 2019-2026 y Ranking Homologado
    # ----------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))

    # Panel A: Trayectoria longitudinal 2019-2026 por región y casos de salto acelerado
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
    axes[0].set_title('Trayectoria Longitudinal 2019–2026\nMedianas Regionales y Despegues Rurales Acelerados',
                      fontweight='bold')
    axes[0].legend(loc='upper left', fontsize=8.5, frameon=True)

    # Panel B: Ranking Top 10 vs Bottom 10 con EJE X HOMOLOGADO (0 a 460)
    df_sort = df_eda.sort_values('conexiones_x1000hab')
    extremos = pd.concat([df_sort.head(10), df_sort.tail(10)])
    y_pos = np.arange(len(extremos))
    bar_colors = [REGION_COLORS[r] for r in extremos['num_region']]

    axes[1].barh(y_pos, extremos['conexiones_x1000hab'], color=bar_colors, alpha=0.88, edgecolor='white')
    axes[1].axvline(df_eda['conexiones_x1000hab'].median(), color='#222222', linestyle='--', lw=1.5,
                    label=f"Mediana macrozona ({df_eda['conexiones_x1000hab'].median():.1f})")
    axes[1].axhline(9.5, color='#888888', linestyle=':', lw=1.2)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(extremos['nombre_comuna'], fontsize=8.8)
    axes[1].set_xlim(0, 485)
    axes[1].set_xlabel('Conexiones fijas / 1.000 hab. (2024)')
    axes[1].set_title('Top 10 Mayor vs. Top 10 Menor Conectividad Fija\n(Mismo eje X para comparación visual sin distorsión)',
                      fontweight='bold')

    for i, (_, row) in enumerate(extremos.iterrows()):
        axes[1].text(row['conexiones_x1000hab'] + 5, i,
                     f"{row['conexiones_x1000hab']:.1f}  (ant: {row['antenas_x1000hab']:.1f}/1k)",
                     va='center', fontsize=7.6)

    axes[1].text(270, 3.0,
                 'Brecha extrema 48×:\nRío Hurtado (9.0) vs.\nAlgarrobo (431.9, efecto\nsegundas viviendas)',
                 fontsize=8.3, bbox=dict(boxstyle='round,pad=0.35', facecolor='#fff8e7', edgecolor='#d95f02'))
    legend_regs = [Line2D([0], [0], color=REGION_COLORS[r], lw=6, label=REGION_NAMES[r]) for r in [4, 5, 13]]
    legend_regs.append(Line2D([0], [0], color='#222222', linestyle='--', lw=1.5, label='Mediana macrozona'))
    axes[1].legend(handles=legend_regs, loc='lower right', fontsize=8.2, frameon=True)

    plt.suptitle('Dinámica Temporal (2019–2026) y Extremos de la Brecha Digital Comunal',
                 fontsize=13.5, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_PATH, '05_evolucion_temporal_ranking.png'), dpi=160, bbox_inches='tight')
    plt.close(fig)
    print("   -> 05_evolucion_temporal_ranking.png")

    return df_eda


# ============================================================
# 3. CLUSTERING DUAL: K-MEANS + JERARQUIZADO + SELECCIÓN PENALIZADA (FIGURAS 06-08)
# ============================================================
def clustering_comparativo(df):
    print("\n3. Ejecutando Clustering Comparativo (K-Means vs. Jerárquico Aglomerativo)...")

    # Features limpias (sin proxy sintético redundante)
    df_cl = df.copy()
    df_cl['log_poblacion'] = np.log1p(df_cl['poblacion_2024'])
    df_cl['log_antenas'] = np.log1p(df_cl['antenas_x1000hab'])

    cluster_cols = [
        'conexiones_x1000hab',   # Penetración fija residencial
        'log_antenas',           # Densidad infraestructura móvil (log)
        'tasa_pobreza_ingresos', # Vulnerabilidad por ingresos
        'log_poblacion',         # Escala demográfica (log)
        'pct_adulto_mayor',      # Estructura etaria real (INE)
    ]

    scaler_cl = StandardScaler()
    X_cl = scaler_cl.fit_transform(df_cl[cluster_cols].values)
    joblib.dump(scaler_cl, os.path.join(MOD_PATH, 'scaler_clustering.pkl'))

    # Evaluación multi-criterio k=1..8
    ks_all = list(range(1, 9))
    ks_eval = list(range(2, 9))
    wcss = []
    km_sil, km_ch, km_db = [], [], []
    ward_sil, gmm_bic, gmm_aic, ari_scores = [], [], [], []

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
            gmm_aic.append(gmm.aic(X_cl))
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
    df_k_eval.to_csv(os.path.join(TAB_PATH, 'clustering_evaluacion_k.csv'), index=False)
    print("\n   Evaluación multi-criterio por k:")
    print(df_k_eval.to_string(index=False))

    # Comparación de métodos de enlace jerárquico
    linkage_rows = []
    for method in ['ward', 'complete', 'average']:
        Z_m = linkage(X_cl, method=method)
        coph_r, _ = cophenet(Z_m, pdist(X_cl))
        sil3 = silhouette_score(X_cl, fcluster(Z_m, 3, criterion='maxclust'))
        sil4 = silhouette_score(X_cl, fcluster(Z_m, 4, criterion='maxclust'))
        linkage_rows.append({
            'Metodo_Enlace': method.capitalize(),
            'Correlacion_Cofenetica': round(float(coph_r), 4),
            'Silhouette_k3': round(float(sil3), 4),
            'Silhouette_k4': round(float(sil4), 4),
        })
    df_link = pd.DataFrame(linkage_rows)
    df_link.to_csv(os.path.join(TAB_PATH, 'clustering_enlaces_jerarquicos.csv'), index=False)
    print("\n   Comparación de métodos jerárquicos:")
    print(df_link.to_string(index=False))

    # K-Means final (k=3)
    km_final = KMeans(n_clusters=3, init='k-means++', n_init=40, max_iter=500, random_state=RANDOM_SEED)
    km_labels = km_final.fit_predict(X_cl)
    joblib.dump(km_final, os.path.join(MOD_PATH, 'kmeans_model.pkl'))
    df_cl['cluster_kmeans'] = km_labels

    # Etiquetado semántico K-Means k=3
    raw_cols = ['conexiones_x1000hab', 'antenas_x1000hab', 'tasa_pobreza_ingresos', 'poblacion_2024', 'pct_adulto_mayor']
    stats_km = df_cl.groupby('cluster_kmeans')[raw_cols].mean()
    z_km = (stats_km - stats_km.mean()) / stats_km.std()
    sc_km = z_km['conexiones_x1000hab'] + z_km['antenas_x1000hab'] - z_km['tasa_pobreza_ingresos']
    rank_km = sc_km.rank()
    et_km = {
        c: ('Alta conectividad' if r == rank_km.max() else ('Baja conectividad' if r == rank_km.min() else 'Conectividad media'))
        for c, r in rank_km.items()
    }
    df_cl['cluster_kmeans_label'] = df_cl['cluster_kmeans'].map(et_km)

    # Distancias euclídeas al centroide K-Means
    centros = km_final.cluster_centers_
    df_cl['dist_centroide'] = [float(np.linalg.norm(X_cl[i] - centros[km_labels[i]])) for i in range(len(X_cl))]

    # Clustering Jerárquico Ward (k=3 y k=4)
    agg_k4 = AgglomerativeClustering(n_clusters=4, linkage='ward')
    w4_raw = agg_k4.fit_predict(X_cl)
    df_cl['cluster_ward_k3'] = fcluster(Z_ward, 3, criterion='maxclust')
    df_cl['cluster_ward_k4'] = w4_raw

    # Etiquetado semántico automático de Ward k=4 (distinguiendo Alta Urbana vs Alta Costera)
    stats_w4 = df_cl.groupby('cluster_ward_k4')[raw_cols].mean()
    alta_dos = stats_w4.nlargest(2, 'conexiones_x1000hab').index.tolist()
    # De los 2 de alta conectividad, el de menor población y mayor densidad antenas corresponde a Balnearios/Segundas Viviendas
    if stats_w4.loc[alta_dos[0], 'poblacion_2024'] < stats_w4.loc[alta_dos[1], 'poblacion_2024']:
        c_costa, c_urb_alta = alta_dos[0], alta_dos[1]
    else:
        c_costa, c_urb_alta = alta_dos[1], alta_dos[0]
    restantes = [c for c in stats_w4.index if c not in alta_dos]
    if stats_w4.loc[restantes[0], 'conexiones_x1000hab'] < stats_w4.loc[restantes[1], 'conexiones_x1000hab']:
        c_baja, c_media = restantes[0], restantes[1]
    else:
        c_baja, c_media = restantes[1], restantes[0]

    et_w4 = {
        c_urb_alta: 'Alta urbana consolidada',
        c_costa: 'Alta costera / balnearios',
        c_media: 'Media urbano-residencial',
        c_baja: 'Baja / rural-periférica',
    }
    df_cl['cluster_ward_k4_label'] = df_cl['cluster_ward_k4'].map(et_w4)

    print("\n   Perfiles Clustering Jerárquico Ward (k=4, medias reales sin winsorizar):")
    prof_w4 = df_cl.groupby('cluster_ward_k4_label')[raw_cols].agg('mean').round(2)
    prof_w4['n_comunas'] = df_cl['cluster_ward_k4_label'].value_counts()
    orden_w4 = ['Alta urbana consolidada', 'Alta costera / balnearios', 'Media urbano-residencial', 'Baja / rural-periférica']
    prof_w4 = prof_w4.loc[orden_w4, ['n_comunas'] + raw_cols]
    print(prof_w4.to_string())
    prof_w4.to_csv(os.path.join(TAB_PATH, 'perfiles_clustering_ward_k4.csv'))

    # ----------------------------------------------------------
    # FIGURA 06: Selección Penalizada de k + Silueta por Muestra
    # ----------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    # Panel A: Elbow desde k=1 + Calinski-Harabasz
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

    # Panel B: Silhouette K-Means vs Ward + GMM BIC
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

    # Panel C: Silhouette por muestra para Ward k=4 (revela cohesión y comunas fronterizas)
    sil_vals = silhouette_samples(X_cl, df_cl['cluster_ward_k4'])
    df_cl['silhouette_ward4'] = sil_vals
    y_lower = 10
    sil_short = {
        'Alta urbana consolidada': 'Alta Urbana',
        'Alta costera / balnearios': 'Alta Costera',
        'Media urbano-residencial': 'Media',
        'Baja / rural-periférica': 'Baja',
    }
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

    plt.suptitle('Validación Multi-Criterio y Penalizada de la Segmentación Comunal',
                 fontsize=13.5, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_PATH, '06_seleccion_k_penalizada_silueta.png'), dpi=160, bbox_inches='tight')
    plt.close(fig)
    print("   -> 06_seleccion_k_penalizada_silueta.png")

    # ----------------------------------------------------------
    # FIGURA 07: Dendrograma Jerárquico Completo (105 Comunas)
    # ----------------------------------------------------------
    # Para que las etiquetas queden con código de región y orden visual limpio
    labels_dend = [f"{r['nombre_comuna']} ({'IV' if r['num_region']==4 else ('V' if r['num_region']==5 else 'RM')})"
                   for _, r in df_cl.iterrows()]
    # Altura exacta de corte para k=4 y k=3 en Ward linkage
    h_cut_k4 = 0.5 * (Z_ward[-4, 2] + Z_ward[-3, 2])
    h_cut_k3 = 0.5 * (Z_ward[-3, 2] + Z_ward[-2, 2])

    fig = plt.figure(figsize=(18, 9.8))
    gs = fig.add_gridspec(2, 1, height_ratios=[3.6, 1.0], hspace=0.65)

    ax_d = fig.add_subplot(gs[0])
    dendrogram(
        Z_ward,
        labels=labels_dend,
        color_threshold=h_cut_k4,
        above_threshold_color='#555555',
        leaf_font_size=7.2,
        leaf_rotation=90,
        ax=ax_d,
    )
    ax_d.axhline(h_cut_k4, color='#d95f02', linestyle='--', lw=1.8,
                 label=f'Corte k=4 (h={h_cut_k4:.2f}): separa Balnearios Costeros vs. Alta Urbana RM')
    ax_d.axhline(h_cut_k3, color='#1b9e77', linestyle=':', lw=1.8,
                 label=f'Corte macro k=3 (h={h_cut_k3:.2f}): Alta / Media / Baja (ARI vs K-Means = {ari_scores[1]:.3f})')
    ax_d.set_ylabel('Distancia Euclidiana de Ward')
    ax_d.set_title('Dendrograma del Clustering Jerárquico Aglomerativo (Enlace de Ward, N=105 Comunas)',
                   fontweight='bold', fontsize=12.5)
    ax_d.legend(loc='upper right', fontsize=9.2, frameon=True)

    # Panel inferior: comparación de enlaces jerárquicos (Correlación Cofenética y Silueta)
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

    fig.savefig(os.path.join(FIG_PATH, '07_dendrograma_jerarquico.png'), dpi=160, bbox_inches='tight')
    plt.close(fig)
    print("   -> 07_dendrograma_jerarquico.png")

    # ----------------------------------------------------------
    # FIGURA 08: PCA Biplot Anotado + Heatmap Semántico Ward k=4
    # ----------------------------------------------------------
    pca = PCA(n_components=2, random_state=RANDOM_SEED)
    X_pca = pca.fit_transform(X_cl)
    var_exp = pca.explained_variance_ratio_
    loadings = pca.components_.T

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.8))

    for lbl_name in orden_w4:
        mask = (df_cl['cluster_ward_k4_label'] == lbl_name).values
        axes[0].scatter(X_pca[mask, 0], X_pca[mask, 1], c=WARD4_COLORS[lbl_name],
                        label=f"{lbl_name} (n={mask.sum()})", s=58, alpha=0.82, edgecolors='white', lw=0.5)

    # Flechas de carga (Biplot)
    var_short = ['Fija / 1k', 'log(Antenas/1k)', 'Pobreza Ing.', 'log(Población)', '% Adulto Mayor']
    scale_vec = 2.6
    vec_offsets = [(0.15, 0.22), (-0.10, 0.28), (-0.25, -0.25), (0.35, 0.22), (-0.45, 0.12)]
    for i, txt in enumerate(var_short):
        vx, vy = loadings[i, 0] * scale_vec, loadings[i, 1] * scale_vec
        dx_v, dy_v = vec_offsets[i]
        axes[0].arrow(0, 0, vx, vy, color='#222222', width=0.015, head_width=0.09, length_includes_head=True, zorder=5)
        axes[0].text(vx + dx_v, vy + dy_v, txt, color='#111111', fontsize=8.3, fontweight='bold', ha='center', va='center',
                     bbox=dict(boxstyle='round,pad=0.14', facecolor='#fffef2', alpha=0.88, edgecolor='#aaaaaa'))

    # Etiquetar comunas emblemáticas y atípicas (en lugar de X sin nombre)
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
    axes[0].set_title(f'PCA Biplot con Vectores de Carga y Perfiles Ward (k=4)\n(Varianza acumulada = {sum(var_exp):.1%})',
                      fontweight='bold')
    axes[0].legend(loc='upper left', fontsize=8.2, frameon=True)

    # Panel derecho: Heatmap ordenado lógicamente con escala Z neutra (coolwarm) y medias reales anotadas
    hm_cols = ['conexiones_x1000hab', 'antenas_x1000hab', 'tasa_pobreza_ingresos',
               'tasa_pobreza_multidimensional', 'poblacion_2024', 'pct_adulto_mayor']
    hm_labels = ['Conex. fijas / 1k', 'Antenas / 1k', 'Pobreza ingresos', 'Pobreza multidim.', 'Población 2024', '% Adulto mayor']
    prof_hm = df_cl.groupby('cluster_ward_k4_label')[hm_cols].mean().loc[orden_w4]
    prof_z = (prof_hm - prof_hm.mean()) / prof_hm.std()

    # Anotaciones mostrando Z-score y valor real entre paréntesis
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
    axes[1].set_title('Perfiles Jerárquicos Ward (k=4): Z-Score y Promedio Real\n(Separa Élite Urbana RM de Balnearios Costeros)',
                      fontweight='bold')

    plt.suptitle('Interpretación Multidimensional de los Perfiles Territoriales (Ward Jerárquico k=4)',
                 fontsize=13.5, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_PATH, '08_comparacion_clusters_pca_heatmap.png'), dpi=160, bbox_inches='tight')
    plt.close(fig)
    print("   -> 08_comparacion_clusters_pca_heatmap.png")

    return df_cl, X_cl, cluster_cols, km_final, et_km, et_w4


# ============================================================
# 4. MODELADO SUPERVISADO NO CIRCULAR: REGRESIÓN PENALIZADA (FIGURAS 09-10)
# ============================================================
def _evaluar_suite_regresion(X_tr, X_te, y_tr, y_te, feature_names, nombre_tarea, include_log_target=True):
    """Entrena y compara OLS (sin penalización) vs Ridge/Lasso/ElasticNet/RF/GBR con CV estricto."""
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    scoring = (
        'neg_mean_absolute_error',
        'neg_root_mean_squared_error',
        'neg_mean_absolute_percentage_error',
        'r2',
    )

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

    filas = []
    fitted_pipes = {}
    oof_preds = {}
    test_preds = {}

    for nombre, estimador in modelos:
        pipe = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('model', estimador),
        ])
        res = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=scoring)
        oof = cross_val_predict(pipe, X_tr, y_tr, cv=cv)
        pipe.fit(X_tr, y_tr)
        y_pred = pipe.predict(X_te)

        fitted_pipes[nombre] = pipe
        oof_preds[nombre] = oof
        test_preds[nombre] = y_pred

        filas.append({
            'Tarea': nombre_tarea,
            'Modelo': nombre,
            'CV_MAE': float(-res['test_neg_mean_absolute_error'].mean()),
            'CV_MAE_std': float(res['test_neg_mean_absolute_error'].std()),
            'CV_RMSE': float(-res['test_neg_root_mean_squared_error'].mean()),
            'CV_RMSE_std': float(res['test_neg_root_mean_squared_error'].std()),
            'CV_MAPE_pct': float(-res['test_neg_mean_absolute_percentage_error'].mean() * 100.0),
            'CV_SMAPE_pct': smape(y_tr, oof),
            'CV_R2': float(res['test_r2'].mean()),
            'Test_MAE': float(mean_absolute_error(y_te, y_pred)),
            'Test_RMSE': float(root_mean_squared_error(y_te, y_pred)),
            'Test_MAPE_pct': float(mean_absolute_percentage_error(y_te, y_pred) * 100.0),
            'Test_SMAPE_pct': smape(y_te, y_pred),
            'Test_R2': float(r2_score(y_te, y_pred)),
        })

    df_res = pd.DataFrame(filas)
    return df_res, fitted_pipes, oof_preds, test_preds


def regresion_penalizada(df_cl, df_series):
    print("\n4. Ejecutando Modelado Supervisado de Regresión con Penalización (MAE, RMSE, MAPE)...")

    piv = df_series.pivot(index='cut_comuna', columns='anio', values='conexiones_x1000hab').reset_index()
    piv.columns = ['cut_comuna'] + [f'fija_{c}' for c in piv.columns[1:]]
    df_reg = df_cl.merge(piv, on='cut_comuna', how='left')

    df_reg['log_poblacion'] = np.log1p(df_reg['poblacion_2024'])
    df_reg['log_antenas'] = np.log1p(df_reg['antenas_x1000hab'])
    df_reg['reg_coquimbo'] = (df_reg['num_region'] == 4).astype(float)
    df_reg['reg_valparaiso'] = (df_reg['num_region'] == 5).astype(float)

    # TAREA A: Regresión Transversal Explicativa (sin ninguna fuga de internet fija)
    feats_A = [
        'tasa_pobreza_ingresos', 'tasa_pobreza_multidimensional', 'delta_pobreza_20_22',
        'log_poblacion', 'pct_adulto_mayor', 'razon_dependencia', 'crecimiento_pob_20_24',
        'log_antenas', 'operadores_movil', 'pct_antenas_post2010',
        'reg_coquimbo', 'reg_valparaiso',
    ]
    # TAREA B: Proyección Temporal (2022-2024 -> Junio 2026)
    feats_B = ['fija_2022', 'fija_2023', 'fija_2024'] + feats_A

    idx_all = np.arange(len(df_reg))
    idx_tr, idx_te = train_test_split(
        idx_all, test_size=0.20, random_state=RANDOM_SEED, stratify=df_reg['num_region'].values
    )
    print(f"   Split estratificado por región: Train={len(idx_tr)} comunas | Test={len(idx_te)} comunas")

    XA = df_reg[feats_A].values
    yA = df_reg['conexiones_x1000hab'].values
    res_A, pipes_A, oof_A, test_A = _evaluar_suite_regresion(
        XA[idx_tr], XA[idx_te], yA[idx_tr], yA[idx_te], feats_A, 'Transversal (2024)'
    )

    XB = df_reg[feats_B].values
    yB = df_reg['conexiones_x1000hab_2026'].values
    res_B, pipes_B, oof_B, test_B = _evaluar_suite_regresion(
        XB[idx_tr], XB[idx_te], yB[idx_tr], yB[idx_te], feats_B, 'Proyeccion (Jun 2026)', include_log_target=False
    )

    print("\n   === RESULTADOS TAREA A: REGRESIÓN TRANSVERSAL (target = conexiones_x1000hab) ===")
    cols_print = ['Modelo', 'CV_MAE', 'CV_RMSE', 'CV_MAPE_pct', 'CV_R2', 'Test_MAE', 'Test_RMSE', 'Test_MAPE_pct', 'Test_R2']
    print(res_A[cols_print].round(2).to_string(index=False))

    print("\n   === RESULTADOS TAREA B: PROYECCIÓN TEMPORAL (target = conexiones_x1000hab_2026) ===")
    print(res_B[cols_print].round(2).to_string(index=False))

    res_A.to_csv(os.path.join(TAB_PATH, 'resultados_regresion_transversal.csv'), index=False)
    res_B.to_csv(os.path.join(TAB_PATH, 'resultados_regresion_temporal.csv'), index=False)

    # Mejores modelos penalizados
    best_pipe_A = pipes_A['ElasticNetCV (L1+L2)']
    best_pipe_B = pipes_B['ElasticNetCV (L1+L2)']
    joblib.dump(best_pipe_A, os.path.join(MOD_PATH, 'modelo_regresion_transversal.pkl'))
    joblib.dump(best_pipe_B, os.path.join(MOD_PATH, 'modelo_regresion_temporal.pkl'))

    # Guardar predicciones OOF (train) y Test en el dataset enriquecido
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
    df_reg['residuo_temporal_2026'] = np.round(yB - pred_B_full, 2)

    # ----------------------------------------------------------
    # FIGURA 09: Efecto de la Penalización (Curvas Alpha + Coeficientes)
    # ----------------------------------------------------------
    alphas_r = np.logspace(-2, 3.5, 50)
    alphas_l = np.logspace(-2, 1.8, 50)
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    ridge_rmse, ridge_mae = [], []
    lasso_rmse, lasso_mae, lasso_nzero = [], [], []

    for a in alphas_r:
        p = Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler()), ('m', Ridge(alpha=a))])
        sc = cross_validate(p, XA[idx_tr], yA[idx_tr], cv=cv,
                            scoring=('neg_root_mean_squared_error', 'neg_mean_absolute_error'))
        ridge_rmse.append(-sc['test_neg_root_mean_squared_error'].mean())
        ridge_mae.append(-sc['test_neg_mean_absolute_error'].mean())

    for a in alphas_l:
        p = Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler()),
                      ('m', Lasso(alpha=a, max_iter=15000, random_state=RANDOM_SEED))])
        sc = cross_validate(p, XA[idx_tr], yA[idx_tr], cv=cv,
                            scoring=('neg_root_mean_squared_error', 'neg_mean_absolute_error'))
        lasso_rmse.append(-sc['test_neg_root_mean_squared_error'].mean())
        lasso_mae.append(-sc['test_neg_mean_absolute_error'].mean())
        p.fit(XA[idx_tr], yA[idx_tr])
        lasso_nzero.append(int(np.sum(np.abs(p.named_steps['m'].coef_) > 1e-4)))

    best_a_r = alphas_r[int(np.argmin(ridge_rmse))]
    best_a_l = alphas_l[int(np.argmin(lasso_rmse))]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2))

    # Panel A: Error CV vs Fuerza de Penalización Alpha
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
    axes[0].set_title('Curva de Validación de Penalización (Ridge L2 vs. Lasso L1)\nControl de Varianza Frente a OLS Sin Penalización',
                      fontweight='bold')
    axes[0].legend(loc='upper left', fontsize=8.4, frameon=True)

    # Panel B: Comparativa de coeficientes estandarizados (OLS vs Ridge vs ElasticNet vs Lasso)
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
    axes[1].set_title('Efecto de la Penalización sobre Coeficientes\n(Contracción L2 y Selección Dispersa L1)',
                      fontweight='bold')
    axes[1].legend(loc='lower right', fontsize=8.5, frameon=True)

    plt.suptitle('Análisis de Regularización y Penalización en Regresión Comunal (Tarea A)',
                 fontsize=13.5, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_PATH, '09_penalizacion_regresion_curvas.png'), dpi=160, bbox_inches='tight')
    plt.close(fig)
    print("   -> 09_penalizacion_regresion_curvas.png")

    # ----------------------------------------------------------
    # FIGURA 10: Evaluación MAE, RMSE, MAPE y Diagnóstico de Residuos
    # ----------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 6.2))

    # Panel A: MAE y RMSE en 5-Fold CV (con barras std) + anotación de MAPE
    res_plot = res_A[res_A['Modelo'] != 'Dummy (Mediana)'].copy()
    x_m = np.arange(len(res_plot))
    w = 0.36
    b_mae = axes[0].bar(x_m - w / 2, res_plot['CV_MAE'], yerr=res_plot['CV_MAE_std'], capsize=3,
                        width=w, color='#2b8cbe', alpha=0.9, label='CV MAE')
    b_rmse = axes[0].bar(x_m + w / 2, res_plot['CV_RMSE'], yerr=res_plot['CV_RMSE_std'], capsize=3,
                         width=w, color='#d95f02', alpha=0.9, label='CV RMSE')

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

    # Panel B: Real vs Predicho Tarea A (OOF Train + Test)
    axes[1].scatter(yA[idx_tr], pred_A_full[idx_tr], color='#2b8cbe', alpha=0.65, s=45, label='Train OOF (n=84)')
    axes[1].scatter(yA[idx_te], pred_A_full[idx_te], color='#d95f02', marker='D', s=65, edgecolors='black', lw=0.6,
                    label='Test Independiente (n=21)', zorder=5)
    lims_a = [0, max(yA.max(), pred_A_full.max()) * 1.07]
    axes[1].plot(lims_a, lims_a, 'k--', lw=1.5, label='Predicción perfecta (y = ŷ)')
    rmse_en = res_A.loc[res_A['Modelo'] == 'ElasticNetCV (L1+L2)', 'CV_RMSE'].values[0]
    axes[1].fill_between(lims_a, np.array(lims_a) - rmse_en, np.array(lims_a) + rmse_en,
                         color='#888888', alpha=0.14, label=f'Banda ±1 RMSE ({rmse_en:.1f})')

    off_a = {
        'Algarrobo': (-85, -30), 'Pirque': (-35, 30), 'San José de Maipo': (25, -24),
        'Petorca': (15, 22), 'Alhué': (15, -24), 'Juan Fernández': (22, 22),
    }
    top_err_a = df_reg.iloc[np.argsort(np.abs(df_reg['residuo_transversal']))[-6:]]
    for _, row in top_err_a.iterrows():
        dx_a, dy_a = off_a.get(row['nombre_comuna'], (-15, 18))
        axes[1].annotate(row['nombre_comuna'], (row['conexiones_x1000hab'], row['pred_transversal']),
                         xytext=(row['conexiones_x1000hab'] + dx_a, row['pred_transversal'] + dy_a),
                         fontsize=7.8, fontweight='bold',
                         arrowprops=dict(arrowstyle='-', color='#555555', lw=0.6))

    mae_t_a = res_A.loc[res_A['Modelo'] == 'ElasticNetCV (L1+L2)', 'Test_MAE'].values[0]
    rmse_t_a = res_A.loc[res_A['Modelo'] == 'ElasticNetCV (L1+L2)', 'Test_RMSE'].values[0]
    mape_t_a = res_A.loc[res_A['Modelo'] == 'ElasticNetCV (L1+L2)', 'Test_MAPE_pct'].values[0]
    axes[1].set_xlim(lims_a)
    axes[1].set_ylim(0, 395)
    axes[1].set_xlabel('Valor Real: Conexiones fijas / 1.000 hab. (2024)')
    axes[1].set_ylabel('Predicción ElasticNet (conex./1.000 hab.)')
    axes[1].set_title(f'Diagnóstico Transversal (ElasticNetCV)\nTest: MAE={mae_t_a:.1f} | RMSE={rmse_t_a:.1f} | MAPE={mape_t_a:.1f}%',
                      fontweight='bold')
    axes[1].legend(loc='upper left', fontsize=8.0)

    # Panel C: Proyección Temporal 2022-2024 -> Jun 2026 (ElasticNetCV)
    axes[2].scatter(yB[idx_tr], pred_B_full[idx_tr], color='#1b9e77', alpha=0.65, s=45, label='Train OOF (n=84)')
    axes[2].scatter(yB[idx_te], pred_B_full[idx_te], color='#e7298a', marker='D', s=65, edgecolors='black', lw=0.6,
                    label='Test Independiente (n=21)', zorder=5)
    lims_b = [0, max(yB.max(), pred_B_full.max()) * 1.12]
    axes[2].plot(lims_b, lims_b, 'k--', lw=1.5, label='Predicción perfecta')

    off_b = {
        'Alhué': (-70, 22), 'Panquehue': (-65, 35), 'Isla de Pascua': (22, -32),
        'Papudo': (-70, 28), 'Llaillay': (25, -28),
    }
    top_err_b = df_reg.iloc[np.argsort(np.abs(df_reg['residuo_temporal_2026']))[-5:]]
    for _, row in top_err_b.iterrows():
        dx_b, dy_b = off_b.get(row['nombre_comuna'], (-25, 24))
        axes[2].annotate(row['nombre_comuna'], (row['conexiones_x1000hab_2026'], row['pred_temporal_2026']),
                         xytext=(row['conexiones_x1000hab_2026'] + dx_b, row['pred_temporal_2026'] + dy_b),
                         fontsize=7.8, fontweight='bold',
                         arrowprops=dict(arrowstyle='-', color='#555555', lw=0.6))

    mae_t_b = res_B.loc[res_B['Modelo'] == 'ElasticNetCV (L1+L2)', 'Test_MAE'].values[0]
    rmse_t_b = res_B.loc[res_B['Modelo'] == 'ElasticNetCV (L1+L2)', 'Test_RMSE'].values[0]
    mape_t_b = res_B.loc[res_B['Modelo'] == 'ElasticNetCV (L1+L2)', 'Test_MAPE_pct'].values[0]
    r2_t_b = res_B.loc[res_B['Modelo'] == 'ElasticNetCV (L1+L2)', 'Test_R2'].values[0]
    axes[2].set_xlim(lims_b)
    axes[2].set_ylim(lims_b)
    axes[2].set_xlabel('Valor Real: Conexiones fijas / 1.000 hab. (Jun 2026)')
    axes[2].set_ylabel('Proyección ElasticNet (conex./1.000 hab.)')
    axes[2].set_title(f'Proyección Temporal 2022–2024 → Jun 2026\nTest: MAE={mae_t_b:.1f} | RMSE={rmse_t_b:.1f} | MAPE={mape_t_b:.1f}% | R²={r2_t_b:.3f}',
                      fontweight='bold')
    axes[2].legend(loc='upper left', fontsize=8.0)

    plt.suptitle('Evaluación de Regresión Penalizada mediante MAE, RMSE y MAPE (Sin Circularidad)',
                 fontsize=13.5, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_PATH, '10_evaluacion_regresion_mape_mae_rmse.png'), dpi=160, bbox_inches='tight')
    plt.close(fig)
    print("   -> 10_evaluacion_regresion_mape_mae_rmse.png")

    return df_reg, res_A, res_B, pipes_A, pipes_B


# ============================================================
# MAIN
# ============================================================
def main():
    print("=" * 68)
    print("  PIPELINE DE MODELADO MEJORADO – BRECHA DIGITAL CHILE (ETAPA 3/4)")
    print("  Clustering Dual (K-Means + Ward) | Regresión Penalizada (MAE/RMSE/MAPE)")
    print("=" * 68)

    limpiar_salidas_previas()
    df, df_series, df_geo = cargar_datos()
    eda_y_graficos(df, df_series, df_geo)
    df_cl, _, _, km_final, et_km, et_w4 = clustering_comparativo(df)
    df_final, res_A, res_B, _, _ = regresion_penalizada(df_cl, df_series)

    # Exportar dataset enriquecido final
    out_csv = os.path.join(PROC_DIR, 'dataset_comunas_con_clusters.csv')
    df_final.to_csv(out_csv, index=False, encoding='utf-8-sig')
    print(f"\n5. Dataset enriquecido guardado en: {out_csv}")
    print(f"   Figuras generadas: {len([f for f in os.listdir(FIG_PATH) if f.endswith('.png')])} en outputs/figures/")
    print(f"   Modelos exportados: {len([f for f in os.listdir(MOD_PATH) if f.endswith('.pkl')])} en outputs/models/")
    print(f"   Tablas exportadas:  {len([f for f in os.listdir(TAB_PATH) if f.endswith('.csv')])} en outputs/tables/")


if __name__ == "__main__":
    main()
