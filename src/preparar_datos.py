"""
Script de preparación e integración de datos para el proyecto:
"Análisis de la Brecha Digital y Calidad de Red en Chile"

Reconstruye el dataset íntegramente desde las fuentes oficiales crudas (sin
depender de archivos procesados previos ni proxies sintéticos):
  - INE:    Proyecciones de población comunal por edad y sexo (2002-2035)
  - CASEN:  Estimaciones SAE de pobreza por ingresos (2020 y 2022) y multidimensional (2022)
  - SUBTEL: Series mensuales de internet fija residencial por comuna (2019-Jun 2026)
  - SUBTEL: Catastro histórico de estaciones base/antenas móviles (1988-2015, georreferenciado)

Salidas generadas en data/processed/:
  1. dataset_comunas_nacional.csv     (346 comunas oficiales de Chile)
  2. dataset_comunas_chile.csv        (105 comunas Macrozona Centro-Norte: IV, V, RM)
  3. series_fija_anual_macrozona.csv  (Serie 2019-2026 por comuna de Macrozona)
  4. antenas_geo_macrozona.csv        (Estaciones base geolocalizadas y depuradas)

Ejecutar con: py -3 src/preparar_datos.py
"""
import io
import os
import sys
import unicodedata
import warnings
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
warnings.filterwarnings('ignore')

BASE_DIR = Path(__file__).parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROC = BASE_DIR / "data" / "processed"
DATA_PROC.mkdir(parents=True, exist_ok=True)

INE_POB_PATH = RAW_DIR / "ine" / "ine_proyecciones_poblacion_comunas.xlsx"
CASEN_2022_ING_PATH = RAW_DIR / "casen" / "casen_2022_pobreza_ingresos_comunas.xlsx"
CASEN_2022_MD_PATH = RAW_DIR / "casen" / "casen_2022_pobreza_multidimensional_comunas.xlsx"
CASEN_2020_ING_PATH = RAW_DIR / "casen" / "casen_2020_pobreza_ingresos_comunas.xlsx"
SUBTEL_FIJA_PATH = RAW_DIR / "subtel" / "series_internet_fija_subtel.xlsx"
ANTENAS_PATH = RAW_DIR / "subtel" / "estaciones_base_antenas.xlsx"

OUT_NACIONAL = DATA_PROC / "dataset_comunas_nacional.csv"
OUT_MACROZONA = DATA_PROC / "dataset_comunas_chile.csv"
OUT_SERIES = DATA_PROC / "series_fija_anual_macrozona.csv"
OUT_ANTENAS_GEO = DATA_PROC / "antenas_geo_macrozona.csv"

# Macrozona Centro-Norte: Coquimbo (4), Valparaíso (5), Metropolitana (13)
REGIONES_MACROZONA = [4, 5, 13]
REGIONES_MACROZONA_STR = ['IV', 'V', 'RM']
REGION_MAP_NUM = {4: 'Coquimbo', 5: 'Valparaíso', 13: 'Metropolitana'}
REGION_MAP_ROM = {'IV': 4, 'V': 5, 'RM': 13}

# Sinonimia de nombres comunales entre fuentes oficiales
SYNONYMS = {
    'paiguano': 'paihuano',
    'aysen': 'aisen',
    'tiltil': 'til til',
    'llayllay': 'llay llay',
    'treguaco': 'trehuaco',
    'o higgins': 'ohiggins',
    'marchihue': 'marchigue',
}

# Rangos de columnas en hoja 7.11.1.CO_FIJAS_RES_COMUNA (1-based openpyxl)
SUBTEL_YEAR_COLS = {
    2019: range(55, 67),
    2020: range(67, 79),
    2021: range(79, 91),
    2022: range(91, 103),
    2023: range(103, 115),
    2024: range(115, 127),
    2025: range(127, 139),
    2026: range(139, 145),  # Enero - Junio 2026
}


def norm(s):
    """Normaliza texto eliminando tildes, signos y espacios duplicados."""
    if not isinstance(s, str):
        return ''
    s = s.strip().lower().replace("'", " ").replace("-", " ")
    s = ''.join(c for c in unicodedata.normalize('NFD', s) if unicodedata.category(c) != 'Mn')
    return ' '.join(s.split())


def canon_comuna(name):
    """Retorna llave normalizada aplicando mapa oficial de sinonimias."""
    k = norm(name)
    return SYNONYMS.get(k, k)


def mapear_operador_corporativo(empresa):
    """Agrupa razones sociales históricas en grupos corporativos reales."""
    u = str(empresa).upper()
    if 'ENTEL' in u:
        return 'ENTEL'
    if 'TELEFONICA' in u or 'CTC' in u:
        return 'MOVISTAR'
    if 'CLARO' in u:
        return 'CLARO'
    if 'WOM' in u:
        return 'WOM'
    if 'VTR' in u:
        return 'VTR'
    return 'OTRO'


def extraer_ine(path):
    """Extrae proyecciones poblacionales y estructura etaria por comuna desde INE."""
    print("1. Extrayendo datos demográficos del INE (346 comunas, estructura por edad)...")
    df_ine = pd.read_excel(path)
    df_ine['cut_comuna'] = df_ine['Comuna'].astype(int)
    df_ine['num_region'] = df_ine['Region'].astype(int)

    pob_years = [f'Poblacion {y}' for y in range(2019, 2027)]
    df_tot = df_ine.groupby(['num_region', 'cut_comuna', 'Nombre Comuna'], as_index=False)[pob_years].sum()
    df_tot = df_tot.rename(columns={
        'Nombre Comuna': 'nombre_comuna',
        **{f'Poblacion {y}': f'poblacion_{y}' for y in range(2019, 2027)}
    })

    # Grupos etarios 2024 para medir factores demográficos de brecha digital
    df_ine['pob24_0_14'] = np.where(df_ine['Edad'] <= 14, df_ine['Poblacion 2024'], 0.0)
    df_ine['pob24_15_64'] = np.where((df_ine['Edad'] >= 15) & (df_ine['Edad'] <= 64), df_ine['Poblacion 2024'], 0.0)
    df_ine['pob24_65plus'] = np.where(df_ine['Edad'] >= 65, df_ine['Poblacion 2024'], 0.0)

    df_edad = df_ine.groupby('cut_comuna', as_index=False)[['pob24_0_14', 'pob24_15_64', 'pob24_65plus']].sum()
    df_out = df_tot.merge(df_edad, on='cut_comuna', how='left')

    df_out['pct_joven_0_14'] = (df_out['pob24_0_14'] / df_out['poblacion_2024']) * 100.0
    df_out['pct_adulto_mayor'] = (df_out['pob24_65plus'] / df_out['poblacion_2024']) * 100.0
    df_out['razon_dependencia'] = ((df_out['pob24_0_14'] + df_out['pob24_65plus']) / df_out['pob24_15_64']) * 100.0
    df_out['crecimiento_pob_20_24'] = ((df_out['poblacion_2024'] - df_out['poblacion_2020']) / df_out['poblacion_2020']) * 100.0

    df_out = df_out.drop(columns=['pob24_0_14', 'pob24_15_64', 'pob24_65plus'])
    df_out = df_out.drop_duplicates(subset=['cut_comuna']).sort_values('cut_comuna').reset_index(drop=True)
    print(f"   -> {len(df_out)} comunas extraídas del INE")
    return df_out


def extraer_casen():
    """Extrae tasas comunales SAE de pobreza (ingresos 2020/2022 y multidimensional 2022)."""
    print("2. Extrayendo datos socioeconómicos de CASEN (2020 y 2022)...")

    def _leer_casen(path, col_substr, out_name):
        df_c = pd.read_excel(path, header=2)
        df_c['cut_comuna'] = pd.to_numeric(df_c['Código'], errors='coerce')
        df_c = df_c.dropna(subset=['cut_comuna']).copy()
        df_c['cut_comuna'] = df_c['cut_comuna'].astype(int)
        target_col = [c for c in df_c.columns if col_substr in str(c).lower()][0]
        df_c[out_name] = pd.to_numeric(df_c[target_col], errors='coerce')
        return df_c[['cut_comuna', out_name]].drop_duplicates('cut_comuna')

    c22_ing = _leer_casen(CASEN_2022_ING_PATH, 'pobreza por ingresos 2022', 'tasa_pobreza_ingresos')
    c22_md = _leer_casen(CASEN_2022_MD_PATH, 'pobreza multidimensional 2022', 'tasa_pobreza_multidimensional')
    c20_ing = _leer_casen(CASEN_2020_ING_PATH, 'pobreza por ingresos 2020', 'tasa_pobreza_ingresos_2020')

    df_casen = c22_ing.merge(c22_md, on='cut_comuna', how='outer').merge(c20_ing, on='cut_comuna', how='outer')
    df_casen['delta_pobreza_20_22'] = (df_casen['tasa_pobreza_ingresos'] - df_casen['tasa_pobreza_ingresos_2020']) * 100.0
    print(f"   -> {len(df_casen)} comunas extraídas de CASEN")
    return df_casen


def extraer_subtel_fija(path):
    """Extrae series mensuales 2019-2026 de conexiones fijas residenciales por comuna."""
    print("3. Extrayendo series SUBTEL fija residencial por comuna (2019-Jun 2026)...")
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb['7.11.1.CO_FIJAS_RES_COMUNA']

    subtel_dict = {}
    for row in ws.iter_rows(min_row=10, values_only=True):
        com = row[53]  # col 54 (1-based)
        if not com:
            continue
        com_str = str(com).strip()
        if com_str.startswith('Total') or com_str in ['Sin clasificación', 'Sin clasificacion', 'None']:
            continue

        entry = {}
        for yr, cols in SUBTEL_YEAR_COLS.items():
            vals = [float(row[c - 1]) for c in cols if isinstance(row[c - 1], (int, float))]
            entry[f'conexiones_prom{yr}'] = float(np.mean(vals)) if vals else np.nan
            if yr == 2024 and len(vals) >= 2 and np.mean(vals) > 0:
                entry['cv_estacional_2024'] = float(np.std(vals) / np.mean(vals))
            elif yr == 2024:
                entry['cv_estacional_2024'] = np.nan

        reciente = row[143]  # col 144 (Junio 2026)
        entry['conexiones_recientes'] = float(reciente) if isinstance(reciente, (int, float)) else np.nan
        subtel_dict[canon_comuna(com_str)] = entry

    wb.close()
    print(f"   -> {len(subtel_dict)} comunas extraídas de SUBTEL fija")
    return subtel_dict


def extraer_antenas_movil(path):
    """
    Extrae infraestructura móvil por comuna desde el catastro de estaciones base SUBTEL.
    Nota metodológica: el catastro disponible registra autorizaciones históricas (1988-2015).
    Homologa razones sociales a grupos corporativos reales y valida coordenadas geográficas.
    """
    print("4. Extrayendo catastro móvil de estaciones base (1988-2015) y coordenadas...")
    df_ant = pd.read_excel(path, sheet_name=0)

    col_reg = [c for c in df_ant.columns if 'reg' in norm(c)][0]
    df_ant['comuna_canon'] = df_ant['Comuna'].apply(canon_comuna)
    df_ant['grupo_operador'] = df_ant['Empresa'].apply(mapear_operador_corporativo)
    df_ant['anio_documento'] = pd.to_datetime(df_ant['Fecha Documento'], dayfirst=True, errors='coerce').dt.year

    # Resumen por comuna (todas las comunas para el dataset nacional)
    antenas_dict = {}
    for com, grp in df_ant.groupby('comuna_canon'):
        anios = grp['anio_documento'].dropna()
        pct_post2010 = float((anios >= 2010).mean() * 100.0) if len(anios) > 0 else np.nan
        antenas_dict[com] = {
            'antenas_movil': int(len(grp)),
            'operadores_movil': int(grp['grupo_operador'].nunique()),
            'pct_antenas_post2010': pct_post2010,
        }

    # Dataset georreferenciado limpio para Macrozona Centro-Norte
    df_m = df_ant[df_ant[col_reg].isin(REGIONES_MACROZONA_STR)].copy()
    df_m['num_region'] = df_m[col_reg].map(REGION_MAP_ROM)
    df_m['lat'] = -(
        pd.to_numeric(df_m['Lat_Grados'], errors='coerce')
        + pd.to_numeric(df_m['Lat_Minutos'], errors='coerce') / 60.0
        + pd.to_numeric(df_m['Las_Segundos'], errors='coerce') / 3600.0
    )
    df_m['lon'] = -(
        pd.to_numeric(df_m['Lon_Grados'], errors='coerce')
        + pd.to_numeric(df_m['Lon_Minutos'], errors='coerce') / 60.0
        + pd.to_numeric(df_m['Lon_Segundos'], errors='coerce') / 3600.0
    )

    cont_ok = df_m['lat'].between(-34.5, -29.0) & df_m['lon'].between(-72.2, -69.5)
    jf_ok = (df_m['comuna_canon'] == 'juan fernandez') & df_m['lat'].between(-34.0, -33.4) & df_m['lon'].between(-81.0, -78.5)
    ip_ok = (df_m['comuna_canon'] == 'isla de pascua') & df_m['lat'].between(-27.5, -26.9) & df_m['lon'].between(-109.6, -109.0)
    df_geo = df_m.loc[cont_ok | jf_ok | ip_ok, [
        'num_region', 'Comuna', 'comuna_canon', 'grupo_operador',
        'Tipo elemento', 'anio_documento', 'lat', 'lon'
    ]].rename(columns={'Comuna': 'nombre_comuna', 'Tipo elemento': 'tipo_elemento'}).reset_index(drop=True)

    print(f"   -> {len(antenas_dict)} comunas en catastro nacional | {len(df_m):,} antenas en macrozona ({len(df_geo):,} con coordenadas válidas)")
    return antenas_dict, df_geo


def construir_datasets():
    """Integra todas las fuentes crudas y exporta datasets procesados."""
    df_ine = extraer_ine(INE_POB_PATH)
    df_casen = extraer_casen()
    subtel_dict = extraer_subtel_fija(SUBTEL_FIJA_PATH)
    antenas_dict, df_geo = extraer_antenas_movil(ANTENAS_PATH)

    print("5. Integrando fuentes por código CUT y llave comunal homologada...")
    df = df_ine.merge(df_casen, on='cut_comuna', how='left')

    # Merge SUBTEL fija (2019-2026)
    subtel_rows = [subtel_dict.get(canon_comuna(n), {}) for n in df['nombre_comuna']]
    df_sub = pd.DataFrame(subtel_rows, index=df.index)
    df = pd.concat([df, df_sub], axis=1)

    # Merge SUBTEL antenas móviles
    ant_rows = [antenas_dict.get(canon_comuna(n), {'antenas_movil': 0, 'operadores_movil': 0, 'pct_antenas_post2010': 0.0})
                for n in df['nombre_comuna']]
    df_ant_cols = pd.DataFrame(ant_rows, index=df.index)
    df = pd.concat([df, df_ant_cols], axis=1)

    # Tasas comparables por 1.000 habitantes
    for yr in range(2019, 2026):
        df[f'conexiones_x1000hab_{yr}'] = (df[f'conexiones_prom{yr}'] / df[f'poblacion_{yr}']) * 1000.0
    df['conexiones_x1000hab'] = df['conexiones_x1000hab_2024']
    df['conexiones_x1000hab_2026'] = (df['conexiones_recientes'] / df['poblacion_2026']) * 1000.0

    df['crecimiento_fija_23_26'] = np.where(
        df['conexiones_x1000hab_2023'] > 0,
        ((df['conexiones_x1000hab_2026'] - df['conexiones_x1000hab_2023']) / df['conexiones_x1000hab_2023']) * 100.0,
        np.nan
    )
    df['antenas_x1000hab'] = (df['antenas_movil'] / df['poblacion_2024']) * 1000.0
    df['ratio_movil_fija'] = np.where(
        df['conexiones_x1000hab'] > 0,
        ((df['antenas_x1000hab'] / df['conexiones_x1000hab']) * 100.0).round(4),
        np.nan
    )

    # Guardar dataset nacional completo (346 comunas)
    df.to_csv(OUT_NACIONAL, index=False, encoding='utf-8-sig')

    # Filtrar Macrozona Centro-Norte (105 comunas)
    df_macro = df[df['num_region'].isin(REGIONES_MACROZONA)].copy().reset_index(drop=True)
    df_macro['region_nombre'] = df_macro['num_region'].map(REGION_MAP_NUM)

    # Seleccionar columnas ordenadas para el dataset oficial de la macrozona
    cols_macro = [
        'num_region', 'region_nombre', 'cut_comuna', 'nombre_comuna',
        'poblacion_2023', 'poblacion_2024', 'poblacion_2025', 'poblacion_2026',
        'pct_adulto_mayor', 'pct_joven_0_14', 'razon_dependencia', 'crecimiento_pob_20_24',
        'tasa_pobreza_ingresos', 'tasa_pobreza_ingresos_2020', 'delta_pobreza_20_22',
        'tasa_pobreza_multidimensional',
        'conexiones_prom2023', 'conexiones_prom2024', 'conexiones_prom2025', 'conexiones_recientes',
        'conexiones_x1000hab_2023', 'conexiones_x1000hab', 'conexiones_x1000hab_2025', 'conexiones_x1000hab_2026',
        'crecimiento_fija_23_26', 'cv_estacional_2024',
        'antenas_movil', 'operadores_movil', 'pct_antenas_post2010',
        'antenas_x1000hab', 'ratio_movil_fija',
    ]
    df_macro = df_macro[cols_macro]
    df_macro.to_csv(OUT_MACROZONA, index=False, encoding='utf-8-sig')

    # Panel longitudinal 2019-2026 para Macrozona Centro-Norte
    series_records = []
    for _, row in df[df['num_region'].isin(REGIONES_MACROZONA)].iterrows():
        reg_nom = REGION_MAP_NUM[row['num_region']]
        for yr in range(2019, 2026):
            series_records.append({
                'num_region': int(row['num_region']),
                'region_nombre': reg_nom,
                'cut_comuna': int(row['cut_comuna']),
                'nombre_comuna': row['nombre_comuna'],
                'anio': yr,
                'poblacion': float(row[f'poblacion_{yr}']),
                'conexiones_prom': float(row[f'conexiones_prom{yr}']),
                'conexiones_x1000hab': float(row[f'conexiones_x1000hab_{yr}']),
            })
        series_records.append({
            'num_region': int(row['num_region']),
            'region_nombre': reg_nom,
            'cut_comuna': int(row['cut_comuna']),
            'nombre_comuna': row['nombre_comuna'],
            'anio': 2026,
            'poblacion': float(row['poblacion_2026']),
            'conexiones_prom': float(row['conexiones_recientes']),
            'conexiones_x1000hab': float(row['conexiones_x1000hab_2026']),
        })
    df_series = pd.DataFrame(series_records)
    df_series.to_csv(OUT_SERIES, index=False, encoding='utf-8-sig')

    # Guardar antenas georreferenciadas
    df_geo.to_csv(OUT_ANTENAS_GEO, index=False, encoding='utf-8-sig')

    return df, df_macro, df_series, df_geo


def main():
    print("=" * 68)
    print("  PREPARACIÓN DE DATOS DESDE FUENTES CRUDAS - BRECHA DIGITAL CHILE")
    print("  Macrozona Centro-Norte: Coquimbo (4), Valparaíso (5), RM (13)")
    print("=" * 68)

    for p in [INE_POB_PATH, CASEN_2022_ING_PATH, CASEN_2022_MD_PATH, CASEN_2020_ING_PATH, SUBTEL_FIJA_PATH, ANTENAS_PATH]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Archivo requerido no encontrado: {p}")

    df_nac, df_macro, df_series, df_geo = construir_datasets()

    print("\nResumen de validación:")
    print(f"  - Dataset nacional:   {len(df_nac)} comunas -> {OUT_NACIONAL.name}")
    print(f"  - Dataset macrozona:  {len(df_macro)} comunas x {df_macro.shape[1]} vars -> {OUT_MACROZONA.name}")
    print(f"  - Panel 2019-2026:    {len(df_series)} filas -> {OUT_SERIES.name}")
    print(f"  - Antenas geoloc.:    {len(df_geo):,} estaciones -> {OUT_ANTENAS_GEO.name}")
    print(f"  - Nulos en macrozona: {int(df_macro.isnull().sum().sum())}")

    print("\nResumen regional (Macrozona Centro-Norte):")
    res = df_macro.groupby(['num_region', 'region_nombre']).agg(
        n_comunas=('nombre_comuna', 'count'),
        poblacion_2024=('poblacion_2024', 'sum'),
        antenas_movil=('antenas_movil', 'sum'),
        conexiones_2024=('conexiones_prom2024', 'sum'),
        pobreza_ing_prom=('tasa_pobreza_ingresos', 'mean'),
    ).reset_index()
    res['pobreza_ing_prom'] = (res['pobreza_ing_prom'] * 100).round(2)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
