import os
import re
import glob
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency
from src.io_utils import save_fig

TARGET = "Risk"

# umbrales para variables a revisar
ORDINAL_COLS = ["Job"]
UMBRAL_NULOS = 0.90          # % de nulos a partir del cual se avisa
UMBRAL_DOMINANCIA = 0.99     # una categoría ocupa >= 99% de los registros
UMBRAL_CV = 0.01             # coeficiente de variación < 1%
UMBRAL_CARDINALIDAD = 20     # >= 20 categorías distintas


# ======================================================
# Utilidades
# ======================================================
def _nombre_seguro(texto):
    return re.sub(r"[^\w\-]", "_", str(texto))


def _cramers_v(contingency, chi2):
    n = contingency.values.sum()
    r, k = contingency.shape
    return float(np.sqrt((chi2 / n) / min(r - 1, k - 1)))


def _guardar(fig, carpeta_destino, nombre):
    """crea carpeta, guarda y cierra la figura"""
    os.makedirs(carpeta_destino, exist_ok=True)
    save_fig(fig, f"{carpeta_destino}/{nombre}")
    plt.close(fig)


def _valor_bad(df):
    return 1 if pd.api.types.is_numeric_dtype(df[TARGET]) else "bad"

def _lineas_conteos(df):
    """conteo por categoría, target primero"""
    cat_cols = [
        c for c in df.select_dtypes(include=["object", "category", "string"]).columns
        if c != TARGET and not str(c).startswith("Unnamed")
    ]
    if TARGET in df.columns:
        cat_cols = [TARGET] + cat_cols

    lineas = ["", "CONTEO POR CATEGORÍA", "-" * 40]
    for col in cat_cols:
        conteo = df[col].value_counts(dropna=False)
        pct = (conteo / len(df) * 100).round(1)
        tabla = pd.DataFrame({"conteo": conteo, "%": pct})
        etiqueta = " [TARGET]" if col == TARGET else ""
        lineas += [
            "",
            f"--- {col}{etiqueta} ({df[col].nunique(dropna=True)} clases) ---",
            tabla.to_string(),
        ]
    return lineas

def _texto_balance(df):
    """párrafo html con el balance del target"""
    if TARGET not in df.columns:
        return ""

    n = len(df)
    conteo = df[TARGET].value_counts().sort_index()
    etiquetas = {0: "riesgo bueno", 1: "riesgo malo", "good": "riesgo bueno", "bad": "riesgo malo"}

    partes = []
    for clase, cant in conteo.items():
        etiq = f" ({etiquetas[clase]})" if clase in etiquetas else ""
        partes.append(f"<strong>{cant} registros ({cant / n:.1%})</strong> de clase {clase}{etiq}")

    pct_min = conteo.min() / n
    if pct_min >= 0.40:
        nivel = "El dataset está prácticamente balanceado."
    elif pct_min >= 0.20:
        nivel = (f"Existe un desbalance moderado (~{pct_min:.0%} en la clase minoritaria) "
                 "que se tendrá en cuenta durante el modelado.")
    else:
        nivel = (f"Existe un desbalance fuerte (~{pct_min:.0%} en la clase minoritaria) "
                 "que se deberá tratar durante el modelado.")

    return (f"<p><strong>Balance de clases:</strong> La variable objetivo <code>{TARGET}</code> "
            f"cuenta con {' y '.join(partes)}. {nivel}</p>")
    
def _detectar_candidatas(df):
    """variables a revisar (no elimina nada)"""
    excluir = (
        [TARGET]
        + ORDINAL_COLS
        + [c for c in df.columns if str(c).startswith("Unnamed")]
    )
    candidatas = []

    for col in df.columns:
        if col in excluir:
            continue

        motivos = []
        es_num = pd.api.types.is_numeric_dtype(df[col])
        pct_nulos = df[col].isna().mean()

        if pct_nulos >= UMBRAL_NULOS:
            motivos.append(f"alto faltante ({pct_nulos:.1%} NaN)")
        else:
            serie = df[col].dropna()
            n_unicos = serie.nunique()

            if n_unicos <= 1:
                motivos.append("constante")
            elif es_num:
                media, std = serie.mean(), serie.std()
                if abs(media) > 1e-8:
                    cv = std / abs(media)
                    if cv < UMBRAL_CV:
                        motivos.append(f"baja dispersión relativa (CV={cv:.4f})")
                elif std < 1e-8:
                    motivos.append(f"variación casi nula (std={std:.6f})")
            else:
                if n_unicos >= UMBRAL_CARDINALIDAD:
                    motivos.append(f"alta cardinalidad ({n_unicos} categorías)")
                dominancia = serie.value_counts(normalize=True).iloc[0]
                if dominancia >= UMBRAL_DOMINANCIA:
                    motivos.append(
                        f"casi constante ({dominancia:.1%} en una categoría)"
                    )

        if motivos:
            candidatas.append({
                "columna": col,
                "tipo": "numérica" if es_num else "categórica",
                "motivos": motivos,
            })
    return candidatas


def _lineas_candidatas(candidatas):
     
    lineas = [
        "",
        "=== AVISO: VARIABLES CANDIDATAS A REVISIÓN ===",
        f"Criterios: >= {UMBRAL_NULOS:.0%} nulos, "
        f">= {UMBRAL_DOMINANCIA:.0%} en una categoría, "
        f"CV < {UMBRAL_CV}, >= {UMBRAL_CARDINALIDAD} categorías",
    ]
    if not candidatas:
        lineas.append(
            "No se detectaron variables con dominancia extrema, "
            "variación casi nula o problemas críticos."
        )
    else:
        lineas.append("Se detectaron las siguientes variables para revisar:")
        for c in candidatas:
            lineas.append(f"- {c['columna']} ({c['tipo']}): {', '.join(c['motivos'])}")
    return lineas


# ======================================================
# Reporte general (raw / preparado)
# ======================================================
def analizar_informacion_general(
    df, logger, carpeta, nombre_dataset, resumen_limpieza=None
):
    resumen = {}
    candidatas = []
    os.makedirs(carpeta, exist_ok=True)
    ruta = os.path.join(carpeta, f"{nombre_dataset}_info.txt")

    if resumen_limpieza is None:
        info = [
            f"DIAGNÓSTICO DEL DATASET ORIGINAL: {nombre_dataset}",
            "=" * 55,
            "",
            f"Dimensiones: {df.shape}",
            "",
            "Columnas originales:",
            ", ".join(df.columns.astype(str)),
            "",
            "Valores nulos por columna:",
            df.isnull().sum().to_string(),
            "",
            f"Total de valores nulos: {int(df.isnull().sum().sum())}",
            f"Filas duplicadas: {int(df.duplicated().sum())}",
            "",
            "Tipos de datos originales:",
            df.dtypes.astype(str).to_string(),
        ]
        info += _lineas_conteos(df)   
        candidatas = _detectar_candidatas(df)
        info += _lineas_candidatas(candidatas)
    else:
        info = [
            f"RESULTADO DE LA PREPARACIÓN: {nombre_dataset}",
            "=" * 55,
            "",
            "DIMENSIONES",
            "-" * 40,
            f"Filas finales: {df.shape[0]}",
            f"Columnas finales: {df.shape[1]}",
            "",
            "COLUMNAS FINALES",
            "-" * 40,
            ", ".join(df.columns.astype(str)),
            "",
            "TRANSFORMACIONES REALIZADAS",
            "-" * 40,
        ]

        columnas_eliminadas = resumen_limpieza.get("columnas_eliminadas", [])
        columnas_transformadas = resumen_limpieza.get("columnas_transformadas", {})
        valores_convertidos = resumen_limpieza.get("valores_categoricos_convertidos", {})

        info.append("Columnas eliminadas:")
        if columnas_eliminadas:
            info.extend([f"- {col}" for col in columnas_eliminadas])
        else:
            info.append("- Ninguna")

        info += ["", "Columnas transformadas:"]
        if columnas_transformadas:
            
            info.extend([
                f"- {col}: {cambio['antes']} -> {cambio['despues']}"
                for col, cambio in columnas_transformadas.items()
            ])
        else:
            info.append("- Ninguna")

        info += ["", "Valores categóricos convertidos:"]
        if valores_convertidos:
            for col, mapeo in valores_convertidos.items():
                info.append(
                    f"- {col}: " + ", ".join(
                        f"{origen} -> {destino}" for origen, destino in mapeo.items()
                    )
                )
        else:
            info.append("- Ninguno")
        
        features_creadas = resumen_limpieza.get("features_creadas", [])
        config_features = resumen_limpieza.get("config_features", {})

        info += ["", "FEATURES CREADAS (ingeniería de características)", "-" * 40]
        if features_creadas:
            info.extend([f"- {col}: {df[col].dtype}" for col in features_creadas])
        else:
            info.append("- Ninguna")

        if config_features:
            info += ["", "Configuración del experimento:"]
            info.extend([
                f"- {nombre}: {'activada' if activa else 'desactivada'}"
                for nombre, activa in config_features.items()
            ])
        nulos_antes = resumen_limpieza.get("nulos_antes", {})
        nulos_despues = resumen_limpieza.get("nulos_despues", {})
        total_antes = sum(nulos_antes.values())
        total_despues = sum(nulos_despues.values())

        info += [
            "",
            "VALORES NULOS",
            "-" * 40,
            f"Total antes de la preparación: {total_antes}",
            f"Total después de la preparación: {total_despues}",
            f"Variación: {total_despues - total_antes:+d}",
            "",
            "Nulos restantes por columna:",
        ]
        info.extend([
            f"- {col}: {cantidad}"
            for col, cantidad in nulos_despues.items()
            if cantidad > 0
        ])
        if not any(nulos_despues.values()):
            info.append("- No hay valores nulos")

        info += [
            "",
            "CONTROL DE CALIDAD",
            "-" * 40,
            f"Filas sin variable objetivo eliminadas: "
            f"{resumen_limpieza.get('filas_sin_target_eliminadas', 0)}",
            f"Duplicados eliminados: {resumen_limpieza.get('duplicados_eliminados', 0)}",
            f"Filas duplicadas restantes: {int(df.duplicated().sum())}",
            f"Valores nulos restantes: {int(df.isnull().sum().sum())}",
            "",
            "TIPOS DE DATOS FINALES",
            "-" * 40,
            df.dtypes.astype(str).to_string(),
        ]

    resumen["nulos"] = df.isnull().sum().to_dict()
    resumen["duplicados"] = int(df.duplicated().sum())
    resumen["num_cols"] = df.select_dtypes(include=np.number).columns.tolist()
    resumen["cat_cols"] = df.select_dtypes(
        include=["object", "category", "bool", "string"]
    ).columns.tolist()
    resumen["candidatas_revision"] = candidatas

    with open(ruta, "w", encoding="utf-8") as f:
        f.write("\n".join(info))

    logger.info("Reporte general guardado: %s", ruta)
    return resumen


# ======================================================
# Análisis de nulos
# ======================================================
def analizar_nulos(df, logger, carpeta, carpeta_nulos):
    """resumen de nulos (txt) y gráficos vs target"""
    nulos = df.isna().sum()
    tabla = pd.DataFrame({
        "nulos": nulos,
        "pct_nulos": (nulos / len(df) * 100).round(2),
    })
    tabla = tabla[tabla["nulos"] > 0].sort_values("pct_nulos", ascending=False)

    if tabla.empty:
        logger.info("Análisis de nulos: el dataset no tiene nulos")
        return {"columnas_con_nulos": {}}


    lineas = [f"Dataset: {len(df)} filas", ""]
    for col in tabla.index:
        lineas += [
            col,
            f"Nulos: {int(tabla.loc[col, 'nulos'])}",
            f"Porcentaje nulos: {tabla.loc[col, 'pct_nulos']} %",
            df[col].value_counts(dropna=False).to_string(),
            "",
        ]
    with open(f"{carpeta}/resumen_nulos.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lineas))

    resumen = {"columnas_con_nulos": tabla.to_dict("index")}
    if TARGET not in df.columns:
        return resumen

    bad_val = _valor_bad(df)
    tasa_global = (df[TARGET] == bad_val).mean()
    tasa_bad = {}

    for col in tabla.index:
        if col == TARGET:
            continue
        estado = df[col].isna().map({True: "Missing", False: "Present"})
        prop = pd.crosstab(estado, df[TARGET], normalize="index")
        if bad_val not in prop.columns:
            continue

        tasa_bad[col] = prop[bad_val].round(4).to_dict()

        prop = prop[[bad_val] + [c for c in prop.columns if c != bad_val]]
        n_por_grupo = estado.value_counts()
        prop.index = [f"{i} (n={n_por_grupo[i]})" for i in prop.index]

        fig, ax = plt.subplots(figsize=(6, 4))
        prop.plot(kind="bar", stacked=True, ax=ax)
        ax.axhline(tasa_global, color="black", linestyle="--", linewidth=1,
                   label=f"Tasa global {bad_val} = {tasa_global:.2f}")
        ax.set_title(f"Nulos de {col} vs {TARGET}")
        ax.set_ylabel("Proporción")
        ax.set_xlabel("Información disponible")
        ax.legend(title=TARGET, bbox_to_anchor=(1, 1))
        plt.tight_layout()
        _guardar(fig, carpeta_nulos, f"missing_{_nombre_seguro(col)}_vs_{TARGET}.png")

    resumen["tasa_bad_por_grupo_nulo"] = tasa_bad
    logger.info("Análisis de nulos guardado en %s", carpeta)
    return resumen


# ======================================================
# Reporte HTML
# ======================================================
def generar_reporte_html(carpeta, titulo="Reporte EDA", texto_target=""):
    secciones = [
        ("Variable objetivo", "graficos/distribucion_target"),
        ("Distribución de numéricas", "graficos/distribucion_numericas"),
        ("Valores nulos vs Risk", "graficos/nulos"),
        ("Variables categóricas vs Risk", "graficos/categoricas_vs_target"),
        ("Variables numéricas vs Risk", "graficos/numericas_vs_target"),
        ("Correlaciones", "graficos/correlaciones"),
    ]
    html = [
        f"<html><head><meta charset='utf-8'><title>{titulo}</title></head><body>",
        f"<h1>{titulo}</h1>",
    ]
    for nombre_seccion, subcarpeta in secciones:
        imgs = sorted(glob.glob(f"{carpeta}/{subcarpeta}/*.png"))
        if not imgs:
            continue
        html.append(f"<h2>{nombre_seccion}</h2>")
        for ruta in imgs:
            rel = os.path.relpath(ruta, carpeta).replace("\\", "/")
            html.append(f"<img src='{rel}' style='max-width:800px'><br>")
        
        if nombre_seccion == "Variable objetivo" and texto_target:
            html.append(texto_target)
    html.append("</body></html>")
    with open(f"{carpeta}/reporte_eda.html", "w", encoding="utf-8") as f:
        f.write("\n".join(html))

# ======================================================
# EDA principal
# ======================================================
def generar_reporte_eda(df, logger, num_cols, cat_cols, carpeta, top_k_categoricas=5):
    os.makedirs(carpeta, exist_ok=True)

    # Limpieza de resultados anteriores 
    g = f"{carpeta}/graficos"
    shutil.rmtree(g, ignore_errors=True)
    for archivo in ("resumen_nulos.txt", "ranking_chi2_cramer.csv", 
                    "reporte_eda.html"):
        ruta = f"{carpeta}/{archivo}"
        if os.path.exists(ruta):
            os.remove(ruta)

    dir_target = f"{g}/distribucion_target"
    dir_hist = f"{g}/distribucion_numericas"
    dir_cat = f"{g}/categoricas_vs_target"
    dir_num_target = f"{g}/numericas_vs_target"
    dir_corr = f"{g}/correlaciones"
    dir_nulos = f"{g}/nulos"

    num_cols = [c for c in num_cols if c != TARGET]
    resumen = {}

    # ---------- Target ----------
    if TARGET in df.columns:
        fig, ax = plt.subplots(figsize=(6, 4))
        df[TARGET].value_counts().plot(kind="bar", ax=ax, title=f"Distribución de {TARGET}")
        plt.tight_layout()
        _guardar(fig, dir_target, f"target_{TARGET}.png")
        resumen["target_balance"] = df[TARGET].value_counts(normalize=True).to_dict()

    # ---------- Histogramas ----------
    for col in num_cols:
        fig, ax = plt.subplots(figsize=(6, 4))
        df[col].hist(bins=25, ax=ax)
        ax.set_title(f"Histograma - {col}")
        plt.tight_layout()
        _guardar(fig, dir_hist, f"hist_{_nombre_seguro(col)}.png")

    # ---------- Numéricas vs target: boxplot + violin ----------
    if TARGET in df.columns:
        for col in num_cols:
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            sns.boxplot(data=df, x=TARGET, y=col, ax=axes[0])
            axes[0].set_title(f"Boxplot - {col}")
            sns.violinplot(data=df, x=TARGET, y=col, inner="quartile", cut=0, ax=axes[1])
            axes[1].set_title(f"Violin - {col}")
            plt.tight_layout()
            _guardar(fig, dir_num_target, f"box_violin_{_nombre_seguro(col)}_vs_{TARGET}.png")

    # ---------- Nulos ----------
    resumen["nulos"] = analizar_nulos(df, logger, carpeta, dir_nulos)

    # ---------- Chi2 + V de Cramér (todas las categóricas) ----------
    if TARGET in df.columns:
        bad_val = _valor_bad(df)
        tasa_global = (df[TARGET] == bad_val).mean()

        filas = []
        for col in cat_cols:
            if col == TARGET or df[col].nunique(dropna=True) > 30:
                continue
            tabla = pd.crosstab(df[col].fillna("MISSING"), df[TARGET])
            if tabla.shape[0] < 2 or tabla.shape[1] < 2:
                continue
            chi2, p_value, dof, esperadas = chi2_contingency(tabla)
            filas.append({
                "feature": col,
                "chi2": chi2,
                "p_value": p_value,
                "gl": dof,
                "cramers_v": _cramers_v(tabla, chi2),
                "n_categorias": tabla.shape[0],
                "pct_celdas_esperado_menor_5": float((esperadas < 5).mean()),
            })

        if filas:
            chi2_df = (
                pd.DataFrame(filas)
                .sort_values("cramers_v", ascending=False)
                .reset_index(drop=True)
            )
            ruta_csv = f"{carpeta}/ranking_chi2_cramer.csv"
            chi2_df.to_csv(ruta_csv, index=False)
            resumen["ranking_categoricas"] = chi2_df.head(top_k_categoricas).to_dict("records")
            resumen["ruta_ranking_completo"] = ruta_csv

            for i, col in enumerate(chi2_df["feature"], start=1):
                serie = df[col].fillna("MISSING")
                tabla = pd.crosstab(serie, df[TARGET], normalize="index")
                if bad_val not in tabla.columns:
                    continue

                orden_cols = [bad_val] + [c for c in tabla.columns if c != bad_val]
                tabla = tabla[orden_cols].sort_values(bad_val)

                n_por_cat = serie.value_counts()
                tabla.index = [f"{c} (n={n_por_cat[c]})" for c in tabla.index]

                fig, ax = plt.subplots(figsize=(8, 5))
                tabla.plot(kind="bar", stacked=True, ax=ax)
                ax.axhline(tasa_global, color="black", linestyle="--", linewidth=1,
                           label=f"Tasa global {bad_val} = {tasa_global:.2f}")
                v = chi2_df.loc[i - 1, "cramers_v"]
                ax.set_title(f"{col} vs {TARGET} (V de Cramér = {v:.3f})")
                ax.set_ylabel("Proporción")
                ax.legend(title=TARGET, bbox_to_anchor=(1, 1))
                plt.tight_layout()
                _guardar(fig, dir_cat, f"cat_{i:02d}_{_nombre_seguro(col)}_vs_{TARGET}.png")

    # ---------- Correlación ----------
    if len(num_cols) >= 2:
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(df[num_cols].corr(), cmap="coolwarm", vmin=-1, vmax=1, center=0,
                    annot=True, fmt=".2f", ax=ax)
        ax.set_title("Correlación entre variables numéricas")
        _guardar(fig, dir_corr, "correlacion.png")

    generar_reporte_html(carpeta, texto_target=_texto_balance(df))
    logger.info("EDA generado en %s", carpeta)
    return resumen