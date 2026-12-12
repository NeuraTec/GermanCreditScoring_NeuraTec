import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from src.config import RANDOM_STATE
import numpy as np  
TARGET = "Risk"


def preparar_dataset(df, logger):
    df = df.copy()

    shape_inicial = df.shape
    nulos_antes = df.isnull().sum().to_dict()
    tipos_antes = df.dtypes.astype(str).to_dict()

    df.columns = df.columns.str.strip()

    # columnas Unnamed del csv
    columnas_indice = [
        col for col in df.columns
        if col.startswith("Unnamed:")
    ]

    if columnas_indice:
        df.drop(columns=columnas_indice, inplace=True)
        logger.info(
            "Columnas de índice eliminadas: %s",
            columnas_indice
        )

    if TARGET not in df.columns:
        raise ValueError(
            f"No se encontró la columna objetivo '{TARGET}'. "
            f"Columnas encontradas: {df.columns.tolist()}"
        )

    	# target en minúscula, nulos intactos
    df[TARGET] = df[TARGET].astype("string").str.strip().str.lower()

    mapa_target = {"good": 0, "bad": 1}

    valores = set(df[TARGET].dropna().unique())

    if not valores.issubset(set(mapa_target)):
        raise ValueError(
            f"Valores inesperados en Risk: {valores}. "
            "Se esperaban 'good' y 'bad'."
        )

    filas_sin_target = int(df[TARGET].isna().sum())
    df = df.dropna(subset=[TARGET]).copy()

    df[TARGET] = df[TARGET].map(mapa_target).astype(int)

    if "Job" in df.columns:
        df["Job"] = df["Job"].astype("Int64").astype("string")

    duplicados = int(df.duplicated().sum())

    if duplicados:
        df = df.drop_duplicates().copy()

    tipos_despues = df.dtypes.astype(str).to_dict()

    columnas_transformadas = {
        col: {
            "antes": tipos_antes[col],
            "despues": tipos_despues[col]
        }
        for col in df.columns
        if col in tipos_antes
        and tipos_antes[col] != tipos_despues[col]
    }

    resumen = {
        "filas_sin_target_eliminadas": filas_sin_target,
        "duplicados_eliminados": duplicados,
        "mapeo_target": mapa_target,
        "nulos_restantes": int(df.isna().sum().sum()),

        "shape_inicial": shape_inicial,
        "columnas_eliminadas": columnas_indice,
        "columnas_transformadas": columnas_transformadas,

        "valores_categoricos_convertidos": {
            TARGET: mapa_target
        },

        "nulos_antes": nulos_antes,
        "nulos_despues": df.isnull().sum().to_dict()
    }

    logger.info("Preparación inicial terminada: %s", resumen)

    return df, resumen

def agregar_features(df, cuota=True, log_monto=False, tramos_duracion=False):
    df = df.copy()
    if cuota:
        # 0 -> NaN para no dividir por cero
        df["Monthly payment"] = df["Credit amount"] / df["Duration"].replace(0, np.nan)
    if log_monto:
        df["Log credit amount"] = np.log1p(df["Credit amount"])
    if tramos_duracion:
        df["Duration bin"] = pd.cut(
            df["Duration"],
            bins=[0, 12, 24, 36, np.inf],
            labels=["<=12", "13-24", "25-36", ">36"],
        ).astype("string")
    return df


def dividir_datos(X, y, logger):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=0.20, random_state=RANDOM_STATE
    )
    logger.info(
        "División: Train=%d, Test=%d | bad train=%d, bad test=%d",
        len(y_train), len(y_test), int(y_train.sum()), int(y_test.sum())
    )
    return X_train, X_test, y_train, y_test

def construir_preprocesador(X):
    # Job es categórica aunque venga numérica
    cat_cols = X.select_dtypes(include=["object", "category", "bool", "string"]).columns.tolist()
    if "Job" in X.columns and "Job" not in cat_cols:
        cat_cols.append("Job")
    num_cols = [c for c in X.select_dtypes(include="number").columns if c not in cat_cols]

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])
    return ColumnTransformer([
        ("num", num_pipeline, num_cols),
        ("cat", cat_pipeline, cat_cols)
    ])
