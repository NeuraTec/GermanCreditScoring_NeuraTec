from sklearn import set_config
set_config(transform_output="default")

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold

from src.config import PROJECT_ROOT, RANDOM_STATE, f2_scorer
from src.logging_config import configurar_logging
from src.io_utils import cargar_config, cargar_datos
from src.eda import (
    analizar_informacion_general,
    generar_reporte_eda,
)
from src.preprocessing import (
    preparar_dataset,
    agregar_features,
    dividir_datos,
    construir_preprocesador,
)
from src.training import (
    entrenar_modelos,
    seleccionar_modelo,
    guardar_modelo_final,
)
from src.seleccion import tabla_seleccion, elegir_final
from src.evaluation import ajustar_threshold, evaluar_en_test
from src.pipelines import mostrar_features_seleccionados
from src.explainability import explicar_modelo_final_shap,explicar_modelo_lineal


# tolerancias para elegir experimento
TOL_F2 = 0.01
TOL_EMPATE = 0.005




# ======  Experimentos de ingeniería de características ==========
def _metricas_medias(resultados):
    """promedio de métricas de CV de todos los modelos"""
    tabla = pd.DataFrame({tag: r["metricas"] for tag, r in resultados.items()}).T
    return tabla[["f2", "f2_std", "pr_auc", "roc_auc"]].mean().to_dict()


def _n_variables_nuevas(features):
    """variables nuevas activas (desempate)"""
    return sum(bool(v) for v in features.values())


def _ejecutar_experimento(experimento, df, train_idx, logger, config, cv):
    """Entrena todos los modelos con las features del experimento."""
    nombre = experimento["name"]
    features = experimento["features"]

    logger.info("=" * 70)
    logger.info("INICIANDO EXPERIMENTO: %s", nombre)
    logger.info("Configuración de features: %s", features)
    logger.info("=" * 70)

    df_exp = agregar_features(
        df.copy(),
        cuota=features["cuota"],
        log_monto=features["log_monto"],
        tramos_duracion=features["tramos_duracion"]
    )

    X = df_exp.drop(columns=["Risk"])
    y = df_exp["Risk"]

    # Mismas filas de train en  los experimentos.
    X_train = X.loc[train_idx]
    y_train = y.loc[train_idx]

    preprocessor = construir_preprocesador(X_train)

    resultados = entrenar_modelos(
        X_train,
        y_train,
        logger,
        preprocessor,
        cv,
        scoring=f2_scorer,
        fs_threshold=config["feature_selection"]["threshold"]
    )

    medias = _metricas_medias(resultados)
    logger.info(
        "Experimento %s | medias de los modelos: F2=%.4f | PR-AUC=%.4f | ROC-AUC=%.4f",
        nombre, medias["f2"], medias["pr_auc"], medias["roc_auc"]
    )

    return {
        "nombre": nombre,
        "features": features,
        "df": df_exp,
        "X_train": X_train,
        "y_train": y_train,
        "resultados": resultados,
        "metricas_medias": medias,
    }


def _elegir_experimento(resultados_experimentos, logger):
    """elige por F2, luego PR-AUC y ROC-AUC; empate -> menos variables nuevas"""
    cand = list(resultados_experimentos)

    mejor_f2 = max(r["metricas_medias"]["f2"] for r in cand)
    cand = [r for r in cand if r["metricas_medias"]["f2"] >= mejor_f2 - TOL_F2]
    logger.info(
        "Experimentos con F2 medio a <= %.2f del mejor: %s",
        TOL_F2, [r["nombre"] for r in cand]
    )

    for clave in ("pr_auc", "roc_auc"):
        mejor = max(r["metricas_medias"][clave] for r in cand)
        cand = [r for r in cand if r["metricas_medias"][clave] >= mejor - TOL_EMPATE]

    return min(
        cand,
        key=lambda r: (
            _n_variables_nuevas(r["features"]),
            -r["metricas_medias"]["f2"],
        ),
    )


def main(config_path="configs/config.yaml"):

    
    # ----------- CONFIGURACIÓN Y CARGA DE DATOS ----------------

    config = cargar_config(PROJECT_ROOT / config_path)
    config["_project_root"] = PROJECT_ROOT

    np.random.seed(RANDOM_STATE)

    logger = configurar_logging(PROJECT_ROOT)

    logger.info("Iniciando entrenamiento German Credit Risk")

    dataset_path = PROJECT_ROOT / config["paths"]["dataset"]

    df_raw = cargar_datos(dataset_path, logger)

    raw_dir = PROJECT_ROOT / config["paths"]["reports"] / "eda" / "raw"

    analizar_informacion_general(df_raw, logger, raw_dir, "dataset_raw")

    # ------------ LIMPIEZA DEL DATASET -------------------

    df, resumen = preparar_dataset(df_raw, logger)

    logger.info("Dataset limpio preparado. Shape: %s", df.shape)

    # ----------- DIVISIÓN ÚNICA TRAIN / TEST --------------------

    X_base = df.drop(columns=["Risk"])
    y_base = df["Risk"]

    X_train_base, X_test_base, y_train_base, y_test_base = (
        dividir_datos(X_base, y_base, logger)
    )

    train_idx = X_train_base.index
    test_idx = X_test_base.index

    logger.info("Split común: Train=%s | Test=%s", len(train_idx), len(test_idx))
    
    # -------------  CONFIGURACIÓN DE VALIDACIÓN CRUZADA -------------------

    cv = StratifiedKFold(
        n_splits=config["split"]["cv_folds"],
        shuffle=True,
        random_state=RANDOM_STATE
    )

    # ------- ENTRENAMIENTO DE LOS MODELOS EN CADA EXPERIMENTO  ------------


    experimentos = config["experiments"]

    if not experimentos:
        raise ValueError("No hay experimentos definidos en config.yaml")

    resultados_experimentos = []

    for experimento in experimentos:
        resultado_exp = _ejecutar_experimento(
            experimento=experimento,
            df=df,
            train_idx=train_idx,
            logger=logger,
            config=config,
            cv=cv
        )
        resultados_experimentos.append(resultado_exp)

     
    # ---------COMPARACIÓN GLOBAL DE EXPERIMENTOS (solo con CV de train) ----------------

    logger.info("=" * 70)
    logger.info("COMPARACIÓN GLOBAL DE EXPERIMENTOS (promedio de los modelos)")
    logger.info("=" * 70)

    tabla_experimentos = pd.DataFrame([
        {
            "experimento": r["nombre"],
            "f2_medio": r["metricas_medias"]["f2"],
            "f2_std_medio": r["metricas_medias"]["f2_std"],
            "pr_auc_medio": r["metricas_medias"]["pr_auc"],
            "roc_auc_medio": r["metricas_medias"]["roc_auc"],
            "cuota": r["features"]["cuota"],
            "log_monto": r["features"]["log_monto"],
            "tramos_duracion": r["features"]["tramos_duracion"],
        }
        for r in resultados_experimentos
    ]).sort_values(by="f2_medio", ascending=False).reset_index(drop=True)

    logger.info("\n%s", tabla_experimentos.round(4).to_string(index=False))

    metrics_dir = PROJECT_ROOT / config["paths"]["metrics"]
    metrics_dir.mkdir(parents=True, exist_ok=True)

    tabla_path = metrics_dir / "comparacion_experimentos.csv"
    tabla_experimentos.to_csv(tabla_path, index=False)

    logger.info("Comparación de experimentos guardada en %s", tabla_path)

    ganador = _elegir_experimento(resultados_experimentos, logger)
    nombre_experimento = ganador["nombre"]

    logger.info("=" * 70)
    logger.info("EXPERIMENTO GANADOR: %s", nombre_experimento)
    logger.info("=" * 70)

    # ------ SELECCIÓN DE MODELO (PR-AUC, regla 1-SE)  ---------

    resultados = ganador["resultados"]
    X_train = ganador["X_train"]
    y_train = ganador["y_train"]

    logger.info("Métricas CV por modelo:\n%s", tabla_seleccion(resultados).to_string())

    tag_campeon, mejor_pr = elegir_final(
        resultados, metrica="pr_auc", preferir_simple=True
    )
    logger.info("Mejor por PR-AUC: %s | Campeón (1-SE): %s", mejor_pr, tag_campeon)

    mejor_tag, best_model = seleccionar_modelo(resultados, tag_elegido=tag_campeon)

    logger.info("MODELO GANADOR: %s", mejor_tag)
    logger.info("F2 CV del modelo ganador: %.4f", resultados[mejor_tag]["metricas"]["f2"])
    logger.info("PR-AUC CV del modelo ganador: %.4f", resultados[mejor_tag]["metricas"]["pr_auc"])

    # Datos del experimento ganador.
    df_ganador = ganador["df"]
    X_ganador = df_ganador.drop(columns=["Risk"])
    y_ganador = df_ganador["Risk"]

    X_test = X_ganador.loc[test_idx]
    y_test = y_ganador.loc[test_idx]

    
    # ----------GUARDAR DATASET DEL EXPERIMENTO GANADOR Y SU EDA ------------

    processed_path = PROJECT_ROOT / config["paths"]["processed_data"]
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    df_ganador.to_csv(processed_path, index=False)

    logger.info("Dataset del experimento ganador guardado en %s", processed_path)

    clean_dir = PROJECT_ROOT / config["paths"]["reports"] / "eda" / "clean"

        # Variables creadas: columnas del experimento ganador que no están en el baseline.
    df_baseline = agregar_features(
        df.copy(), cuota=False, log_monto=False, tramos_duracion=False
    )
    features_creadas = [c for c in df_ganador.columns if c not in df_baseline.columns]

    resumen_ganador = dict(resumen)
    resumen_ganador["features_creadas"] = features_creadas
    resumen_ganador["config_features"] = ganador["features"]

    info = analizar_informacion_general(
        df_ganador, logger, clean_dir, "dataset_preparado", resumen_ganador
    
    )

    generar_reporte_eda(
        df_ganador, logger, info["num_cols"], info["cat_cols"], clean_dir
    )

    # ------- SELECCIÓN DE VARIABLES -----------

    if "feature_selection" in best_model.named_steps:
        mostrar_features_seleccionados(
            best_model, X_train, mejor_tag, logger, config
        )
    else:
        logger.info(
            "%s no usa selección de variables; se omite el reporte de features",
            mejor_tag
        )

    
    # ----------- EXPLICABILIDAD --------------

    if mejor_tag.startswith("logistic"):
        explicar_modelo_lineal(
            best_model, X_train, logger, config, mejor_tag
        )
    else:
        explicar_modelo_final_shap(
            best_model, X_train, logger, config, mejor_tag
        )
    # ------- UMBRAL CON PREDICCIONES OUT-OF-FOLD (solo train) ---------

    threshold_df = ajustar_threshold(
        best_model,
        X_train,
        y_train,
        logger,
        config,
        cv,
        beta=config["threshold"]["beta"]
    )

    f2_col = f"F{int(config['threshold']['beta'])}-score"

    threshold_final = float(
        threshold_df.loc[threshold_df[f2_col].idxmax(), "Threshold"]
    )

    logger.info("Threshold seleccionado: %.3f", threshold_final)

    # ----------- EVALUACIÓN FINAL EN TEST ---------------

    evaluar_en_test(
        best_model,
        X_test,
        y_test,
        logger,
        config,
        threshold=threshold_final,
        beta=config["threshold"]["beta"],
        modelo_nombre=mejor_tag
    )

    # ------------ GUARDAR MODELO FINAL -----------------

    guardar_modelo_final(
        best_model, logger, config, mejor_tag,
        threshold_final, ganador["features"], X_train, y_train
)


if __name__ == "__main__":
    main()