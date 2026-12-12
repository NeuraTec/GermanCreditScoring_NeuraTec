import logging
import numpy as np
import pandas as pd
import shap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt




# ===========  SHAP para modelos de árboles (RF, LightGBM) =================
def explicar_modelo_final_shap(
    pipeline, X, logger, config, modelo_nombre="modelo"
):
    logger.info("Generando explicación SHAP...")

    steps = pipeline.named_steps

    
    X_t = steps["preprocessor"].transform(X)
    feature_names = np.asarray(
        steps["preprocessor"].get_feature_names_out()
    )

    logger.info(
        "SHAP: variables después del preprocesamiento: %d",
        len(feature_names)
    )

    # solo las seleccionadas
    if "feature_selection" in steps:
        selector = steps["feature_selection"]

        X_t = selector.transform(X_t)
        feature_names = feature_names[selector.get_support()]

        logger.info(
            "SHAP: variables seleccionadas por Feature Selection: %d",
            len(feature_names)
        )

    model = steps["model"]

    n = min(200, X_t.shape[0])
    X_sample = X_t[:n]

    logger.info(
        "SHAP: muestra=%d | características=%d",
        X_sample.shape[0],
        X_sample.shape[1]
    )

    try:

        if hasattr(model, "feature_importances_"):

            explainer = shap.TreeExplainer(model)
            values = explainer.shap_values(X_sample)

        else:

            background = X_t[:min(50, X_t.shape[0])]

            # silenciar logs de shap
            logging.getLogger("shap").setLevel(logging.WARNING)
            logging.getLogger(
                "shap.explainers._kernel"
            ).setLevel(logging.WARNING)

            explainer = shap.KernelExplainer(
                model.predict_proba,
                background
            )

            values = explainer.shap_values(X_sample)

        # quedarse con la clase positiva
        if isinstance(values, list):
            values = values[1]

        else:
            values = np.asarray(values)

            if values.ndim == 3:

                # SHAP reciente: (muestras, características, clases).
                if values.shape[-1] == 2:
                    values = values[:, :, 1]

                elif values.shape[-1] == 1:
                    values = values[:, :, 0]

        if values.ndim != 2:
            raise ValueError(
                f"Dimensiones SHAP inesperadas: {values.shape}"
            )

        if values.shape[1] != len(feature_names):
            raise ValueError(
                "No coinciden las dimensiones SHAP y las variables: "
                f"SHAP={values.shape[1]}, "
                f"variables={len(feature_names)}"
            )

        logger.info(
            "SHAP calculado correctamente: %d muestras, %d variables",
            values.shape[0],
            values.shape[1]
        )

        output_dir = (
            config["_project_root"]
            / config["paths"]["explainability"]
        )
        output_dir.mkdir(parents=True, exist_ok=True)

        shap.summary_plot(
            values,
            features=X_sample,
            feature_names=feature_names,
            plot_type="dot",
            max_display=len(feature_names),
            show=False,
            plot_size=(12, max(6, len(feature_names) * 0.4))
        )

        plt.tight_layout()

        path = output_dir / f"shap_summary_{modelo_nombre}.png"

        plt.savefig(
            path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        logger.info("SHAP guardado en %s", path)

        return path

    except Exception as exc:
        logger.exception("No se pudo generar SHAP: %s", exc)
        plt.close("all")
        return None




# ======= Explicación para regresión logística (L1, L2, con o sin selección)========
def _a_denso(X):
    return X.toarray() if hasattr(X, "toarray") else np.asarray(X)


def explicar_modelo_lineal(pipeline, X, logger, config, modelo_nombre="modelo", top=20,con_shap=False):
    """coeficientes, odds ratios y shap lineal"""
    logger.info("Generando explicación de modelo lineal...")

    steps = pipeline.named_steps
    X_t = _a_denso(steps["preprocessor"].transform(X))
    feature_names = np.asarray(steps["preprocessor"].get_feature_names_out())

    if "feature_selection" in steps:
        selector = steps["feature_selection"]
        X_t = _a_denso(selector.transform(X_t))
        feature_names = feature_names[selector.get_support()]

    model = steps["model"]
    coef = model.coef_[0]

    if len(coef) != len(feature_names):
        logger.error("Coeficientes (%d) y variables (%d) no coinciden", len(coef), len(feature_names))
        return None

    tabla = pd.DataFrame({
        "variable": feature_names,
        "coeficiente": coef,
        "odds_ratio": np.exp(coef),
    })
    tabla["abs_coef"] = tabla["coeficiente"].abs()
    tabla = tabla.sort_values("abs_coef", ascending=False).reset_index(drop=True)

    n_cero = int((tabla["coeficiente"] == 0).sum())
    logger.info("Coeficientes: %d variables | %d con coeficiente 0", len(tabla), n_cero)
    logger.info("Top 10 por |coef|:\n%s", tabla.head(10).round(4).to_string(index=False))

    output_dir = config["_project_root"] / config["paths"]["explainability"]
    output_dir.mkdir(parents=True, exist_ok=True)

    
    csv_path = output_dir / f"coeficientes_{modelo_nombre}.csv"
    tabla.drop(columns="abs_coef").to_csv(csv_path, index=False)

    # grafico top N sin coef 0
    sel = tabla[tabla["coeficiente"] != 0].head(top).iloc[::-1]
    colores = ["#c0392b" if c > 0 else "#2e86c1" for c in sel["coeficiente"]]

    fig, ax = plt.subplots(figsize=(10, max(4, len(sel) * 0.35)))
    ax.barh(sel["variable"], sel["coeficiente"], color=colores)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Coeficiente (rojo: sube el riesgo de 'malo' | azul: lo baja)")
    ax.set_title(f"Coeficientes - {modelo_nombre}")
    plt.tight_layout()
    coef_path = output_dir / f"coeficientes_{modelo_nombre}.png"
    fig.savefig(coef_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Coeficientes guardados en %s y %s", csv_path, coef_path)

    # shap lineal (opcional)
    if con_shap:
        try:
            n = min(200, X_t.shape[0])
            explainer = shap.LinearExplainer(model, X_t)
            values = np.asarray(explainer.shap_values(X_t[:n]))
            if values.ndim == 3:
                values = values[:, :, -1]

            shap.summary_plot(
                values, features=X_t[:n], feature_names=feature_names,
                plot_type="dot", max_display=min(len(feature_names), top), show=False,
            )
            plt.tight_layout()
            shap_path = output_dir / f"shap_summary_{modelo_nombre}.png"
            plt.savefig(shap_path, dpi=300, bbox_inches="tight")
            plt.close()
            logger.info("SHAP lineal guardado en %s", shap_path)
        except Exception as exc:
            logger.warning(
                "No se pudo generar SHAP lineal (los coeficientes sí se guardaron): %s", exc
            )
            plt.close("all")

    return csv_path