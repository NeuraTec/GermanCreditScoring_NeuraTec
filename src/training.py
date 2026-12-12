import joblib
import numpy as np
from scipy.stats import wilcoxon
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
from src.pipelines import construir_pipeline
from src.seleccion import scoring_multimetrica, extraer_metricas
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import FixedThresholdClassifier


def entrenar_modelos(X_train, y_train, logger, preprocessor, cv, scoring, fs_threshold="median"):
    # use_sampler=False en los *_cw (usan class_weight)
    models = {
        "logistic_l1": {
            "model": LogisticRegression(solver="liblinear", penalty="l1", max_iter=2000),
            "param_grid": {"model__C": [0.01, 0.1, 1, 10]},
            "use_fs": False
        },
        "logistic_l2": {
            "model": LogisticRegression(solver="liblinear", penalty="l2", max_iter=2000),
            "param_grid": {"model__C": [0.01, 0.1, 1, 10]},
            "use_fs": False
        },
        "logistic_l2_fs": {
            "model": LogisticRegression(solver="liblinear", penalty="l2", max_iter=2000),
            "param_grid": {"model__C": [0.01, 0.1, 1, 10]},
            "use_fs": True
        },
        "random_forest": {
            "model": RandomForestClassifier(random_state=42),
            "param_grid": {
                "model__n_estimators": [200, 400],
                "model__max_depth": [None, 5, 10],
                "model__min_samples_split": [2, 5]
            },
            "use_fs": False
        },
        "random_forest_fs": {
            "model": RandomForestClassifier(random_state=42),
            "param_grid": {
                "model__n_estimators": [200, 400],
                "model__max_depth": [None, 5, 10],
                "model__min_samples_split": [2, 5]
            },
            "use_fs": True
        },
        "lightgbm": {
            "model": LGBMClassifier(random_state=42, verbosity=-1),
            "param_grid": {
                "model__n_estimators": [100, 200],
                "model__max_depth": [-1, 3, 5],
                "model__learning_rate": [0.03, 0.1],
                "model__num_leaves": [7, 15]
            },
            "use_fs": False
        },
        "lightgbm_fs": {
            "model": LGBMClassifier(random_state=42, verbosity=-1),
            "param_grid": {
                "model__n_estimators": [100, 200],
                "model__max_depth": [-1, 3, 5],
                "model__learning_rate": [0.03, 0.1],
                "model__num_leaves": [7, 15]
            },
            "use_fs": True
        },
        # ---------- Variantes con class_weight (sin sampler) ----------
        "logistic_l2_fs_cw": {
            "model": LogisticRegression(solver="liblinear", penalty="l2", max_iter=2000,
                                        class_weight="balanced"),
            "param_grid": {"model__C": [0.01, 0.1, 1, 10]},
            "use_fs": True,
            "use_sampler": False
        },
        "random_forest_fs_cw": {
            "model": RandomForestClassifier(random_state=42, class_weight="balanced_subsample"),
            "param_grid": {
                "model__n_estimators": [200, 400],
                "model__max_depth": [None, 5, 10],
                "model__min_samples_split": [2, 5]
            },
            "use_fs": True,
            "use_sampler": False
        },
        "lightgbm_fs_cw": {
            "model": LGBMClassifier(random_state=42, verbosity=-1, class_weight="balanced"),
            "param_grid": {
                "model__n_estimators": [100, 200],
                "model__max_depth": [-1, 3, 5],
                "model__learning_rate": [0.03, 0.1],
                "model__num_leaves": [7, 15]
            },
            "use_fs": True,
            "use_sampler": False
        }
    }

    resultados = {}
    for name, info in models.items():
        logger.info("Entrenando modelo: %s", name)
        pipeline = construir_pipeline(
            info["model"], preprocessor,
            use_fs=info["use_fs"], fs_threshold=fs_threshold,
            use_sampler=info.get("use_sampler", True)
        )
        # Se calculan F2, PR-AUC y ROC-AUC en los mismos folds. Los hiperparámetros
        #  refit por f2.
        grid = GridSearchCV(
            pipeline, info["param_grid"],
            scoring=scoring_multimetrica(scoring), refit="f2",
            cv=cv, n_jobs=-1, error_score="raise"
        )
        grid.fit(X_train, y_train)
        metricas = extraer_metricas(grid)
        resultados[name] = {
            "grid": grid,
            "score": grid.best_score_,
            "model": grid.best_estimator_,
            "metricas": metricas,
        }
        logger.info(
            "%s | mejor F2 CV=%.4f (std=%.4f) | PR-AUC=%.4f | ROC-AUC=%.4f | params=%s",
            name, metricas["f2"], metricas["f2_std"], metricas["pr_auc"],
            metricas["roc_auc"], grid.best_params_
        )
    return resultados


def comparar_cv(resultados, tag_a, tag_b, X_train, y_train, logger=None, n_rep=10, seed=42):
    """compara dos modelos con CV repetida y folds pareados.
       Wilcoxon es optimista  los flolds se solapan.
    """
    modelo_a = resultados[tag_a]["model"]
    modelo_b = resultados[tag_b]["model"]

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_rep, random_state=seed)
    scoring = {"auc": "roc_auc", "pr_auc": "average_precision"}

    ra = cross_validate(modelo_a, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
    rb = cross_validate(modelo_b, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)

    resumen = {}
    for m in ("auc", "pr_auc"):
        d = ra[f"test_{m}"] - rb[f"test_{m}"]
        p_val = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        gana_a = float(np.mean(d > 0))
        msg = (f"[{m.upper()}] dif media ({tag_a} - {tag_b})={d.mean():+.4f} | "
               f"std={d.std():.4f} | {tag_a} gana en {gana_a:.0%} de {len(d)} folds | "
               f"Wilcoxon p={p_val:.3f}")

        if logger:
            logger.info(msg)
        else:
            print(msg)

        resumen[m] = {"dif_media": float(d.mean()), "gana_a": gana_a, "p_value": float(p_val)}

    return resumen


def decidir_modelo(resumen, tag_complejo, tag_simple, min_dif=0.02, min_gana=0.70, logger=None):
    """el complejo solo si mejora claro en AUC o PR-AUC; si no, el simple"""
    gana_claro = any(
        resumen[m]["dif_media"] > min_dif and resumen[m]["gana_a"] > min_gana
        for m in ("auc", "pr_auc")
    )
    elegido = tag_complejo if gana_claro else tag_simple
    if logger:
        logger.info("Regla de decisión (dif > %.2f y gana > %.0f%% de folds): %s",
                    min_dif, min_gana * 100, elegido)
    return elegido


def seleccionar_modelo(resultados, tag_elegido=None):
    """modelo elegido, o el mejor por score"""
    if tag_elegido is not None:
        return tag_elegido, resultados[tag_elegido]["model"]
    mejor_tag = max(resultados, key=lambda k: resultados[k]["score"])
    return mejor_tag, resultados[mejor_tag]["model"]



def guardar_modelo_final(best_model, logger, config, mejor_tag,
                         threshold, features_config, X_train, y_train):
    models_dir = config["_project_root"] / config["paths"]["models"]
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / f"mejor_modelo_{mejor_tag}.pkl"

    modelo_con_umbral = FixedThresholdClassifier(
        estimator=FrozenEstimator(best_model),
        threshold=float(threshold),
    ).fit(X_train, y_train)   # no reentrena el pipeline: está congelado

    paquete = {
        "modelo": modelo_con_umbral,     # .predict() aplica el umbral
        "pipeline_base": best_model,     # para explicabilidad
        "umbral": float(threshold),
        "tag": mejor_tag,
        "features": features_config,
    }
    joblib.dump(paquete, model_path)
    logger.info("Paquete guardado en %s (umbral=%.3f | features=%s)",
                model_path, threshold, features_config)
    return model_path