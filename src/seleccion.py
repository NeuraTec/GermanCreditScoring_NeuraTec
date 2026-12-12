"""Selección de modelos con resultados de CV sobre train"""
import pandas as pd

SUFIJOS = {"fs", "cw", "l1", "l2"}

ORDEN_PARSIMONIA = {"logistic": 0, "random_forest": 1, "lightgbm": 2}


def familia(tag):
    """'lightgbm_fs_cw' -> 'lightgbm' ; 'logistic_l2_fs' -> 'logistic'."""
    return "_".join(t for t in tag.split("_") if t not in SUFIJOS)


def scoring_multimetrica(f2_scorer):
    """scoring para GridSearchCV (refit='f2')"""
    return {"f2": f2_scorer, "pr_auc": "average_precision", "roc_auc": "roc_auc"}


def extraer_metricas(grid):
    """Métricas de CV del mejor conjunto de hiperparámetros (con error estándar).

    usa grid.n_splits
    """
    i = grid.best_index_
    r = grid.cv_results_
    raiz = grid.n_splits_ ** 0.5
    return {
        "f2": float(r["mean_test_f2"][i]),
        "f2_std": float(r["std_test_f2"][i]),
        "f2_se": float(r["std_test_f2"][i]) / raiz,
        "pr_auc": float(r["mean_test_pr_auc"][i]),
        "pr_auc_se": float(r["std_test_pr_auc"][i]) / raiz,
        "roc_auc": float(r["mean_test_roc_auc"][i]),
        "roc_auc_se": float(r["std_test_roc_auc"][i]) / raiz,
    }


def tabla_seleccion(resultados):
    """métricas de CV de todos los modelos"""
    filas = {tag: r["metricas"] for tag, r in resultados.items()}
    cols = ["pr_auc", "pr_auc_se", "roc_auc", "f2", "f2_std"]
    return pd.DataFrame(filas).T.round(4)[cols].sort_values("pr_auc", ascending=False)


def elegir_final(resultados, metrica="pr_auc", preferir_simple=True):
    """Devuelve campeon, mejor_por_metrica."""
    m = {t: r["metricas"] for t, r in resultados.items()}
    mejor = max(m, key=lambda t: m[t][metrica])
    corte = m[mejor][metrica] - m[mejor][f"{metrica}_se"]
    cand = [t for t in m if m[t][metrica] >= corte]
    if preferir_simple:
        campeon = min(cand, key=lambda t: (ORDEN_PARSIMONIA[familia(t)], -m[t][metrica]))
    else:
        campeon = max(cand, key=lambda t: m[t][metrica])
    return campeon, mejor


