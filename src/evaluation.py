import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay, classification_report,
    precision_score, recall_score, f1_score, fbeta_score, roc_auc_score,
    average_precision_score
)
from sklearn.model_selection import cross_val_predict

def ajustar_threshold(modelo, X_train, y_train, logger, config, cv, beta=2.0):
    logger.info("Ajustando threshold con predicciones out-of-fold")
    y_probs = cross_val_predict(
        modelo, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]

    inicio = config["threshold"]["rango"]["inicio"]
    fin = config["threshold"]["rango"]["fin"]
    paso = config["threshold"]["rango"]["paso"]
    thresholds = np.arange(inicio, fin + paso / 2, paso)
    rows = []
    for t in thresholds:
        pred = (y_probs >= t).astype(int)
        rows.append({
            "Threshold": round(float(t), 3),
            "Precision": precision_score(y_train, pred, zero_division=0),
            "Recall": recall_score(y_train, pred, zero_division=0),
            "F1-score": f1_score(y_train, pred, zero_division=0),
            f"F{int(beta)}-score": fbeta_score(y_train, pred, beta=beta, zero_division=0)
        })
    result = pd.DataFrame(rows)

    metrics_dir = config["_project_root"] / config["paths"]["metrics"]
    reports_dir = config["_project_root"] / config["paths"]["reports"]
    metrics_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(metrics_dir / "tabla_thresholds.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    for col in ["Precision", "Recall", "F1-score", f"F{int(beta)}-score"]:
        ax.plot(result["Threshold"], result[col], label=col)
    ax.set(xlabel="Threshold", ylabel="Score", title="Ajuste de threshold para clase bad")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(reports_dir / "threshold_tuning_F2.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return result

def bootstrap_ic(y_true, y_pred, beta=2.0, n_boot=2000, seed=42):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    res = {"recall": [], "precision": [], "fbeta": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt, yp = y_true[idx], y_pred[idx]
        res["recall"].append(recall_score(yt, yp, zero_division=0))
        res["precision"].append(precision_score(yt, yp, zero_division=0))
        res["fbeta"].append(fbeta_score(yt, yp, beta=beta, zero_division=0))
    ic = {}
    for k, v in res.items():
        lo, hi = np.percentile(v, [2.5, 97.5])
        ic[k] = [round(float(lo), 4), round(float(hi), 4)]
    return ic

def evaluar_en_test(modelo, X_test, y_test, logger, config, threshold, beta=2.0, modelo_nombre="modelo"):
    y_probs = modelo.predict_proba(X_test)[:, 1]
    y_pred = (y_probs >= threshold).astype(int)

    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    fbeta = fbeta_score(y_test, y_pred, beta=beta, zero_division=0)
    auc = roc_auc_score(y_test, y_probs)
    pr_auc = average_precision_score(y_test, y_probs)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    metrics_dir = config["_project_root"] / config["paths"]["metrics"]
    reports_dir = config["_project_root"] / config["paths"]["reports"]
    metrics_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    disp = ConfusionMatrixDisplay(cm, display_labels=["good", "bad"])
    fig, ax = plt.subplots(figsize=(7, 7))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Test | Threshold={threshold:.2f} | F2={fbeta:.3f} | PR-AUC={pr_auc:.3f}")
    fig.tight_layout()
    fig.savefig(metrics_dir / f"matriz_confusion_{modelo_nombre}.png", dpi=300)
    plt.close(fig)

    report = classification_report(
        y_test, y_pred, labels=[0, 1],
        target_names=["good", "bad"], zero_division=0
    )
    (metrics_dir / f"classification_report_{modelo_nombre}.txt").write_text(report, encoding="utf-8")

    metrics = {
        "model": modelo_nombre, "dataset": "test",
        "precision_bad": round(precision, 4),
        "recall_bad": round(recall, 4),
        "f1_bad": round(f1, 4),
        f"f{int(beta)}_bad": round(fbeta, 4),
        "roc_auc": round(auc, 4), "pr_auc": round(pr_auc, 4),
        "threshold": float(threshold),
        "evaluated_at": datetime.now().isoformat()
    }
    
    ic = bootstrap_ic(y_test, y_pred, beta=beta)
    metrics["ic95_recall_bad"] = ic["recall"]
    metrics["ic95_precision_bad"] = ic["precision"]
    metrics[f"ic95_f{int(beta)}_bad"] = ic["fbeta"]
    with open(metrics_dir / f"metrics_final_{modelo_nombre}.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
    logger.info("Métricas en test: %s", metrics)

    # Distribución de probabilidades por clase real.
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(y_probs[np.asarray(y_test) == 0], bins=20, alpha=0.6, label="Real: good")
    ax.hist(y_probs[np.asarray(y_test) == 1], bins=20, alpha=0.6, label="Real: bad")
    ax.axvline(threshold, linestyle="--", label=f"Threshold={threshold:.2f}")
    ax.set_xlabel("Probabilidad estimada de bad")
    ax.set_ylabel("Frecuencia")
    ax.set_title("Distribución de probabilidades - Test")
    ax.legend()
    fig.tight_layout()
    fig.savefig(reports_dir / f"distribucion_probabilidades_{modelo_nombre}.png", dpi=300)
    plt.close(fig)
    return metrics
