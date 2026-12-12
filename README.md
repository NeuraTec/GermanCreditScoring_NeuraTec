# NeuraTec | German Credit Scoring

Proyecto de clasificación de riesgo crediticio usando el dataset German Credit Risk de Kaggle.

## Dataset esperado

Guarda el CSV descargado en:

`data/raw/german_credit_data.csv`

El archivo debe contener estas columnas (los nombres distinguen mayúsculas/minúsculas):

- `Age`
- `Sex`
- `Job`
- `Housing`
- `Saving accounts`
- `Checking account`
- `Credit amount`
- `Duration`
- `Purpose`
- `Risk`

La variable objetivo `Risk` debe contener `good` y `bad`.

## Convención de la variable objetivo

- `good` = 0
- `bad` = 1

El modelo estima la probabilidad de pertenecer a la clase `bad`. Por eso Recall, Precision, F1 y F2 se calculan para detectar solicitantes clasificados como `bad`.

## Instalación

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Ejecución

Desde la raíz del proyecto:

```bash
python main.py
```
## App

La app está hecha con Streamlit y carga el modelo de `app/models/`.

```bash
cd app
streamlit run app.py
```

Si reentrenas, copia el `.pkl` nuevo de `artifacts/models/` a `app/models/`.
## Resultados

El proceso guarda:

- `logs/entrenamiento.log`: registro de ejecución.
- `artifacts/reports/`: EDA y gráficos.
- `artifacts/metrics/`: matriz de confusión, métricas y tabla de thresholds.
- `artifacts/models/`: pipeline entrenado.
- `artifacts/explainability/`: resumen SHAP.
- `artifacts/feature_selection/`: variables seleccionadas, si se activa esa etapa.

## Decisiones metodológicas

- Los valores faltantes de variables predictoras se imputan dentro del pipeline.
- `Job` se trata como variable categórica, aunque venga codificada con números.
- Se utiliza `RandomOverSampler` dentro del pipeline, únicamente en los folds de entrenamiento. Esto evita generar valores fraccionarios en las columnas one-hot.
- La clase positiva es `bad`, porque el objetivo del proyecto es identificar solicitantes de mayor riesgo.
- El threshold se ajusta con predicciones out-of-fold del conjunto de entrenamiento. El test queda reservado para la evaluación final.

## Limitaciones

Este dataset es pequeño y antiguo. Sirve para aprendizaje y portfolio, no para desplegar decisiones crediticias reales. La etiqueta `Risk` es una clasificación histórica del dataset, no una probabilidad de incumplimiento calibrada ni una política crediticia vigente. Revisa sesgos, variables sensibles y requisitos legales antes de cualquier uso real.
