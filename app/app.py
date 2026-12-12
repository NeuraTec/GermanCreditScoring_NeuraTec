import os
import uuid
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from datetime import datetime


# ========== CONFIGURACIÓN GENERAL ============

st.set_page_config(
    page_title="NeuraTec | Analizador de Riesgo Crediticio",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "models", "modelo_credit_risk.pkl")
LOG_PATH = os.path.join(BASE_DIR, "artifacts", "trazabilidad", "evaluaciones.csv")

MODEL_NAME = "Regresión logística L2"
MODEL_VERSION = "v1.0"
POLICY_VERSION = "v1.0"

#banda de revision manual (ej. 0.8 * umbral)
BANDA_REVISION = 0.8


def _ancho_completo():
    """
    Compatibilidad entre versiones de Streamlit:
    las nuevas usan width="stretch"; las antiguas use_container_width=True.
    """
    try:
        from packaging.version import Version
        if Version(st.__version__) >= Version("1.50.0"):
            return {"width": "stretch"}
    except Exception:
        pass
    return {"use_container_width": True}


STRETCH = _ancho_completo()

# columnas internas del modelo (no traducir)

FIELDS = [
    "Age",
    "Sex",
    "Job",
    "Housing",
    "Saving accounts",
    "Checking account",
    "Credit amount",
    "Duration",
    "Purpose",
    "Monthly payment"
]

CATEGORICAL_FIELDS = [
    "Sex",
    "Housing",
    "Saving accounts",
    "Checking account",
    "Purpose"
]

NUMERIC_COLUMNS = ["Age", "Credit amount", "Duration", "Monthly payment"]

CATEGORIAS_VALIDAS = {
    "Sex": {"male", "female"},
    "Housing": {"own", "rent", "free"},
    "Saving accounts": {"unknown", "little", "moderate", "quite rich", "rich"},
    "Checking account": {"unknown", "little", "moderate", "rich"},
    "Purpose": {
        "car", "furniture/equipment", "radio/TV", "domestic appliances",
        "repairs", "education", "business", "vacation/others"
    }
}

# =========== TRADUCCIONES ================

COLUMNAS_ES = {
    "Age": "Edad",
    "Sex": "Sexo",
    "Job": "Ocupación",
    "Housing": "Tipo de vivienda",
    "Saving accounts": "Cuenta de ahorros",
    "Checking account": "Cuenta corriente",
    "Credit amount": "Monto del crédito",
    "Duration": "Duración del crédito",
    "Purpose": "Propósito del crédito",
    "Monthly payment": "Cuota mensual"
}

VALORES_ES = {
    "male": "Masculino",
    "female": "Femenino",

    "own": "Propia",
    "rent": "Arrendada",
    "free": "Gratuita",

    "little": "Baja",
    "moderate": "Moderada",
    "quite rich": "Bastante alta",
    "rich": "Alta",
    "unknown": "Sin información",

    "car": "Vehículo",
    "furniture/equipment": "Muebles y equipos",
    "radio/TV": "Radio y televisión",
    "domestic appliances": "Electrodomésticos",
    "repairs": "Reparaciones",
    "education": "Educación",
    "business": "Negocios",
    "vacation/others": "Vacaciones y otros"
}

# codigos german credit: 0=no calif/no res, 1=no calif/res,
# 2=calificado,3=alto/directivo
OCUPACIONES_ES = {
    0: "No calificado / desempleado (no residente)",
    1: "Trabajador no calificado (residente)",
    2: "Empleado calificado / funcionario",
    3: "Directivo / independiente / empleado altamente calificado"
}

OCUPACIONES_EN = {v: k for k, v in OCUPACIONES_ES.items()}

VALORES_EN = {v: k for k, v in VALORES_ES.items()}

COLUMNAS_EN = {v: k for k, v in COLUMNAS_ES.items()}


def traducir_valor(valor):
    if pd.isna(valor):
        return "Sin información"
    valor = str(valor)
    return VALORES_ES.get(valor, valor)


def traducir_ocupacion(valor):
    try:
        if pd.isna(valor):
            return "Sin información"
        return OCUPACIONES_ES.get(int(float(valor)), str(valor))
    except (ValueError, TypeError):
        return str(valor)


def traducir_dataframe(df):
    """
    Traduce una COPIA del DataFrame (nunca el que va al modelo).
    Traduce todas las columnas que no sean numéricas, sin depender
    del dtype exacto (object o string según la versión de pandas).
    """
    resultado = df.copy()
    resultado.rename(columns=COLUMNAS_ES, inplace=True)

    for columna in resultado.columns:
        if columna == "Ocupación":
            continue
        if not pd.api.types.is_numeric_dtype(resultado[columna]):
            resultado[columna] = resultado[columna].map(traducir_valor)

    if "Ocupación" in resultado.columns:
        resultado["Ocupación"] = resultado["Ocupación"].apply(traducir_ocupacion)

    return resultado


def convertir_columnas_a_ingles(df):
    resultado = df.copy()
    resultado.columns = [str(c).strip() for c in resultado.columns]
    resultado.rename(columns=COLUMNAS_EN, inplace=True)
    return resultado


def convertir_valores_a_ingles(df):
    resultado = df.copy()

    for columna in CATEGORICAL_FIELDS:
        if columna in resultado.columns:
            resultado[columna] = resultado[columna].apply(
                lambda x: (
                    VALORES_EN.get(str(x).strip(), str(x).strip())
                    if pd.notna(x)
                    else "unknown"
                )
            )

    return resultado


def normalizar_ocupacion(valor):
    """Acepta el código (0-3) o la etiqueta en español."""
    if pd.isna(valor):
        return None

    texto = str(valor).strip()

    if texto in OCUPACIONES_EN:
        return str(OCUPACIONES_EN[texto])

    try:
        return str(int(float(texto)))
    except ValueError:
        return texto

# =========  CARGA DEL MODELO ===========

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"No se encontró el modelo: {MODEL_PATH}")

    paquete = joblib.load(MODEL_PATH)

    if not isinstance(paquete, dict):
        raise TypeError("El archivo del modelo no contiene un diccionario válido.")

    for clave in ["modelo", "pipeline_base", "umbral", "tag", "features"]:
        if clave not in paquete:
            raise KeyError(f"Falta la clave '{clave}' en el archivo del modelo.")

    if not hasattr(paquete["modelo"], "predict_proba"):
        raise AttributeError("El modelo no dispone del método predict_proba.")

    if not 0 <= float(paquete["umbral"]) <= 1:
        raise ValueError("El umbral almacenado debe estar entre 0 y 1.")

    return paquete


try:
    paquete = load_model()

    model = paquete["modelo"]
    pipeline_base = paquete["pipeline_base"]

    threshold = float(paquete["umbral"])
    artifact_tag = str(paquete["tag"])

except Exception as error:
    st.error(f"No fue posible cargar el modelo: {error}")
    st.stop()

# ======= PREPARACIÓN DE DATOS Y PREDICCIÓN ===========

def prepare(df):

    resultado = df.copy()

    resultado["Job"] = resultado["Job"].astype(str)
    resultado["Saving accounts"] = resultado["Saving accounts"].fillna("unknown")
    resultado["Checking account"] = resultado["Checking account"].fillna("unknown")

    return resultado[FIELDS]


def obtener_indice_clase_positiva(modelo):

    clases = getattr(modelo, "classes_", None)

    if clases is None:
        raise ValueError("No fue posible identificar las clases del modelo.")

    for indice, clase in enumerate(clases):
        if clase == 1 or str(clase) == "1":
            return indice

    raise ValueError("No se encontró la clase positiva 1 en el modelo.")


def probability(modelo, X):

    X_preparado = prepare(X)
    probabilidades = modelo.predict_proba(X_preparado)
    indice_positivo = obtener_indice_clase_positiva(modelo)

    return probabilidades[:, indice_positivo]

# ===== CLASIFICACIÓN Y PUNTAJE ===

def clasificar(probabilidades, umbral):

    resultados = []

    for probabilidad in probabilidades:

        if probabilidad < umbral * BANDA_REVISION:
            resultados.append("Bajo riesgo")
        elif probabilidad < umbral:
            resultados.append("Revisión manual")
        else:
            resultados.append("Alto riesgo")

    return resultados


def clasificar_binario(probabilidades, umbral):

    return np.where(
        np.asarray(probabilidades) >= umbral,
        "Perfil de alto riesgo",
        "Buen perfil crediticio"
    )


def score(df, probabilidades):

    resultado = df.copy()

    resultado["Probabilidad de impago"] = probabilidades
    resultado["Puntaje crediticio ilustrativo"] = (
        850 - 550 * np.asarray(probabilidades)
    ).round(0).astype(int)
    resultado["Dictamen"] = clasificar(probabilidades, threshold)

    return resultado

# ==========  INTERPRETACIÓN DEL MODELO LINEAL ==========

def obtener_estimador_base(modelo):
    """
    Baja por los envoltorios (calibración, wrappers) hasta encontrar
    el Pipeline o el estimador que tiene coeficientes.
    """
    candidato = modelo

    for _ in range(6):

        if hasattr(candidato, "named_steps") or hasattr(candidato, "coef_"):
            return candidato

        calibrados = getattr(candidato, "calibrated_classifiers_", None)
        if calibrados:
            candidato = calibrados[0]
            continue

        siguiente = getattr(candidato, "estimator_", None)
        if siguiente is None:
            siguiente = getattr(candidato, "estimator", None)

        if siguiente is None:
            break

        candidato = siguiente

    return candidato


def pasos_de_transformacion(base, pipeline_previo):
    """
    Pasos previos al clasificador final que SÍ transforman datos.
    Omite los que no tienen transform (p. ej. SMOTE), que solo se
    usan al entrenar y causaban el error "no attribute 'transform'".
    """
    pasos = []

    if hasattr(base, "steps"):
        for _, paso in base.steps[:-1]:
            if paso is None or isinstance(paso, str):
                continue
            if hasattr(paso, "transform"):
                pasos.append(paso)

    if not pasos and hasattr(pipeline_previo, "transform"):
        pasos = [pipeline_previo]

    return pasos


def aplicar_pasos(pasos, X):
    for paso in pasos:
        X = paso.transform(X)
    return X


def nombres_de_pasos(pasos):
    nombres = None

    for paso in pasos:
        try:
            if nombres is None:
                nombres = list(paso.get_feature_names_out())
            else:
                nombres = list(paso.get_feature_names_out(nombres))
        except Exception:
            nombres = None

    return nombres


def componentes_lineales(modelo, pipeline_previo):
    """
    Devuelve: pasos de transformación, estimador final, coeficientes,
    intercepto y nombres de las variables transformadas.
    """
    base = obtener_estimador_base(modelo)

    if hasattr(base, "steps"):
        final = base.steps[-1][1]
    else:
        final = base

    if not hasattr(final, "coef_"):
        raise ValueError(
            "El estimador final no contiene coeficientes. "
            "Comprueba que el modelo sea una regresión logística."
        )

    coef = np.asarray(final.coef_).ravel()

    intercepto = 0.0
    if hasattr(final, "intercept_"):
        intercepto = float(np.ravel(final.intercept_)[0])

    pasos = pasos_de_transformacion(base, pipeline_previo)
    nombres = nombres_de_pasos(pasos) if pasos else None

    if nombres is None or len(nombres) != len(coef):
        nombres = [f"Variable transformada {i + 1}" for i in range(len(coef))]

    return pasos, final, coef, intercepto, nombres


def coeficientes_transformados(modelo, pipeline_previo):
    """Pesos generales del modelo (no dependen del solicitante)."""
    _, _, coef, _, nombres = componentes_lineales(modelo, pipeline_previo)

    df = pd.DataFrame({
        "Variable": [etiqueta_transformada(n) for n in nombres],
        "Coeficiente": coef
    })

    df["Efecto"] = np.where(
        df["Coeficiente"] >= 0, "Aumenta el riesgo", "Reduce el riesgo"
    )

    df.sort_values("Coeficiente", ascending=True, inplace=True)

    return df


def mostrar_coeficientes(df, clave):

    fig = px.bar(
        df,
        x="Coeficiente",
        y="Variable",
        orientation="h",
        color="Efecto",
        color_discrete_map={
            "Aumenta el riesgo": "#dc2626",
            "Reduce el riesgo": "#16a34a"
        },
        template="plotly_white",
        title="Pesos de la regresión logística"
    )

    fig.add_vline(x=0, line_dash="dash", line_color="gray")

    fig.update_layout(
        height=max(380, 26 * len(df)),
        legend_title_text="",
        yaxis_title="",
        xaxis_title="Peso del coeficiente"
    )

    st.plotly_chart(fig, key=f"fig_coef_{clave}", **STRETCH)

    st.caption(
        "Los pesos positivos aumentan la probabilidad de impago y los "
        "negativos la reducen. Dependen del escalado y la codificación."
    )


def descomponer_nombre(nombre):
    """
    'cat__Saving accounts_little' -> ('Saving accounts', 'little')
    'num__Age'                    -> ('Age', None)
    Compara contra las columnas reales (sin str.replace).
    """
    nombre = str(nombre)
    limpio = nombre.split("__", 1)[1] if "__" in nombre else nombre

    for campo in sorted(FIELDS, key=len, reverse=True):

        if limpio == campo:
            return campo, None

        if limpio.startswith(campo + "_"):
            return campo, limpio[len(campo) + 1:]

    return limpio, None


def etiqueta_transformada(nombre):

    campo, categoria = descomponer_nombre(nombre)
    campo_es = COLUMNAS_ES.get(campo, campo)

    if categoria is None:
        return campo_es

    if campo == "Job":
        categoria_es = traducir_ocupacion(categoria)
    else:
        categoria_es = VALORES_ES.get(categoria, categoria)

    return f"{campo_es}: {categoria_es}"


def calcular_contribuciones(modelo, pipeline_previo, datos):
    """
    Contribución de cada variable a la predicción de ESTE solicitante:
    coeficiente x valor transformado (escala log-odds).
    """
    pasos, _, coef, intercepto, nombres = componentes_lineales(
        modelo, pipeline_previo
    )

    if not pasos:
        raise ValueError(
            "No se encontró el preprocesador para transformar los datos."
        )

    X = aplicar_pasos(pasos, prepare(datos))

    if hasattr(X, "toarray"):
        X = X.toarray()

    x = np.asarray(X).ravel()

    if len(x) != len(coef):
        raise ValueError(
            "La cantidad de variables transformadas no coincide "
            "con la cantidad de coeficientes."
        )

    detalle = pd.DataFrame({
        "Campo": [descomponer_nombre(n)[0] for n in nombres],
        "Variable": [etiqueta_transformada(n) for n in nombres],
        "Valor transformado": x,
        "Coeficiente": coef,
        "Contribución": coef * x
    })

    por_variable = (
        detalle.groupby("Campo", as_index=False)["Contribución"].sum()
    )

    por_variable["Variable"] = por_variable["Campo"].map(
        lambda c: COLUMNAS_ES.get(c, c)
    )

    por_variable["Efecto"] = np.where(
        por_variable["Contribución"] >= 0,
        "Aumenta el riesgo",
        "Reduce el riesgo"
    )

    por_variable.sort_values("Contribución", ascending=True, inplace=True)

    detalle["Magnitud"] = detalle["Contribución"].abs()
    detalle.sort_values("Magnitud", ascending=False, inplace=True)

    return por_variable, detalle.drop(columns=["Campo", "Magnitud"]), intercepto


def importancia_global(modelo, pipeline_previo):
    """Suma de |coeficientes| agrupada por variable original."""
    _, _, coef, _, nombres = componentes_lineales(modelo, pipeline_previo)

    df = pd.DataFrame({
        "Campo": [descomponer_nombre(n)[0] for n in nombres],
        "Importancia": np.abs(coef)
    })

    agrupado = df.groupby("Campo", as_index=False)["Importancia"].sum()
    agrupado["Variable"] = agrupado["Campo"].map(lambda c: COLUMNAS_ES.get(c, c))
    agrupado.sort_values("Importancia", ascending=True, inplace=True)

    return agrupado



# ========== TRAZABILIDAD =============

def registrar_evaluacion(tipo_evaluacion, probabilidades, dictamenes, umbral_aplicado):

    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

    fecha = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    registros = [
        {
            "ID evaluación": str(uuid.uuid4()),
            "Fecha de evaluación": fecha,
            "Probabilidad de impago": round(float(p), 6),
            "Dictamen": d,
            "Umbral aplicado": float(umbral_aplicado),
            "Versión de política": POLICY_VERSION,
            "Modelo": MODEL_NAME,
            "Versión del modelo": MODEL_VERSION,
            "Identificador del artefacto": artifact_tag,
            "Tipo de evaluación": tipo_evaluacion
        }
        for p, d in zip(probabilidades, dictamenes)
    ]

    nuevo = pd.DataFrame(registros)

    existe = os.path.exists(LOG_PATH)

    nuevo.to_csv(
        LOG_PATH,
        mode="a" if existe else "w",
        header=not existe,
        index=False,
        encoding="utf-8" if existe else "utf-8-sig"
    )

    return nuevo


def cargar_trazabilidad():

    if not os.path.exists(LOG_PATH):
        return pd.DataFrame()

    try:
        return pd.read_csv(LOG_PATH)
    except Exception:
        return pd.DataFrame()



# ========= CARGA MASIVA ==============

def crear_plantilla():

    return pd.DataFrame([
        {
            "Edad": 35,
            "Sexo": "Masculino",
            "Ocupación": 2,
            "Tipo de vivienda": "Propia",
            "Cuenta de ahorros": "Moderada",
            "Cuenta corriente": "Baja",
            "Monto del crédito": 5000,
            "Duración del crédito": 24,
            "Propósito del crédito": "Vehículo",
            "Cuota mensual": 208.33
        }
    ])


def preparar_archivo_masivo(df):

    resultado = convertir_columnas_a_ingles(df)

    faltantes = [c for c in FIELDS if c not in resultado.columns]

    if faltantes:
        raise ValueError(
            "Faltan estas columnas: "
            + ", ".join(COLUMNAS_ES.get(c, c) for c in faltantes)
        )

    resultado = convertir_valores_a_ingles(resultado)
    resultado = resultado[FIELDS].copy()

    for columna in NUMERIC_COLUMNS:
        resultado[columna] = pd.to_numeric(resultado[columna], errors="coerce")

    resultado["Job"] = resultado["Job"].apply(normalizar_ocupacion)

    return resultado


def validar_datos(df):
    """Devuelve una lista de errores que impiden evaluar el archivo."""

    errores = []

    for columna in NUMERIC_COLUMNS:
        nulos = int(df[columna].isna().sum())
        if nulos:
            errores.append(
                f"'{COLUMNAS_ES[columna]}' tiene {nulos} valor(es) vacío(s) "
                "o no numérico(s)."
            )

    if not errores:

        if ((df["Age"] < 18) | (df["Age"] > 100)).any():
            errores.append("'Edad' debe estar entre 18 y 100 años.")

        if (df["Credit amount"] <= 0).any():
            errores.append("'Monto del crédito' debe ser mayor que 0.")

        if (df["Duration"] <= 0).any():
            errores.append("'Duración del crédito' debe ser mayor que 0.")

    if df["Job"].isna().any() or not df["Job"].isin(["0", "1", "2", "3"]).all():
        errores.append(
            "'Ocupación' debe ser un código de 0 a 3 o una de estas "
            "etiquetas: " + "; ".join(OCUPACIONES_ES.values()) + "."
        )

    for columna, validas in CATEGORIAS_VALIDAS.items():
        invalidas = sorted(set(df[columna].dropna().astype(str)) - validas)
        if invalidas:
            errores.append(
                f"'{COLUMNAS_ES[columna]}' tiene categorías no reconocidas: "
                + ", ".join(invalidas[:5])
            )

    return errores


def leer_archivo(uploaded_file):

    nombre = uploaded_file.name.lower()

    if nombre.endswith(".csv"):
        return pd.read_csv(uploaded_file)

    if nombre.endswith(".xlsx"):
        return pd.read_excel(uploaded_file)

    raise ValueError("Formato no compatible. Utiliza CSV o XLSX.")



# =======  ESTILOS ============

st.markdown("""
<style>

[data-testid="stAppViewContainer"] {
    background-color: #f7f9fc;
}

.block-container {
    padding-top: 1.5rem;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 15px;
    border-radius: 10px;
    border: 1px solid #e5e7eb;
}

</style>
""", unsafe_allow_html=True)



# ========== ENCABEZADO ==============

st.title("📊 NeuraTec | Analizador de Riesgo Crediticio")

st.caption(
    "Sistema de evaluación de riesgo crediticio basado en aprendizaje automático"
)

st.divider()

# =========== BARRA LATERAL ============

with st.sidebar:

    st.title("NeuraTec")
    st.caption("Analizador de riesgo crediticio")

    st.divider()

    st.subheader("Configuración vigente")

    st.metric("Umbral de decisión", f"{threshold:.2%}")

    st.caption(
        "Este umbral proviene del artefacto entrenado. "
        "No se modifica desde esta sección."
    )

    st.divider()

    st.subheader("Información del modelo")

    st.write(f"**Modelo:** {MODEL_NAME}")
    st.write(f"**Versión:** {MODEL_VERSION}")
    st.write(f"**Versión de política:** {POLICY_VERSION}")
    st.write(f"**Identificador del artefacto:** {artifact_tag}")

    st.divider()

    st.caption("NeuraTec | Inteligencia artificial aplicada a decisiones")

# ======= PESTAÑAS PRINCIPALES ===============

tab1, tab2, tab3 = st.tabs([
    "👤 Evaluación individual",
    "📁 Evaluación masiva",
    "⚙️ Gobierno y monitoreo"
])

# ========== EVALUACIÓN INDIVIDUAL ==============

with tab1:

    st.subheader("Evaluación individual")

    st.write(
        "Introduce la información del solicitante para estimar "
        "su probabilidad de incumplimiento."
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        edad = st.number_input("Edad", min_value=18, max_value=100, value=35)

        sexo_es = st.selectbox("Sexo", ["Masculino", "Femenino"])

        ocupacion = st.selectbox(
            "Ocupación",
            options=[0, 1, 2, 3],
            index=2,
            format_func=lambda x: OCUPACIONES_ES[x]
        )

    with col2:

        vivienda_es = st.selectbox(
            "Tipo de vivienda",
            ["Propia", "Arrendada", "Gratuita"]
        )

        ahorros_es = st.selectbox(
            "Cuenta de ahorros",
            ["Sin información", "Baja", "Moderada", "Bastante alta", "Alta"]
        )

        cuenta_es = st.selectbox(
            "Cuenta corriente",
            ["Sin información", "Baja", "Moderada", "Alta"]
        )

    with col3:

        monto = st.number_input(
            "Monto del crédito",
            min_value=1.0,
            max_value=1000000.0,
            value=5000.0,
            step=100.0
        )

        duracion = st.number_input(
            "Duración del crédito (meses)",
            min_value=1,
            max_value=120,
            value=24
        )

        proposito_es = st.selectbox(
            "Propósito del crédito",
            [
                "Vehículo",
                "Muebles y equipos",
                "Radio y televisión",
                "Electrodomésticos",
                "Reparaciones",
                "Educación",
                "Negocios",
                "Vacaciones y otros"
            ]
        )

    cuota_mensual = monto / duracion

    st.metric("Cuota mensual estimada (sin intereses)", f"{cuota_mensual:,.2f}")


    datos = pd.DataFrame([{
        "Age": edad,
        "Sex": VALORES_EN[sexo_es],
        "Job": str(ocupacion),
        "Housing": VALORES_EN[vivienda_es],
        "Saving accounts": VALORES_EN[ahorros_es],
        "Checking account": VALORES_EN[cuenta_es],
        "Credit amount": monto,
        "Duration": duracion,
        "Purpose": VALORES_EN[proposito_es],
        "Monthly payment": cuota_mensual
    }])

    st.divider()

    if st.button("Evaluar solicitante", type="primary", **STRETCH):

        try:

            probabilidades = probability(model, datos)
            resultado = score(datos, probabilidades)
            dictamen_eval = resultado["Dictamen"].iloc[0]

            registro = registrar_evaluacion(
                tipo_evaluacion="Individual",
                probabilidades=probabilidades,
                dictamenes=[dictamen_eval],
                umbral_aplicado=threshold
            )

            # contribuciones por solicitante.
            try:
                contribuciones = calcular_contribuciones(
                    model, pipeline_base, datos
                )
                error_contribuciones = None
            except Exception as error_c:
                contribuciones = None
                error_contribuciones = str(error_c)

            try:
                coeficientes = coeficientes_transformados(
                    model, pipeline_base
                )
            except Exception:
                coeficientes = None

            st.session_state["eval_individual"] = {
                "id": uuid.uuid4().hex[:8],
                "datos": datos.copy(),
                "resultado": resultado,
                "prob": float(probabilidades[0]),
                "registro": registro,
                "contribuciones": contribuciones,
                "error_contribuciones": error_contribuciones,
                "coeficientes": coeficientes
            }

            # limpia simulacion previa.
            st.session_state.pop("whatif", None)

        except Exception as error:
            st.error(f"No fue posible evaluar al solicitante: {error}")

    ev = st.session_state.get("eval_individual")

    if ev:

        resultado = ev["resultado"]
        prob = ev["prob"]
        dictamen = resultado["Dictamen"].iloc[0]

        st.divider()

        st.subheader("Resultado de la evaluación")

        m1, m2, m3 = st.columns(3)

        m1.metric("Probabilidad de impago", f"{prob:.2%}")

        m2.metric(
            "Puntaje crediticio ilustrativo",
            f"{int(resultado['Puntaje crediticio ilustrativo'].iloc[0])}"
        )

        m3.metric("Umbral aplicado", f"{threshold:.2%}")

        if dictamen == "Bajo riesgo":
            st.success("Dictamen: Bajo riesgo")
        elif dictamen == "Revisión manual":
            st.warning("Dictamen: Revisión manual")
        else:
            st.error("Dictamen: Alto riesgo")

        st.caption(
            "El puntaje es una transformación ilustrativa "
            "de la probabilidad del modelo; no representa "
            "un puntaje crediticio oficial."
        )

        st.divider()

        st.subheader("Información del solicitante")

        # datos de la evaluacion guardada
        st.dataframe(
            traducir_dataframe(ev["datos"]).round(2),
            hide_index=True,
            **STRETCH
        )

        st.subheader("Trazabilidad de la evaluación")

        st.dataframe(
            traducir_dataframe(ev["registro"]),
            hide_index=True,
            **STRETCH
        )

       
         
        # ---------PESOS / CONTRIBUCIONES ------------

        st.divider()

        st.subheader("¿Qué influyó en este resultado?")

        if ev["contribuciones"] is None:

            st.warning(
                "No fue posible calcular el aporte individual de cada "
                f"variable ({ev['error_contribuciones']}). "
                "Se muestran los pesos generales del modelo."
            )

            if ev["coeficientes"] is not None:
                mostrar_coeficientes(ev["coeficientes"], ev["id"])

        else:

            por_variable, detalle, intercepto = ev["contribuciones"]

            principal = por_variable.loc[
                por_variable["Contribución"].abs().idxmax()
            ]

            verbo = (
                "aumenta" if principal["Contribución"] > 0 else "reduce"
            )

            st.info(
                f"💡 El factor con mayor peso en este caso fue "
                f"**{principal['Variable']}**, que {verbo} el riesgo "
                "de impago."
            )

            aumentan = por_variable[
                por_variable["Contribución"] > 0
            ].sort_values("Contribución", ascending=False).head(3)

            reducen = por_variable[
                por_variable["Contribución"] < 0
            ].sort_values("Contribución", ascending=True).head(3)

            f1, f2 = st.columns(2)

            with f1:
                st.markdown("**🔺 Factores que aumentan el riesgo**")
                if aumentan.empty:
                    st.caption("Ninguno destacable.")
                for _, fila in aumentan.iterrows():
                    st.write(
                        f"• {fila['Variable']} "
                        f"(+{fila['Contribución']:.2f})"
                    )

            with f2:
                st.markdown("**🔻 Factores que reducen el riesgo**")
                if reducen.empty:
                    st.caption("Ninguno destacable.")
                for _, fila in reducen.iterrows():
                    st.write(
                        f"• {fila['Variable']} "
                        f"({fila['Contribución']:.2f})"
                    )

            fig = px.bar(
                por_variable,
                x="Contribución",
                y="Variable",
                orientation="h",
                color="Efecto",
                color_discrete_map={
                    "Aumenta el riesgo": "#dc2626",
                    "Reduce el riesgo": "#16a34a"
                },
                template="plotly_white",
                title="Aporte de cada variable a la probabilidad de impago"
            )

            fig.update_traces(
                texttemplate="%{x:.2f}",
                textposition="outside",
                cliponaxis=False
            )

            fig.add_vline(x=0, line_dash="dash", line_color="gray")

            fig.update_layout(
                height=max(380, 42 * len(por_variable)),
                legend_title_text="",
                yaxis_title="",
                xaxis_title="Contribución (escala log-odds)"
            )

            st.plotly_chart(fig, key=f"fig_contrib_{ev['id']}", **STRETCH)

            st.caption(
                "Cada barra es coeficiente × valor transformado. Las "
                "positivas empujan hacia el impago y las negativas lo "
                f"reducen. Intercepto del modelo: {intercepto:+.3f}. "
                "Si el modelo está calibrado, la probabilidad final puede "
                "diferir ligeramente."
            )

            with st.expander("Ver detalle por variable transformada"):

                st.dataframe(
                    detalle.round(4),
                    hide_index=True,
                    **STRETCH
                )
        # -------- SIMULADOR WHAT-IF-----------

        st.divider()

        st.subheader("Simulador de escenarios")

        st.write(
            "Modifica el monto o la duración para observar "
            "cómo cambia la probabilidad estimada."
        )

        base = ev["datos"].iloc[0]

        w1, w2 = st.columns(2)

        # key por id para resetear inputs al cambiar de evaluacion
        with w1:

            nuevo_monto = st.number_input(
                "Nuevo monto del crédito",
                min_value=1.0,
                max_value=1000000.0,
                value=float(base["Credit amount"]),
                step=100.0,
                key=f"whatif_monto_{ev['id']}"
            )

        with w2:

            nueva_duracion = st.number_input(
                "Nueva duración (meses)",
                min_value=1,
                max_value=120,
                value=int(base["Duration"]),
                key=f"whatif_duracion_{ev['id']}"
            )

        if st.button(
            "Simular escenario",
            key=f"whatif_btn_{ev['id']}",
            **STRETCH
        ):

            try:

                escenario = ev["datos"].copy()
                escenario["Credit amount"] = nuevo_monto
                escenario["Duration"] = nueva_duracion
                escenario["Monthly payment"] = nuevo_monto / nueva_duracion

                prob_escenario = float(probability(model, escenario)[0])

                st.session_state["whatif"] = {
                    "id": ev["id"],
                    "prob": prob_escenario,
                    "dictamen": clasificar([prob_escenario], threshold)[0]
                }

            except Exception as error:
                st.error(f"No fue posible simular el escenario: {error}")

        sim = st.session_state.get("whatif")

        if sim and sim["id"] == ev["id"]:

            st.metric(
                "Nueva probabilidad de impago",
                f"{sim['prob']:.2%}",
                delta=f"{sim['prob'] - prob:+.2%}",
                delta_color="inverse"
            )

            st.write("Dictamen del escenario:", sim["dictamen"])

# ====== EVALUACIÓN MASIVA ===========

with tab2:

    st.subheader("Evaluación masiva de solicitantes")

    st.write(
        "Carga un archivo CSV o XLSX para evaluar "
        "varios solicitantes en una sola operación."
    )

    st.info(
        "Puedes utilizar los encabezados y categorías en español. "
        "También se aceptan los nombres originales en inglés. "
        "La ocupación puede ir como código (0 a 3) o con su etiqueta."
    )

    st.download_button(
        label="Descargar plantilla de ejemplo",
        data=crear_plantilla().to_csv(index=False, encoding="utf-8-sig"),
        file_name="plantilla_evaluacion_crediticia.csv",
        mime="text/csv"
    )

    archivo = st.file_uploader(
        "Seleccionar archivo CSV o XLSX",
        type=["csv", "xlsx"],
        key="archivo_masivo"
    )

    if archivo is not None:

        #  limpia resultados si cambia el archivo.
        firma = f"{archivo.name}-{archivo.size}"

        if st.session_state.get("masivo_firma") != firma:
            for clave in [
                "resultados_masivos",
                "registro_masivo",
                "probabilidades_masivas"
            ]:
                st.session_state.pop(clave, None)
            st.session_state["masivo_firma"] = firma

        try:

            df_cargado = leer_archivo(archivo)

            st.write(f"Registros encontrados: **{len(df_cargado)}**")

            st.subheader("Vista previa del archivo")

            st.dataframe(df_cargado.head(10), hide_index=True, **STRETCH)

            df_modelo = preparar_archivo_masivo(df_cargado)

            errores = validar_datos(df_modelo)

            if errores:

                st.error("El archivo tiene problemas que impiden evaluarlo:")

                for e in errores:
                    st.write(f"- {e}")

            elif st.button(
                "Evaluar todos los solicitantes",
                type="primary",
                **STRETCH
            ):

                probabilidades = probability(model, df_modelo)
                resultados = score(df_modelo, probabilidades)

                registro = registrar_evaluacion(
                    tipo_evaluacion="Masiva",
                    probabilidades=probabilidades,
                    dictamenes=resultados["Dictamen"].tolist(),
                    umbral_aplicado=threshold
                )

                st.session_state["resultados_masivos"] = resultados
                st.session_state["registro_masivo"] = registro
                st.session_state["probabilidades_masivas"] = probabilidades

        except Exception as error:
            st.error(f"No fue posible procesar el archivo: {error}")

    else:

        for clave in [
            "resultados_masivos",
            "registro_masivo",
            "probabilidades_masivas",
            "masivo_firma"
        ]:
            st.session_state.pop(clave, None)

    if "resultados_masivos" in st.session_state:

        resultados = st.session_state["resultados_masivos"]

        st.divider()

        st.subheader("Resultados de la evaluación masiva")

        total = len(resultados)
        bajo = int((resultados["Dictamen"] == "Bajo riesgo").sum())
        revision = int((resultados["Dictamen"] == "Revisión manual").sum())
        alto = int((resultados["Dictamen"] == "Alto riesgo").sum())

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Solicitantes evaluados", total)
        c2.metric("Bajo riesgo", bajo)
        c3.metric("Revisión manual", revision)
        c4.metric("Alto riesgo", alto)

        distribucion = pd.DataFrame({
            "Dictamen": ["Bajo riesgo", "Revisión manual", "Alto riesgo"],
            "Solicitantes": [bajo, revision, alto]
        })

        fig_distribucion = px.pie(
            distribucion,
            names="Dictamen",
            values="Solicitantes",
            title="Distribución de los dictámenes"
        )

        st.plotly_chart(fig_distribucion, **STRETCH)

        resultados_es = traducir_dataframe(resultados)

        st.subheader("Detalle de los resultados")

        st.dataframe(resultados_es, hide_index=True, **STRETCH)

        st.download_button(
            label="Descargar resultados en CSV",
            data=resultados_es.to_csv(index=False, encoding="utf-8-sig"),
            file_name="resultados_evaluacion_crediticia.csv",
            mime="text/csv"
        )

        st.caption(
            "La evaluación utiliza el umbral vigente almacenado "
            "en el artefacto del modelo."
        )

# ========= GOBIERNO Y MONITOREO ==========

with tab3:

    st.subheader("Gobierno y monitoreo del modelo")

    st.write(
        "Consulta la configuración vigente, analiza los costos "
        "de clasificación y simula el efecto de modificar "
        "el umbral de decisión."
    )

    st.warning(
        "Aviso sobre variables sensibles: el modelo usa Sexo y Edad como "
        "predictores. Esto es aceptable en un proyecto académico con el "
        "dataset German Credit, pero en decisiones crediticias reales puede "
        "estar restringido por la normativa de no discriminación y "
        "protección de datos."
    )

    # ------- UMBRAL VIGENTE Y SIMULACIÓN ------------

    st.divider()

    st.subheader("Análisis del umbral de decisión")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Umbral vigente", f"{threshold:.2%}")

    with col2:
        nuevo_umbral = st.slider(
            "Umbral propuesto para simulación",
            min_value=0.10,
            max_value=0.90,
            value=min(max(float(threshold), 0.10), 0.90),
            step=0.01
        )

    st.caption(
        "El umbral propuesto es únicamente una simulación. "
        "No modifica el modelo ni la política vigente."
    )

    if "resultados_masivos" in st.session_state:

        resultados = st.session_state["resultados_masivos"]
        probabilidades = st.session_state["probabilidades_masivas"]

        dictamen_actual = clasificar(probabilidades, threshold)
        dictamen_nuevo = clasificar(probabilidades, nuevo_umbral)

        binario_actual = clasificar_binario(probabilidades, threshold)
        binario_nuevo = clasificar_binario(probabilidades, nuevo_umbral)

        cambios_dictamen = np.array(dictamen_actual) != np.array(dictamen_nuevo)
        cambios_binarios = np.array(binario_actual) != np.array(binario_nuevo)

        total_cambios = int(cambios_dictamen.sum())
        total_iguales = len(probabilidades) - total_cambios

        st.divider()

        st.subheader("Comparación de dictámenes")

        a, b, c = st.columns(3)

        a.metric("Solicitantes evaluados", len(probabilidades))
        b.metric("Dictámenes que cambian", total_cambios)
        c.metric("Dictámenes que se mantienen", total_iguales)

        comparacion = resultados.copy()

        comparacion["Dictamen vigente"] = dictamen_actual
        comparacion["Dictamen propuesto"] = dictamen_nuevo
        comparacion["¿Cambia el dictamen?"] = np.where(cambios_dictamen, "Sí", "No")
        comparacion["Clasificación binaria vigente"] = binario_actual
        comparacion["Clasificación binaria propuesta"] = binario_nuevo
        comparacion["¿Cambia la clasificación binaria?"] = np.where(
            cambios_binarios, "Sí", "No"
        )

        comparacion_es = traducir_dataframe(comparacion)

        st.dataframe(comparacion_es, hide_index=True, **STRETCH)

        st.download_button(
            "Descargar comparación de umbrales",
            data=comparacion_es.to_csv(index=False, encoding="utf-8-sig"),
            file_name="comparacion_umbrales.csv",
            mime="text/csv"
        )

        st.info(
            "El dictamen de tres niveles utiliza tres bandas: "
            "bajo riesgo, revisión manual y alto riesgo. "
            "La clasificación binaria utiliza únicamente la regla "
            "de probabilidad mayor o igual al umbral para identificar "
            "un perfil de alto riesgo."
        )

    else:

        st.info(
            "Realiza primero una evaluación masiva para comparar "
            "los dictámenes de los mismos solicitantes "
            "con dos umbrales diferentes."
        )

    # ---------- MATRIZ DE COSTOS ---------

    st.divider()

    st.subheader("Análisis de costos de clasificación")

    st.write(
        "Define el costo relativo de los errores para "
        "estimar su impacto financiero."
    )

    col1, col2 = st.columns(2)

    with col1:

        costo_falso_negativo = st.number_input(
            "Costo de un falso negativo",
            min_value=0.0,
            value=1000.0,
            step=100.0
        )

        st.caption(
            "Un falso negativo ocurre cuando un cliente "
            "de alto riesgo se clasifica como buen perfil."
        )

    with col2:

        costo_falso_positivo = st.number_input(
            "Costo de un falso positivo",
            min_value=0.0,
            value=200.0,
            step=50.0
        )

        st.caption(
            "Un falso positivo ocurre cuando un cliente "
            "de buen perfil se clasifica como alto riesgo."
        )

    matriz_costos = pd.DataFrame(
        [
            ["Buen perfil crediticio", 0, costo_falso_positivo],
            ["Perfil de alto riesgo", costo_falso_negativo, 0]
        ],
        columns=[
            "Clase real",
            "Predicción: buen perfil",
            "Predicción: alto riesgo"
        ]
    )

    st.dataframe(matriz_costos, hide_index=True, **STRETCH)

    st.caption(
        "Los costos son supuestos introducidos para el análisis. "
        "No representan pérdidas financieras reales."
    )

    # --------- IMPORTANCIA GLOBAL DEL MODELO ---------

    st.divider()

    st.subheader("Importancia global de las variables")

    try:

        imp = importancia_global(model, pipeline_base)

        fig_importancia = px.bar(
            imp,
            x="Importancia",
            y="Variable",
            orientation="h",
            title="Suma de la magnitud de los coeficientes por variable"
        )

        st.plotly_chart(fig_importancia, **STRETCH)

        st.caption(
            "Se suman las magnitudes de los coeficientes de cada variable "
            "original (incluidas sus categorías). No implica causalidad "
            "y depende del escalado y la codificación."
        )

    except Exception as error:

        st.warning(f"No fue posible calcular la importancia global: {error}")
        
    
    # --------- HISTORIAL DE EVALUACIONES -----------

    st.divider()

    st.subheader("Historial de evaluaciones")

    historial = cargar_trazabilidad()

    if not historial.empty:

        historial_es = traducir_dataframe(historial)

        st.dataframe(historial_es, hide_index=True, **STRETCH)

        st.download_button(
            "Descargar historial de evaluaciones",
            data=historial_es.to_csv(index=False, encoding="utf-8-sig"),
            file_name="historial_evaluaciones.csv",
            mime="text/csv"
        )

    else:

        st.info("Todavía no existen evaluaciones registradas.")

   
    # -------- INFORMACIÓN DEL ARTEFACTO -------------

    st.divider()

    st.subheader("Información del artefacto")

    informacion = pd.DataFrame({
        "Propiedad": [
            "Nombre del modelo",
            "Versión del modelo",
            "Versión de política",
            "Umbral vigente",
            "Banda de revisión manual",
            "Identificador del artefacto",
            "Ruta del modelo"
        ],
        "Valor": [
            MODEL_NAME,
            MODEL_VERSION,
            POLICY_VERSION,
            f"{threshold:.4f}",
            f"{BANDA_REVISION:.0%} del umbral hasta el umbral",
            artifact_tag,
            "models/modelo_credit_risk.pkl"
        ]
    })

    st.dataframe(informacion, hide_index=True, **STRETCH)

    st.caption(
        "La versión del modelo y de la política mostradas "
        "son identificadores configurados en esta aplicación. "
        "No se generan automáticamente a partir del archivo PKL. "
        "En plataformas con disco efímero (p. ej. Streamlit Cloud) "
        "el historial se pierde al reiniciar; para producción usa "
        "una base de datos."
    )

# ========  PIE DE PÁGINA =========

st.divider()

st.caption(
    "NeuraTec | Analizador de Riesgo Crediticio | "
    "Sistema de apoyo a la evaluación crediticia"
)