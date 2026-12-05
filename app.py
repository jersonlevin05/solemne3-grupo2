"""Interactive Streamlit dashboard for the Group 2 Bank Marketing project."""

from __future__ import annotations

from pathlib import Path
import io

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from pipeline import RAW_INPUTS, load_model, predict_record


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "muestra_grupo2.csv"
MODEL_PATH = ROOT / "model.json"
RESULTS_PATH = ROOT / "results.json"
EXAMPLE_PATH = ROOT / "data" / "ejemplo_nuevo_registro.csv"

st.set_page_config(page_title="Bank Marketing | Grupo 2", page_icon="📞", layout="wide")


@st.cache_data
def get_sample() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH, sep=";")


@st.cache_data
def get_results() -> dict:
    import json

    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


@st.cache_resource
def get_model() -> dict:
    return load_model(MODEL_PATH)


def format_pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def validate_uploaded_record(uploaded_file, sample: pd.DataFrame) -> pd.DataFrame:
    raw = uploaded_file.getvalue().decode("utf-8-sig", errors="replace")
    delimiter = ";" if raw.splitlines() and raw.splitlines()[0].count(";") > raw.splitlines()[0].count(",") else ","
    record = pd.read_csv(io.StringIO(raw), sep=delimiter)
    if len(record) != 1:
        raise ValueError("El archivo debe contener exactamente una fila de datos.")
    missing_columns = [column for column in RAW_INPUTS if column not in record.columns]
    if missing_columns:
        raise ValueError("Faltan campos obligatorios: " + ", ".join(missing_columns))
    record = record[RAW_INPUTS].copy()
    missing_values = [column for column in RAW_INPUTS if record[column].isna().any() or str(record[column].iloc[0]).strip() == ""]
    if missing_values:
        raise ValueError("Completa estos campos antes de continuar: " + ", ".join(missing_values))

    numeric = [
        "age",
        "pdays",
        "previous",
        "emp.var.rate",
        "cons.price.idx",
        "cons.conf.idx",
        "euribor3m",
        "nr.employed",
    ]
    for column in numeric:
        record[column] = pd.to_numeric(record[column], errors="coerce")
        if record[column].isna().any() or not record[column].map(lambda x: pd.notna(x) and abs(float(x)) < float("inf")).all():
            raise ValueError(f"El campo {column} debe contener un número válido.")
        low, high = float(sample[column].min()), float(sample[column].max())
        value = float(record[column].iloc[0])
        if value < low or value > high:
            raise ValueError(f"El valor de {column} debe estar entre {low:g} y {high:g}, según el conjunto usado.")
    for column in ["age", "pdays", "previous"]:
        if not float(record[column].iloc[0]).is_integer():
            raise ValueError(f"El campo {column} debe ser un número entero.")

    categorical = [column for column in RAW_INPUTS if column not in numeric]
    for column in categorical:
        value = str(record[column].iloc[0]).strip()
        allowed = set(sample[column].astype(str).unique())
        if value not in allowed:
            options = ", ".join(sorted(allowed))
            raise ValueError(f"El valor de {column} no aparece en las opciones del conjunto. Opciones: {options}.")
        record[column] = value
    return record


sample = get_sample()
results = get_results()
model = get_model()
metrics = results["selected_model"]

st.title("A quién priorizar en una campaña telefónica")
st.caption("Exploración de Bank Marketing para el grupo 2 · Datos UCI de campañas entre 2008 y 2010")
st.info(
    "El modelo estudia asociaciones históricas para ayudar a ordenar contactos. No demuestra que una llamada cause una contratación ni garantiza el resultado de una persona."
)

with st.sidebar:
    st.header("Explorar la muestra")
    age_min, age_max = st.slider(
        "Rango de edad",
        min_value=int(sample.age.min()),
        max_value=int(sample.age.max()),
        value=(int(sample.age.min()), int(sample.age.max())),
        step=1,
    )
    segment_options = {
        "Ocupación": "job",
        "Educación": "education",
        "Canal": "contact",
        "Mes": "month",
        "Resultado previo": "poutcome",
        "Estado civil": "marital",
    }
    selected_label = st.selectbox("Comparar por", list(segment_options))
    selected_segment = segment_options[selected_label]

filtered = sample.loc[sample.age.between(age_min, age_max)].copy()
if filtered.empty:
    st.warning("No hay registros en ese rango. Amplía el rango de edad para ver resultados.")
else:
    yes_rate = float(filtered.y.eq("yes").mean())
    positive_count = int(filtered.y.eq("yes").sum())
    st.subheader("Qué muestra el segmento seleccionado")
    col1, col2, col3 = st.columns(3)
    col1.metric("Registros", f"{len(filtered):,}")
    col2.metric("Contrataron", f"{positive_count:,}")
    col3.metric("Tasa histórica de contratación", format_pct(yes_rate))

    rates = (
        filtered.groupby(selected_segment, dropna=False)
        .agg(registros=("y", "size"), tasa=("y", lambda values: values.eq("yes").mean()))
        .reset_index()
        .sort_values("tasa", ascending=False)
    )
    rates["tasa_pct"] = rates["tasa"] * 100
    rates["etiqueta"] = rates.apply(lambda row: f"{row['tasa_pct']:.1f}% · n={int(row['registros']):,}", axis=1)
    fig = px.bar(
        rates,
        x=selected_segment,
        y="tasa_pct",
        color="tasa_pct",
        color_continuous_scale=["#F2A93B", "#16A394"],
        text="etiqueta",
        labels={selected_segment: selected_label, "tasa_pct": "Contratación histórica (%)"},
        title=f"Contratación histórica por {selected_label.lower()}",
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(
        showlegend=False,
        coloraxis_showscale=False,
        xaxis_title=selected_label,
        yaxis_title="Contrataron (%)",
        yaxis_range=[0, min(100, max(10, float(rates.tasa_pct.max()) * 1.22))],
        margin=dict(l=30, r=30, t=65, b=30),
    )
    st.plotly_chart(fig, use_container_width=True)

    age_chart = (
        filtered.assign(tramo_edad=pd.cut(filtered.age, [0, 25, 40, 60, 120], labels=["17–25", "26–40", "41–60", "61+"]))
        .groupby("tramo_edad", observed=False)
        .agg(registros=("y", "size"), tasa=("y", lambda values: values.eq("yes").mean()))
        .reset_index()
    )
    age_chart["tasa_pct"] = age_chart.tasa * 100
    fig_age = px.line(
        age_chart,
        x="tramo_edad",
        y="tasa_pct",
        markers=True,
        labels={"tramo_edad": "Tramo de edad", "tasa_pct": "Contratación histórica (%)"},
        title="Tasa histórica dentro del rango elegido",
    )
    fig_age.update_traces(line_color="#163A4A", marker_color="#16A394")
    fig_age.update_layout(margin=dict(l=30, r=30, t=65, b=30), yaxis_title="Contrataron (%)")
    st.plotly_chart(fig_age, use_container_width=True)

st.divider()
st.subheader("Cómo se comporta el modelo en la prueba reservada")
chosen_label = "Logística + 3 variables" if model["include_ai_features"] else "Logística base"
st.write(f"Modelo elegido por validación: **{chosen_label}**. No hay grupos de predictores idénticos compartidos entre desarrollo y prueba.")
st.caption("Comparación con el mismo conjunto de prueba. La línea base siempre predice ‘no’ y por eso no encuentra interesados.")
metric_cols = st.columns(4)
metric_cols[0].metric("Recall de ‘sí’", format_pct(metrics["recall_yes"]))
metric_cols[1].metric("Precisión de ‘sí’", format_pct(metrics["precision_yes"]))
metric_cols[2].metric("F1 de ‘sí’", format_pct(metrics["f1_yes"]))
metric_cols[3].metric("Exactitud total", format_pct(metrics["accuracy"]))

comparison = pd.DataFrame(
    [
        {"Modelo": "Mayoría", "Recall de ‘sí’": results["baseline"]["recall_yes"] * 100, "F1 de ‘sí’": results["baseline"]["f1_yes"] * 100},
        {"Modelo": "Logística base", "Recall de ‘sí’": results["base_model"]["recall_yes"] * 100, "F1 de ‘sí’": results["base_model"]["f1_yes"] * 100},
        {"Modelo": "Logística + 3 variables", "Recall de ‘sí’": results["engineered_model"]["recall_yes"] * 100, "F1 de ‘sí’": results["engineered_model"]["f1_yes"] * 100},
    ]
)
fig_metrics = px.bar(
    comparison.melt(id_vars="Modelo", var_name="Métrica", value_name="Porcentaje"),
    x="Modelo",
    y="Porcentaje",
    color="Métrica",
    barmode="group",
    color_discrete_sequence=["#16A394", "#F2A93B"],
    labels={"Porcentaje": "Resultado (%)"},
    title="La línea base no detecta la clase ‘sí’",
)
fig_metrics.update_layout(yaxis_range=[0, 100], margin=dict(l=30, r=30, t=65, b=30))
st.plotly_chart(fig_metrics, use_container_width=True)

matrix = [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]]
fig_cm = go.Figure(
    data=go.Heatmap(
        z=matrix,
        x=["Predijo no", "Predijo sí"],
        y=["Real no", "Real sí"],
        colorscale=[[0, "#D5F1EB"], [1, "#163A4A"]],
        showscale=False,
        text=[[f"{v:,}" for v in row] for row in matrix],
        texttemplate="%{text}",
        hovertemplate="%{y} · %{x}: %{z:,}<extra></extra>",
    )
)
fig_cm.update_layout(title="Matriz de confusión", xaxis_title="Predicción", yaxis_title="Resultado real", margin=dict(l=30, r=30, t=65, b=30))
st.plotly_chart(fig_cm, use_container_width=True)
st.caption(
    f"Criterio acordado: detectar al menos 70% de quienes contratan. Resultado: {format_pct(metrics['recall_yes'])}. "
    f"El umbral del puntaje se fijó con validación ({metrics['threshold']:.2f}); la prueba quedó reservada."
)

st.caption("Precisión baja: muchos registros priorizados no contrataron. Se requiere validar con datos recientes y medir costos; no excluir clientes automáticamente.")
st.divider()
st.subheader("Probar un registro nuevo")
st.write("Descarga el archivo de ejemplo, reemplaza sus valores y súbelo. Debe contener una sola fila y los campos completos.")
st.download_button(
    "Descargar plantilla CSV",
    data=EXAMPLE_PATH.read_bytes(),
    file_name="ejemplo_nuevo_registro.csv",
    mime="text/csv",
)
uploaded = st.file_uploader("Cargar un registro CSV", type=["csv"])
if uploaded is not None:
    try:
        record = validate_uploaded_record(uploaded, sample)
        prediction = predict_record(record, model)
        if prediction["class"] == "yes":
            st.success("El modelo lo marca como interesado para priorizar en una revisión de campaña.")
        else:
            st.info("El modelo no lo marca como interesado por encima del umbral actual.")
        st.write(
            f"Puntaje del modelo: {prediction['score_yes']:.3f}; umbral de decisión: {prediction['threshold']:.2f}. "
            "El puntaje no es una probabilidad calibrada."
        )
    except (ValueError, UnicodeDecodeError, pd.errors.ParserError) as exc:
        st.error(f"No se pudo procesar el registro: {exc}")
        st.caption("Corrige el archivo usando la plantilla descargable; el dashboard continúa disponible.")

st.divider()
st.caption(
    "Fuente: Moro, Cortez y Rita, Bank Marketing, UCI Machine Learning Repository. "
    "Los datos corresponden a campañas históricas de Portugal (2008–2010); no representan automáticamente campañas actuales."
)
