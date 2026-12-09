"""Interfaz local de clasificación y resultados experimentales."""
import csv
import json
from pathlib import Path

import altair as alt
import streamlit as st
import torch

from entrenar_analista2 import ROOT, protocol_signature
from inferencia import LABELS, classify, load_model, open_image
from resultados import active_results

NAMES = dict(zip(LABELS, ("Cartón", "Vidrio", "Metal", "Papel", "Plástico", "Basura residual")))
MODELS = {"mobilenet_v3_large": "MobileNetV3-Large", "efficientnet_b0": "EfficientNet-B0",
          "resnet50": "ResNet-50"}
ADVICE = {
    "cardboard": "Separa el cartón seco y aplánalo. Consulta si tu centro acepta piezas enceradas o con grasa.",
    "glass": "Consulta si se reciben botellas y frascos de este tipo. El vidrio roto requiere manejo seguro.",
    "metal": "Separa el envase vacío y consulta qué metales recibe tu centro de acopio.",
    "paper": "Mantén el papel seco y separado. Consulta la aceptación de papel plastificado o sucio.",
    "plastic": "Revisa el tipo de resina y los envases aceptados por tu programa local.",
    "trash": "Consulta la disposición local. Separa pilas, electrónicos y otros residuos especiales.",
}


def records(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@st.cache_resource
def cached_model(folder, name):
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    return load_model(Path(folder) / "models" / f"{name}.pt", config, name, protocol_signature(ROOT))[:2]


def classify_tab(run, selection):
    if run is None:
        st.info("Importa los resultados de Colab para activar un modelo entrenado y clasificar imágenes.")
        return
    name = selection["selected_model"]
    st.caption(f"Modelo activo · {MODELS[name]}")
    left, right = st.columns([1, 1])
    with left:
        file = st.file_uploader("Imagen del residuo", type=["jpg", "jpeg", "png"],
                                help="Usa una foto con un residuo centrado y visible.")
        with st.expander("Ajustar umbral de probabilidad"):
            threshold = st.slider("Umbral de probabilidad baja", 0, 100, 60, format="%d %%")
        if file is None:
            return
        try:
            photo = open_image(file)
        except ValueError as error:
            st.error(str(error))
            return
        st.image(photo, caption="Imagen cargada", width=480)
    with right:
        try:
            model, transform = cached_model(str(run), name)
            scores = classify(photo, model, transform)
        except (ValueError, OSError, RuntimeError) as error:
            st.error(f"No se pudo clasificar la imagen: {error}")
            return
        result = max(scores, key=scores.get)
        st.metric(NAMES[result], f"{scores[result]:.1%}", help="Probabilidad estimada mediante Softmax.")
        if scores[result] < threshold / 100:
            st.warning("Probabilidad baja. Revisa la imagen o identifica el material manualmente.")
        bars = (alt.Chart(alt.Data(values=[{"Categoría": NAMES[label], "Probabilidad": scores[label]}
                                           for label in LABELS]))
                .mark_bar(color="#0F766E", cornerRadiusEnd=3)
                .encode(y=alt.Y("Categoría:N", sort=list(NAMES.values()), title=None),
                        x=alt.X("Probabilidad:Q", title="Probabilidad estimada",
                                scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                        tooltip=["Categoría:N", alt.Tooltip("Probabilidad:Q", format=".1%")])
                .properties(height=205))
        st.altair_chart(bars, width="stretch")
        st.markdown("**Orientación de separación**")
        st.write(ADVICE[result])
        st.caption("Softmax no está calibrado como certeza. La aceptación del residuo depende de las reglas locales.")


def project_tab(run, selection):
    st.subheader("Separación de residuos en origen")
    st.write("TrashNet AI explora la clasificación de residuos como apoyo a la separación en origen. "
             "Se vincula con las metas 11.6 y 12.5 de los ODS, sobre impacto ambiental urbano y reducción de residuos.")
    st.write("TrashNet contiene 2 521 imágenes utilizables en seis clases. "
             "Se usaron 1 765 para entrenamiento, 378 para validación y 378 para prueba.")
    stats = records(ROOT / "reports" / "class_stats.csv")
    st.bar_chart({"Categoría": [NAMES[row["label"]] for row in stats],
                  "Imágenes": [int(row["usable"]) for row in stats]},
                 x="Categoría", y="Imágenes", color="#0F766E")
    st.write("Arquitecturas estudiadas — MobileNetV3-Large, EfficientNet-B0 y ResNet-50.")
    st.subheader("Resultados experimentales")
    if run is None:
        st.info("La comparativa final aparecerá al importar los resultados de Colab.")
    else:
        st.metric("Modelo seleccionado con validación", MODELS[selection["selected_model"]])
        report = run / "reports"
        rows = records(report / "comparison.csv")
        for split, title in (("val", "Validación"), ("test", "Prueba reservada")):
            with st.expander(title, expanded=True):
                st.dataframe([{"Arquitectura": MODELS[r["model"]],
                               "Exactitud": f"{float(r[f'{split}_accuracy']):.2%}",
                               "Precisión macro": f"{float(r[f'{split}_precision_macro']):.4f}",
                               "Recall macro": f"{float(r[f'{split}_recall_macro']):.4f}",
                               "F1 macro": f"{float(r[f'{split}_f1_macro']):.4f}",
                               "Tiempo de entrenamiento (min)": round(float(r["train_seconds"])/60, 2)}
                              for r in rows], hide_index=True)
        if (report / "comparison.png").is_file():
            st.image(str(report / "comparison.png"), caption="Comparativa de validación y prueba", width=850)
        name = st.selectbox("Ver evidencias por arquitectura", list(MODELS), format_func=MODELS.get,
                            index=list(MODELS).index(selection["selected_model"]))
        for file, caption in (("curves.png", "Curvas de entrenamiento y validación"),
                              ("confusion_matrix_best.png", "Matriz de validación"),
                              ("test_matrix_normalizada.png", "Matriz normalizada de prueba"),
                              ("examples.png", "Ejemplos de aciertos y errores en prueba")):
            if (report / name / file).is_file():
                st.image(str(report / name / file), caption=caption)
    st.subheader("Limitaciones")
    st.write("El modelo clasifica una foto en una de seis categorías. Fondos, iluminación, mezclas de materiales "
             "y ángulos distintos pueden afectar el resultado. Una categoría predicha no determina la reciclabilidad.")


st.set_page_config(page_title="TrashNet AI", page_icon="♻️", layout="wide")
st.title("TrashNet AI")
st.caption("Clasificación de residuos a partir de una imagen")
run = None
selection = None
try:
    run = active_results()
    selection = json.loads((run / "selection.json").read_text(encoding="utf-8")) if run else None
except (ValueError, OSError) as error:
    run = None
    st.error(f"No se pudieron abrir los resultados activos: {error}")
inference_tab, info_tab = st.tabs(["Clasificar imagen", "Proyecto y resultados"])
with inference_tab:
    classify_tab(run, selection)
with info_tab:
    project_tab(run, selection)
