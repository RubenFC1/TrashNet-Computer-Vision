"""Interfaz local de clasificación y resultados experimentales."""
import csv
import json
from pathlib import Path
from pickle import UnpicklingError

import altair as alt
import streamlit as st

from entrenar_analista2 import ROOT
from inferencia import LABELS, classify, load_delivery, open_image
from resultados import REPORT_V2, active_results, active_v2

NAMES = dict(zip(LABELS, ("Cartón", "Vidrio", "Metal", "Papel", "Plástico", "Basura residual")))
MODELS = {"mobilenet_v3_large": "MobileNetV3-Large", "efficientnet_b0": "EfficientNet-B0",
          "resnet50": "ResNet-50"}
THRESHOLD = .60
FINAL_V1 = ROOT / "reports" / "final"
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
def cached_model(folder, version):
    return load_delivery(Path(folder), version)


def classify_tab(deliveries):
    st.write("Fotografía **un solo residuo**. Céntralo, procura que ocupe buena parte de la imagen "
             "y usa buena iluminación y un fondo sencillo.")
    st.warning("El clasificador puede fallar con basura residual, escenas complejas y objetos fuera de las seis "
               "clases. Una probabilidad elevada no garantiza una clasificación correcta. "
               "El aviso se activa por debajo del 60 % y el sistema siempre propone una de sus seis clases.")
    if not deliveries:
        st.info("Importa los resultados de Colab V2 para activar MobileNetV3-Large.")
        return
    labels = {version: f"{MODELS[name]} {version} · " + ("definitivo" if version == "V2" else "respaldo")
              for version, (_, name) in deliveries.items()}
    version = st.selectbox("Modelo para esta sesión", list(deliveries), format_func=labels.get)
    run, _ = deliveries[version]
    if "V2" not in deliveries:
        st.info("Está disponible el respaldo V1. Importa el ZIP V2 para usar el modelo definitivo.")
    left, right = st.columns([1, 1])
    with left:
        file = st.file_uploader("Imagen del residuo", type=["jpg", "jpeg", "png"],
                                help="Usa una foto con un residuo centrado y visible.")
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
            _, model, transform = cached_model(str(run), version)
            scores = classify(photo, model, transform)
        except (ValueError, OSError, RuntimeError, KeyError, EOFError, UnpicklingError) as error:
            st.error(f"No se pudo clasificar la imagen: {error}")
            return
        result = max(scores, key=scores.get)
        st.metric(NAMES[result], f"{scores[result]:.1%}", help="Probabilidad estimada mediante Softmax.")
        if scores[result] < THRESHOLD:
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


def percentage(value):
    return f"{100 * float(value):.2f} %".replace(".", ",")


def project_tab():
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
    st.metric("Modelo definitivo", "MobileNetV3-Large V2")
    st.write("Se fijó en la época 8 por el mayor F1 macro de validación entre las tres arquitecturas V2 "
             "(92,37 %). En la evaluación externa reservada, ya fijado, acertó 34 de 60 fotos, "
             "frente a 27 de 60 de ResNet-50 V1. Ambos acertaron 0 de 10 en basura residual.")
    validation, historical, external = st.tabs(["Validación V1 y V2", "Prueba histórica de TrashNet", "Evaluaciones externas"])
    v1 = records(FINAL_V1 / "comparison.csv")
    v2 = records(REPORT_V2 / "validacion_colab/comparativa.csv")
    with validation:
        st.dataframe(
            [{"Experimento": "V1", "Arquitectura": MODELS[r["model"]], "Mejor época": int(r["best_epoch"]),
              "Exactitud": percentage(r["val_accuracy"]), "F1 macro": percentage(r["val_f1_macro"])} for r in v1] +
            [{"Experimento": "V2", "Arquitectura": MODELS[r["model"]], "Mejor época": int(r["best_epoch"]),
              "Exactitud": percentage(r["accuracy"]), "F1 macro": percentage(r["f1_macro"])} for r in v2],
            hide_index=True)
        version = st.selectbox("Experimento de las curvas", ["V2", "V1"])
        name = st.selectbox("Arquitectura", list(MODELS), format_func=MODELS.get)
        folder = REPORT_V2 / "validacion_colab" if version == "V2" else FINAL_V1
        st.image(str(folder / name / "curves.png"), caption=f"Curvas de entrenamiento y validación · {version}")
    with historical:
        st.write("Prueba histórica de TrashNet, 378 fotos, evaluada únicamente con modelos V1.")
        st.dataframe([{"Arquitectura V1": MODELS[r["model"]], "Exactitud": percentage(r["test_accuracy"]),
                       "F1 macro": percentage(r["test_f1_macro"])} for r in v1], hide_index=True)
        st.image(str(FINAL_V1 / "resnet50/test_matrix_normalizada.png"), caption="Matriz de prueba · ResNet-50 V1")
    with external:
        diagnostic, reserved = st.tabs(["Muestras 1 y 2 · diagnóstico", "Muestra 3 · reservada"])
        with diagnostic:
            st.write("Muestra 1 · 36 fotos de clases conocidas. En 6 fotos fuera de alcance, ResNet-50 V1 "
                     "avisó en 4. Asignó más de 97 % a una etiqueta en dos casos sin aviso.")
            st.write("Muestra 2 · 60 fotos de residuos individuales. Las tres redes V2 mejoraron en ambas "
                     "muestras de diagnóstico. En la muestra 2, todas las combinaciones acertaron 0 de 10 en basura residual.")
            st.dataframe([{"Muestra": "1" if r["sample"] == "externa_1" else "2",
                           "Arquitectura": MODELS[r["model"]], "Exactitud V1": percentage(r["accuracy_original"]),
                           "Exactitud V2": percentage(r["accuracy_v2"]), "F1 macro V1": percentage(r["f1_macro_original"]),
                           "F1 macro V2": percentage(r["f1_macro_v2"])}
                          for r in records(REPORT_V2 / "diagnostico/cambios.csv")], hide_index=True)
            st.image(str(REPORT_V2 / "diagnostico/comparativa.png"), caption="Comparación V1 y V2 sobre las mismas fotos")
        with reserved:
            st.write("Los dos checkpoints se fijaron antes de evaluar las 60 fotos. Cambiaron tanto la "
                     "arquitectura como el protocolo, por lo que la diferencia no aísla el efecto de los aumentos.")
            st.dataframe([{"Modelo": MODELS[r["model"]] + (" V2" if r["version"] == "candidato_v2" else " V1"),
                           "Aciertos": f"{r['correct']}/{r['n']}", "Exactitud": percentage(r["accuracy"]),
                           "F1 macro": percentage(r["f1_macro"])}
                          for r in records(REPORT_V2 / "reservada/comparativa.csv")], hide_index=True)
            st.image(str(REPORT_V2 / "reservada/comparativa.png"), caption="Exactitud, F1 macro y recall por clase")
            with st.expander("Matrices de confusión de la muestra reservada"):
                for file, caption in (("confusion_candidato_v2.png", "MobileNetV3-Large V2"),
                                      ("confusion_referencia_v1.png", "ResNet-50 V1")):
                    st.image(str(REPORT_V2 / "reservada" / file), caption=caption)


st.set_page_config(page_title="TrashNet AI", page_icon="♻️", layout="wide")
st.title("TrashNet AI")
st.caption("Clasificación de residuos a partir de una imagen")
deliveries = {}
for version, get_active in (("V2", active_v2), ("V1", active_results)):
    try:
        run = get_active()
        if run:
            selection = json.loads((run / "selection.json").read_text(encoding="utf-8"))
            deliveries[version] = run, selection["selected_model"]
    except (ValueError, OSError, KeyError) as error:
        st.error(f"No se pudo abrir la entrega {version}: {error}")
inference_tab, info_tab = st.tabs(["Clasificar imagen", "Proyecto y resultados"])
with inference_tab:
    classify_tab(deliveries)
with info_tab:
    project_tab()
