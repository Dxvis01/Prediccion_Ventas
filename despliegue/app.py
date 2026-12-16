import json
import sys
from pathlib import Path

import streamlit as st

# Permite importar la carpeta src desde despliegue/
RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
sys.path.append(str(RAIZ_PROYECTO))

from src.entrenamiento import cargar_modelo
from src.transformacion import preparar_entrada

CARPETA_MODELO = Path(__file__).resolve().parent / "modelo"

SUBCATEGORIAS = [
    "Accessories", "Appliances", "Art", "Binders", "Bookcases", "Chairs",
    "Copiers", "Envelopes", "Fasteners", "Furnishings", "Labels", "Machines",
    "Paper", "Phones", "Storage", "Supplies", "Tables",
]


@st.cache_resource
def cargar_modelo_entrenado():
    modelo = cargar_modelo(CARPETA_MODELO / "modelo_random_forest.joblib")
    with open(CARPETA_MODELO / "columnas_modelo.json", encoding="utf-8") as archivo:
        columnas = json.load(archivo)
    return modelo, columnas


st.title("Predicción de Profit - Superstore")
st.write(
    "Ingresa las condiciones de una venta **antes de realizarla** "
    "y el modelo (Random Forest) estima la ganancia."
)

modelo, columnas = cargar_modelo_entrenado()

sub_categoria = st.selectbox("Subcategoría del producto", SUBCATEGORIAS, index=SUBCATEGORIAS.index("Binders"))
ventas = st.number_input("Valor de la venta (Sales, en USD)", min_value=0.5, max_value=25000.0, value=100.0, step=10.0)
cantidad = st.number_input("Cantidad de unidades (Quantity)", min_value=1, max_value=14, value=2, step=1)
descuento = st.slider("Descuento (Discount)", min_value=0.0, max_value=0.8, value=0.0, step=0.1)

if st.button("Predecir Profit"):
    entrada = preparar_entrada(ventas, cantidad, descuento, sub_categoria, columnas)
    profit_estimado = modelo.predict(entrada)[0]
    st.metric("Profit estimado (USD)", f"{profit_estimado:,.2f}")
    if profit_estimado < 0:
        st.warning("El modelo estima una pérdida para esta venta.")
    else:
        st.success("El modelo estima una ganancia para esta venta.")

st.caption(
    "Es una estimación. En validación cruzada el error absoluto promedio fue de unos 19 USD por venta, "
    "y el error es mayor en ventas con ganancias o pérdidas extremas. "
    "El modelo reconoce mejor los productos y precios que ya vio en el entrenamiento."
)
