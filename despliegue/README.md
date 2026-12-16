# Despliegue (Streamlit)

Aplicación web que carga el modelo entrenado y estima el `Profit` de una venta a partir de las condiciones del pedido: subcategoría, valor de la venta, cantidad y descuento.

## Contenido

- `app.py`: aplicación de Streamlit.
- `modelo/modelo_random_forest.joblib`: modelo final (se genera en `cuadernillos/03_modelamiento/04_validacion_y_ajuste.ipynb`).
- `modelo/columnas_modelo.json`: columnas que espera el modelo, en el mismo orden del entrenamiento.
- `modelo/parametros_modelo.json`: hiperparámetros elegidos con validación cruzada.

## Ejecutar

Desde la raíz del proyecto:

```bash
streamlit run despliegue/app.py
```

## Notas

- El modelo solo usa variables que se conocen antes de la transacción.
- Si cambias la versión de scikit-learn, el archivo `.joblib` puede no cargar; en ese caso vuelve a ejecutar el cuadernillo 04 para regenerarlo (las versiones usadas están en `requirements.txt`).

## Pendiente (mejoras futuras)

- Mostrar un rango de incertidumbre junto con la predicción.
- Reentrenar el modelo con todos los datos antes de un uso real.
