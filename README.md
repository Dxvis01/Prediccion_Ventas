# Predicción de ganancias (Profit) con el dataset Superstore

Proyecto académico de analítica de datos y Machine Learning. A partir del dataset *Sample - Superstore* se explora la información, se limpia y se construyen dos modelos de regresión para predecir la ganancia (`Profit`) de una venta **antes de realizarla**.

**Autores:** Paula Quemba y Juan David - Ingeniería de Sistemas

## Objetivo

Identificar y justificar la variable objetivo, preparar los datos sin fuga de información y comparar un modelo base (Regresión Lineal) con un Random Forest, validando que el resultado sea estable y que sirva para ventas futuras.

## Variable objetivo

Se eligió `Profit` (regresión) por ser continua, tener sentido de negocio y relacionarse con otras variables de forma no trivial (correlación 0,48 con `Sales` y -0,22 con `Discount`). La justificación completa está en `cuadernillos/01_exploracion.ipynb`.

## Variables del modelo

`Sales`, `Quantity`, `Discount` y `Sub-Category`. Son condiciones del pedido que se conocen antes de la transacción. Se descartaron `Dias_Envio` (solo se conoce después del despacho), `Category` (redundante con `Sub-Category`) y las demás variables candidatas porque no mejoraban los resultados en validación cruzada (`cuadernillos/03_modelamiento/03_seleccion_variables.ipynb`).

## Estructura del repositorio

```
data/
├── raw/          # dataset original (no se modifica)
├── modificado/   # dataset limpio con las variables candidatas
├── train/        # datos de entrenamiento codificados
└── test/         # datos de prueba codificados
cuadernillos/
├── 01_exploracion.ipynb
├── 02_limpieza.ipynb
└── 03_modelamiento/
    ├── 01_modelamiento.ipynb           # Regresión Lineal y multicolinealidad
    ├── 02_modelamiento.ipynb           # Random Forest y comparación
    ├── 03_seleccion_variables.ipynb    # Evidencia experimental de las variables
    └── 04_validacion_y_ajuste.ipynb    # Validación cruzada, hiperparámetros, validación temporal, modelo final
src/
├── carga_datos.py
├── limpieza.py
├── transformacion.py
├── entrenamiento.py
└── evaluacion.py
despliegue/       # aplicación en Streamlit y modelo entrenado
docs/             # respuestas a la revisión y guía para la sustentación
```

## Cómo ejecutar

Se usó Python 3.12. Las versiones exactas de las librerías están en `requirements.txt`.

```bash
pip install -r requirements.txt
pip install jupyterlab
jupyter lab
```

Ejecutar los cuadernillos en orden: `01_exploracion`, `02_limpieza`, `03_modelamiento/01` a `04`. El cuadernillo 04 genera el modelo que usa la aplicación:

```bash
streamlit run despliegue/app.py
```

## Metodología

1. **Exploración:** dimensiones, tipos, nulos, duplicados, distribuciones, correlaciones, valores atípicos y evolución por año.
2. **Limpieza:** fechas, variables derivadas, columnas irrelevantes y One-Hot Encoding con `drop_first=True` (evita la multicolinealidad perfecta).
3. **Separación:** 80% train y 20% test con `random_state=42`, agrupando por `Order ID` para que un mismo pedido no quede en ambos conjuntos.
4. **Selección de variables:** experimentos con validación cruzada agrupada.
5. **Validación:** validación cruzada de 5 pliegues agrupada por pedido, búsqueda de hiperparámetros y validación temporal con ventana expansiva (2015, 2016 y 2017).
6. **Evaluación:** MAE (métrica principal), RMSE y R².

## Resultados

| Modelo | MAE (val. cruzada) | R² (val. cruzada) | MAE (temporal) | R² (temporal) | MAE (test) | R² (test) |
|---|---|---|---|---|---|---|
| Regresión Lineal | 59,79 ± 2,52 | 0,239 ± 0,188 | 61,09 | 0,307 | 59,75 | 0,445 |
| Random Forest | 19,41 ± 3,47 | 0,709 ± 0,162 | 20,97 | 0,741 | 16,10 | 0,911 |

El estimado del desempeño es el de la validación cruzada y la temporal, que coinciden (R² cercano a 0,7). El R² de 0,911 en test corresponde a una separación favorable y no debe tomarse como el resultado típico. El Random Forest supera a la regresión lineal en todas las validaciones.

## Limitaciones

- El R² varía bastante entre pliegues porque los errores se concentran en las ventas con ganancias o pérdidas extremas.
- El 38% de los registros de test tiene un producto, precio, cantidad y descuento ya visto en train (MAE de 3,98); en el resto el MAE es de 23,55. Parte del desempeño viene de reconocer productos que ya se vendieron.
- No se probaron productos nuevos reales ni años lejanos (solo hay datos de 2014 a 2017).
- Los hiperparámetros elegidos por la búsqueda coinciden con los valores por defecto de scikit-learn.
- Pendiente: reentrenar con todos los datos para un uso real y probar otros modelos (por ejemplo, boosting).

## Dataset

*Sample - Superstore*, dataset público de ventas de una tienda de EE. UU. (2014-2017).
