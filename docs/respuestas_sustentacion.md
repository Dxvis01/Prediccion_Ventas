# Respuestas a la revisión del profesor y guía para la sustentación

Este documento resume qué hicimos con cada observación, dónde se puede ver la evidencia en el repositorio y cómo respondemos las dos preguntas.

## 1. Qué cambió con cada observación

| Observación del profesor | Qué hicimos | Dónde está |
|---|---|---|
| Posible fuga de información con `Dias_Envio` | La eliminamos del modelo. Los días de envío solo se conocen después de despachar el pedido. Además probamos que no mejora los resultados. | `02_limpieza` (sección 7) y `03_seleccion_variables` |
| Multicolinealidad perfecta por el One-Hot Encoding | Usamos `drop_first=True` y quitamos `Category` (repetía la información de `Sub-Category`). Comprobamos el rango de la matriz y el VIF. | `01_modelamiento` (sección 2) |
| Falta de validación cruzada | Validación cruzada de 5 pliegues agrupada por pedido (`GroupKFold`), con promedio y desviación de cada métrica. | `04_validacion_y_ajuste` (sección 2) |
| Hiperparámetros sin justificación | Búsqueda en malla con validación cruzada agrupada. | `04_validacion_y_ajuste` (sección 3) |
| Falta de validación temporal | Entrenamiento con años anteriores y prueba en 2015, 2016 y 2017 (ventana expansiva). | `04_validacion_y_ajuste` (sección 5) |
| Falta de evidencia para eliminar variables | Experimento que agrega o quita cada variable y compara con validación cruzada. | `03_seleccion_variables` |
| Despliegue incompleto | La aplicación ahora tiene formulario y predicción. | `despliegue/app.py` |
| `requirements.txt` sin versiones | Se fijaron las versiones exactas y se indica la versión de Python. | `requirements.txt` |

## 2. Respuesta a la pregunta 1

**Pregunta:** el R² del Random Forest fluctúa entre 0,50 y 0,81 según la partición. ¿Qué procedimiento estadístico implementarían para una evaluación más robusta?

**Respuesta:** Implementamos validación cruzada de 5 pliegues, agrupando por `Order ID` para que las filas de un mismo pedido no queden en pliegues distintos. Así cada registro se usa una vez para evaluar, y reportamos el promedio y la desviación estándar de cada métrica en lugar de un único resultado. El Random Forest quedó con un R² de 0,709 ± 0,162 y un MAE de 19,41 ± 3,47; la regresión lineal con un R² de 0,239 ± 0,188 y un MAE de 59,79 ± 2,52. Además hicimos una validación temporal (entrenar con el pasado y probar en el año siguiente), que dio un R² promedio de 0,741, coherente con la validación cruzada.

Entendimos que la fluctuación venía de pocos registros con ganancias o pérdidas extremas, que cambian mucho el R² y el RMSE según el conjunto en el que caigan. Por eso usamos el MAE como métrica principal (es menos sensible a esos extremos) y reportamos el R² siempre con su desviación. El Random Forest fue mejor que la regresión lineal en los 5 pliegues y en los 3 años de la validación temporal, no solo en el promedio.

## 3. Respuesta a la pregunta 2

**Pregunta:** si el propósito es anticipar la ganancia antes de la transacción, ¿cómo justifican incluir `Dias_Envio`?

**Respuesta:** No se justifica, por eso la sacamos del modelo en esta versión. Tiene razón el profesor: los días de envío se conocen después de despachar el pedido, así que usarla para anticipar la ganancia sería fuga de información. Además lo comprobamos con datos: al agregarla, el MAE del Random Forest pasó de 19,47 a 20,13 y el R² bajó de 0,718 a 0,704 (con 50 árboles, en el cuadernillo de selección de variables), es decir, no aportaba nada. El modelo final usa solo `Sales`, `Quantity`, `Discount` y `Sub-Category`, que se conocen al momento de hacer el pedido.

## 4. Resultados finales para citar

| Modelo | MAE (val. cruzada) | R² (val. cruzada) | R² (temporal, promedio) | R² (test) |
|---|---|---|---|---|
| Regresión Lineal | 59,79 ± 2,52 | 0,239 ± 0,188 | 0,307 | 0,445 |
| Random Forest | 19,41 ± 3,47 | 0,709 ± 0,162 | 0,741 | 0,911 |

Cuidado al presentar el R² de test (0,911): es más alto que el de la validación cruzada porque ese conjunto de prueba resultó favorable. El desempeño que esperamos es el de la validación cruzada y la temporal (R² cercano a 0,7 y MAE cercano a 20 USD por venta).

## 5. Lo que no podemos afirmar

- Que el modelo funcione con productos nuevos. El 38,1% de los registros de test tiene un producto con el mismo precio, cantidad y descuento ya visto en train y ahí el error es muy bajo (MAE de 3,98). En el resto el MAE es de 23,55, que sigue siendo mucho mejor que el de la regresión lineal, pero no probamos productos realmente nuevos.
- Que funcione en años lejanos: solo hay datos de 2014 a 2017.
- Que los hiperparámetros sean una mejora: la búsqueda confirmó que los valores por defecto de scikit-learn ya eran los mejores de la malla.

## 6. Otras preguntas que pueden hacer

**¿Por qué el MAE como métrica principal?** Porque el RMSE y el R² están dominados por unos pocos registros extremos y cambian mucho entre pliegues. El MAE dice el error típico en dólares por venta y es más estable.

**¿Hojas de un solo registro no es sobreajuste?** Es la pregunta correcta. El Random Forest con hojas de 1 registro obtuvo el mejor resultado en la validación cruzada agrupada por pedido, y con esos parámetros el modelo se sostuvo en la validación temporal, que prueba con años que no vio al entrenar. Lo que pasa es que el catálogo se repite: el mismo producto aparece en pedidos distintos con el mismo margen, y el modelo lo reconoce. Con hojas más grandes el error sube de forma clara (con 10 registros por hoja el MAE pasa de 19,41 a 26,85).

**¿Por qué no eliminaron los valores extremos de `Profit`?** Son ventas reales y justamente los casos que más importan al negocio. Quitarlos haría que el modelo se vea mejor, pero no sería honesto con el problema. Lo que hicimos fue reportar las métricas con su variabilidad.

**¿Por qué dejaron `Quantity` si no mejora?** Es una decisión de criterio: se conoce antes de la transacción, tiene sentido de negocio y el experimento muestra que quitarla no cambia el resultado de forma clara. Quitarla también sería válido.

**¿Por qué no usaron `State` o `Region`?** Probamos agregar cada una con validación cruzada y no mejoraron (`State` agregaba 47 columnas y empeoraba un poco el resultado).

**¿Por qué Random Forest y no otro modelo?** Porque la exploración mostró una relación no lineal entre descuento y ganancia, y la regresión lineal no la captura. Un siguiente paso sería probar Gradient Boosting, pero no lo evaluamos en este trabajo.

**¿Qué falta para un uso real?** Reentrenar el modelo con todos los datos, monitorear su error en el tiempo y mostrar un rango de incertidumbre en la aplicación.
