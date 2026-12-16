import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

from src.transformacion import construir_matriz


def calcular_metricas(y_real, y_predicho):
    """Devuelve MAE, RMSE y R² en un diccionario."""
    mae = float(mean_absolute_error(y_real, y_predicho))
    rmse = float(np.sqrt(mean_squared_error(y_real, y_predicho)))
    r2 = float(r2_score(y_real, y_predicho))
    return {"MAE": mae, "RMSE": rmse, "R2": r2}


def comparar_modelos(resultados):
    """Convierte un diccionario {nombre: metricas} en una tabla."""
    return pd.DataFrame(resultados).T.round(3)


def graficar_real_vs_predicho(y_real, y_predicho, titulo):
    """Dispersión de valores reales contra predichos."""
    plt.figure(figsize=(6, 5))
    plt.scatter(y_real, y_predicho, alpha=0.3)
    minimo = min(y_real.min(), y_predicho.min())
    maximo = max(y_real.max(), y_predicho.max())
    plt.plot([minimo, maximo], [minimo, maximo], color="red", linestyle="--")
    plt.xlabel("Profit real")
    plt.ylabel("Profit predicho")
    plt.title(titulo)
    plt.show()


def graficar_residuos(y_real, y_predicho, titulo):
    """Histograma de los errores (real - predicho)."""
    residuos = y_real - y_predicho
    plt.figure(figsize=(6, 4))
    plt.hist(residuos, bins=60)
    plt.xlabel("Error (real - predicho)")
    plt.ylabel("Frecuencia")
    plt.title(titulo)
    plt.show()


def validacion_cruzada_agrupada(crear_modelo, X, y, grupos, n_splits=5):
    """Validación cruzada que mantiene juntas las filas de un mismo pedido.

    crear_modelo es una función que devuelve un modelo nuevo sin entrenar.
    Devuelve una fila de métricas por cada pliegue.
    """
    filas = []
    separador = GroupKFold(n_splits=n_splits)
    for numero, (indices_entrenamiento, indices_validacion) in enumerate(separador.split(X, y, grupos), start=1):
        modelo = crear_modelo()
        modelo.fit(X.iloc[indices_entrenamiento], y.iloc[indices_entrenamiento])
        predicho = modelo.predict(X.iloc[indices_validacion])
        metricas = calcular_metricas(y.iloc[indices_validacion], predicho)
        metricas["Pliegue"] = numero
        filas.append(metricas)
    return pd.DataFrame(filas).set_index("Pliegue")


def resumir_validacion(resultados_pliegues):
    """Promedio y desviación estándar de cada métrica entre los pliegues."""
    resumen = {}
    for metrica in ["MAE", "RMSE", "R2"]:
        resumen[f"{metrica} promedio"] = resultados_pliegues[metrica].mean()
        resumen[f"{metrica} desv."] = resultados_pliegues[metrica].std()
    return resumen


def validacion_temporal(df, crear_modelo, columnas_numericas, columnas_categoricas, anios_prueba):
    """Entrena con los años anteriores y prueba en el año indicado."""
    X = construir_matriz(df, columnas_numericas, columnas_categoricas)
    y = df["Profit"]
    filas = []
    for anio in anios_prueba:
        es_entrenamiento = (df["Anio_Pedido"] < anio).values
        es_prueba = (df["Anio_Pedido"] == anio).values
        modelo = crear_modelo()
        modelo.fit(X[es_entrenamiento], y[es_entrenamiento])
        predicho = modelo.predict(X[es_prueba])
        metricas = calcular_metricas(y[es_prueba], predicho)
        referencia = np.abs(y[es_prueba] - y[es_entrenamiento].mean()).mean()
        filas.append({
            "Año de prueba": anio,
            "Registros train": int(es_entrenamiento.sum()),
            "Registros test": int(es_prueba.sum()),
            "MAE": metricas["MAE"],
            "RMSE": metricas["RMSE"],
            "R2": metricas["R2"],
            "MAE de referencia (promedio)": referencia,
        })
    return pd.DataFrame(filas).set_index("Año de prueba")


def calcular_vif(X):
    """Factor de inflación de la varianza de cada variable (requiere matriz de rango completo)."""
    estandarizada = (X - X.mean()) / X.std()
    inversa = np.linalg.inv(np.corrcoef(estandarizada.values.T))
    return pd.Series(np.diag(inversa), index=X.columns).sort_values(ascending=False)


def evaluar_variables(df, columnas_numericas, columnas_categoricas, crear_modelo):
    """Validación cruzada agrupada de un modelo con un conjunto de variables."""
    X = construir_matriz(df, columnas_numericas, columnas_categoricas)
    resultados = validacion_cruzada_agrupada(crear_modelo, X, df["Profit"], df["Order ID"])
    resumen = resumir_validacion(resultados)
    resumen["Columnas"] = X.shape[1]
    return resumen
