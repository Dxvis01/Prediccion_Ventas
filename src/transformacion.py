import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# Variables del modelo final. La justificación está en
# cuadernillos/03_modelamiento/03_seleccion_variables.ipynb
COLUMNAS_NUMERICAS_MODELO = ["Sales", "Quantity", "Discount"]
COLUMNAS_CATEGORICAS_MODELO = ["Sub-Category"]

# Columnas que se guardan en train/test pero no entran al modelo
COLUMNAS_META = ["Order ID", "Order Date"]


def crear_variables_derivadas(df):
    """Crea variables candidatas a partir de las fechas y de Sales.

    No se usa Profit para crear variables, para evitar fuga de datos.
    """
    df = df.copy()
    df["Anio_Pedido"] = df["Order Date"].dt.year
    df["Mes_Pedido"] = df["Order Date"].dt.month
    df["Dia_Semana_Pedido"] = df["Order Date"].dt.dayofweek
    df["Dias_Envio"] = (df["Ship Date"] - df["Order Date"]).dt.days
    df["Sales_Log"] = np.log1p(df["Sales"])
    return df


def separar_train_test(df, columna_grupo="Order ID", tamanio_test=0.2, semilla=42):
    """Separa en train y test sin mezclar filas de un mismo pedido."""
    separador = GroupShuffleSplit(n_splits=1, test_size=tamanio_test, random_state=semilla)
    indices_train, indices_test = next(separador.split(df, groups=df[columna_grupo]))
    return df.iloc[indices_train].copy(), df.iloc[indices_test].copy()


def codificar_categoricas(train, test, columnas_categoricas):
    """One-Hot Encoding eliminando una categoría por variable (drop_first).

    Eliminar una categoría evita la multicolinealidad perfecta (trampa de las
    variables ficticias). Las columnas se definen con train y test se ajusta
    a ellas, así no se usa información de test.
    """
    train_cod = pd.get_dummies(train, columns=columnas_categoricas, dtype=int, drop_first=True)
    test_cod = pd.get_dummies(test, columns=columnas_categoricas, dtype=int, drop_first=True)
    test_cod = test_cod.reindex(columns=train_cod.columns, fill_value=0)
    return train_cod, test_cod


def construir_matriz(df, columnas_numericas, columnas_categoricas):
    """Arma la matriz de variables predictoras (para los experimentos de validación)."""
    columnas = columnas_numericas + columnas_categoricas
    return pd.get_dummies(df[columnas], columns=columnas_categoricas, dtype=int, drop_first=True)


def separar_x_y(df, columna_objetivo="Profit"):
    """Separa las variables predictoras (X) de la variable objetivo (y).

    Las columnas meta (Order ID y Order Date) no entran al modelo.
    """
    columnas_a_quitar = [columna_objetivo] + [c for c in COLUMNAS_META if c in df.columns]
    X = df.drop(columns=columnas_a_quitar)
    y = df[columna_objetivo]
    return X, y


def preparar_entrada(sales, quantity, discount, sub_categoria, columnas_modelo):
    """Convierte los datos de una venta en una fila con las columnas del modelo.

    La categoría eliminada en el entrenamiento (la primera en orden alfabético)
    queda con todos sus indicadores en 0.
    """
    fila = pd.DataFrame(0.0, index=[0], columns=columnas_modelo)
    fila.loc[0, "Sales"] = sales
    fila.loc[0, "Quantity"] = quantity
    fila.loc[0, "Discount"] = discount
    columna_categoria = f"Sub-Category_{sub_categoria}"
    if columna_categoria in fila.columns:
        fila.loc[0, columna_categoria] = 1
    return fila
