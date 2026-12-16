import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, GroupKFold

# Malla de hiperparámetros que se prueba con validación cruzada
MALLA_RANDOM_FOREST = {
    "n_estimators": [100],
    "max_depth": [8, None],
    "min_samples_leaf": [1, 3, 5, 10],
}


def entrenar_regresion_lineal(X_train, y_train):
    """Entrena el modelo base de regresión lineal."""
    modelo = LinearRegression()
    modelo.fit(X_train, y_train)
    return modelo


def crear_random_forest(**parametros):
    """Crea un Random Forest sin entrenar (valores por defecto de scikit-learn)."""
    return RandomForestRegressor(random_state=42, **parametros)


def entrenar_random_forest(X_train, y_train, **parametros):
    """Entrena un Random Forest con los parámetros indicados."""
    modelo = crear_random_forest(**parametros)
    modelo.fit(X_train, y_train)
    return modelo


def buscar_hiperparametros(X_train, y_train, grupos, malla=MALLA_RANDOM_FOREST):
    """Prueba la malla de parámetros con validación cruzada agrupada por pedido.

    Se elige la combinación con menor MAE, pero se guardan también RMSE y R².
    """
    busqueda = GridSearchCV(
        RandomForestRegressor(random_state=42),
        param_grid=malla,
        cv=GroupKFold(n_splits=5),
        scoring={
            "mae": "neg_mean_absolute_error",
            "rmse": "neg_root_mean_squared_error",
            "r2": "r2",
        },
        refit="mae",
    )
    busqueda.fit(X_train, y_train, groups=grupos)
    return busqueda


def guardar_modelo(modelo, ruta):
    """Guarda el modelo entrenado en disco."""
    joblib.dump(modelo, ruta, compress=3)
    print(f"Modelo guardado en {ruta}")


def cargar_modelo(ruta):
    """Carga un modelo guardado."""
    return joblib.load(ruta)
