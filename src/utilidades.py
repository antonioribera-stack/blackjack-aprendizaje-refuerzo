"""Funciones auxiliares: configuración, semillas y ficheros de resultados."""
import json
import random
from pathlib import Path

import numpy as np
import yaml

RAIZ = Path(__file__).resolve().parent.parent
CARPETA_CONFIGS = RAIZ / "configs"
CARPETA_RESULTADOS = RAIZ / "resultados"
CARPETA_MODELOS = RAIZ / "modelos"
CARPETA_FIGURAS = RAIZ / "figuras"


def leer_config(ruta):
    with open(ruta, encoding="utf-8") as f:
        return yaml.safe_load(f)


def fijar_semillas(semilla):
    """Fija las semillas de random y NumPy y devuelve un generador propio.

    Los agentes sacan todos sus números aleatorios del generador devuelto
    (np.random.default_rng), así que cada ejecución es reproducible y no
    depende de lo que hayan hecho otras.
    """
    random.seed(semilla)
    np.random.seed(semilla)
    return np.random.default_rng(semilla)


def guardar_json(datos, nombre):
    CARPETA_RESULTADOS.mkdir(exist_ok=True)
    ruta = CARPETA_RESULTADOS / nombre
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(datos, f, indent=2, ensure_ascii=False)
    return ruta


def leer_json(nombre):
    with open(CARPETA_RESULTADOS / nombre, encoding="utf-8") as f:
        return json.load(f)


def media_movil(valores, ventana):
    """Media móvil simple; devuelve len(valores) - ventana + 1 puntos."""
    valores = np.asarray(valores, dtype=float)
    if ventana <= 1:
        return valores
    acumulado = np.cumsum(np.insert(valores, 0, 0.0))
    return (acumulado[ventana:] - acumulado[:-ventana]) / ventana
