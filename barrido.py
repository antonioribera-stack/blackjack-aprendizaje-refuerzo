"""Barrido de hiperparámetros: prueba todas las combinaciones de α y de
fracción de exploración del config.yaml, para los dos métodos y con 5 semillas.

Uso:
    python barrido.py
"""
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from entrenar import AGENTES, entrenar, evaluar, leer_config


def una_ejecucion(metodo, alfa, fraccion, semilla, config):
    """Entrena una combinación con una semilla y devuelve su retorno final."""
    agente, _, _ = entrenar(metodo, alfa, fraccion, semilla, config)
    b = config["barrido"]
    r = evaluar(agente.mejor_accion, b["manos_evaluacion"], b["semilla_evaluacion"] + semilla)
    return {"metodo": metodo, "alfa": alfa, "fraccion_exploracion": fraccion,
            "semilla": semilla, "retorno_medio": r["retorno_medio"]}


def main():
    config = leer_config()
    b = config["barrido"]
    tareas = [(metodo, alfa, fraccion, semilla, config)
              for metodo in AGENTES
              for alfa in b["alfas"]
              for fraccion in b["fracciones_exploracion"]
              for semilla in b["semillas"]]
    print(f"{len(tareas)} entrenamientos de {config['manos_entrenamiento']} manos...")

    # Se reparten entre los núcleos del ordenador (dejando dos libres).
    with Pool(max(1, os.cpu_count() - 2)) as pool:
        ejecuciones = pool.starmap(una_ejecucion, tareas)

    # Media y desviación entre semillas de cada combinación.
    resumen = []
    for metodo in AGENTES:
        for alfa in b["alfas"]:
            for fraccion in b["fracciones_exploracion"]:
                retornos = [e["retorno_medio"] for e in ejecuciones
                            if (e["metodo"], e["alfa"], e["fraccion_exploracion"]) == (metodo, alfa, fraccion)]
                resumen.append({"metodo": metodo, "alfa": alfa, "fraccion_exploracion": fraccion,
                                "retorno_medio": float(np.mean(retornos)),
                                "desviacion": float(np.std(retornos))})

    # Criterio fijado de antemano: la combinación con mayor retorno medio.
    for metodo in AGENTES:
        mejor = max((r for r in resumen if r["metodo"] == metodo), key=lambda r: r["retorno_medio"])
        print(f"Mejor {metodo}: alfa = {mejor['alfa']}, fracción de exploración = "
              f"{mejor['fraccion_exploracion']} -> {mejor['retorno_medio']:+.4f}")

    Path("resultados").mkdir(exist_ok=True)
    with open("resultados/barrido.json", "w", encoding="utf-8") as f:
        json.dump({"resumen": resumen, "ejecuciones": ejecuciones}, f, indent=2)


if __name__ == "__main__":
    main()
