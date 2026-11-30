"""Evalúa las políticas de referencia y guarda el resultado.

Uso:
    python -m src.baselines --config configs/baselines.yaml
"""
import argparse

import numpy as np

from src.agentes.baselines import politica_aleatoria, politica_umbral
from src.evaluar import evaluar_politica
from src.utilidades import fijar_semillas, guardar_json, leer_config


def resumir(por_semilla):
    """Media entre semillas de las métricas de evaluación."""
    retornos = [m["retorno_medio"] for m in por_semilla]
    return {
        "retorno_medio": float(np.mean(retornos)),
        "desviacion_semillas": float(np.std(retornos)),
        "victorias": float(np.mean([m["victorias"] for m in por_semilla])),
        "empates": float(np.mean([m["empates"] for m in por_semilla])),
        "derrotas": float(np.mean([m["derrotas"] for m in por_semilla])),
        "por_semilla": por_semilla,
    }


def main():
    parser = argparse.ArgumentParser(description="Evalúa los baselines.")
    parser.add_argument("--config", default="configs/baselines.yaml")
    args = parser.parse_args()
    config = leer_config(args.config)

    resultados = {"umbral": config["umbral"]}
    for nombre in ("aleatoria", "umbral_17"):
        por_semilla = []
        for semilla in config["semillas"]:
            rng = fijar_semillas(semilla)
            if nombre == "aleatoria":
                politica = politica_aleatoria(rng)
            else:
                politica = politica_umbral(config["umbral"])
            por_semilla.append(evaluar_politica(politica, config["episodios_evaluacion"],
                                                config["semilla_evaluacion"] + semilla))
        resultados[nombre] = resumir(por_semilla)
        print(f"{nombre:10s} retorno medio = {resultados[nombre]['retorno_medio']:+.4f} "
              f"± {resultados[nombre]['desviacion_semillas']:.4f}")

    ruta = guardar_json(resultados, "baselines.json")
    print(f"Guardado en {ruta}")


if __name__ == "__main__":
    main()
