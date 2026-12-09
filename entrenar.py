"""Entrenamiento y evaluación de los agentes.

Uso:
    python entrenar.py --prueba q_learning     una semilla, mostrando el progreso
    python entrenar.py                         experimento final (5 semillas por método)
"""
import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import gymnasium as gym
import numpy as np
import yaml

from agentes import (AgenteExpectedSarsa, AgenteMonteCarlo, AgenteQLearning,
                     politica_aleatoria, politica_plantarse_con)

AGENTES = {"monte_carlo": AgenteMonteCarlo, "q_learning": AgenteQLearning,
           "expected_sarsa": AgenteExpectedSarsa}


def leer_config():
    with open("config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def crear_entorno(semilla):
    """Blackjack-v1 con las reglas de Sutton y Barto. La semilla se fija una vez:
    a partir de ahí, la serie de manos que sale es siempre la misma."""
    entorno = gym.make("Blackjack-v1", sab=True)
    entorno.reset(seed=semilla)
    return entorno


def evaluar(politica, n_manos, semilla):
    """Juega n_manos con una política (sin aprender) en un entorno aparte y
    devuelve el retorno medio por mano y el % de victorias, empates y derrotas."""
    entorno = crear_entorno(semilla)
    resultados = []
    for _ in range(n_manos):
        estado, _ = entorno.reset()
        terminado = truncado = False
        while not (terminado or truncado):
            estado, recompensa, terminado, truncado, _ = entorno.step(politica(estado))
        resultados.append(recompensa)      # la recompensa solo llega al final
    resultados = np.array(resultados)
    return {
        "retorno_medio": float(resultados.mean()),
        "victorias": float(np.mean(resultados == 1) * 100),
        "empates": float(np.mean(resultados == 0) * 100),
        "derrotas": float(np.mean(resultados == -1) * 100),
    }


def entrenar(metodo, alfa, fraccion_exploracion, semilla, config,
             evaluar_cada=None, mostrar_cada=None):
    """Entrena un agente durante config["manos_entrenamiento"] manos.

    - ε baja en línea recta desde epsilon_inicial hasta epsilon_final durante la
      fracción fraccion_exploracion del entrenamiento, y después se queda fijo.
    - Si se pide evaluar_cada, cada esas manos se evalúa la política sin explorar:
      son los puntos de la curva de aprendizaje.
    - Si se pide mostrar_cada, imprime la recompensa media, como en el vídeo.
    Devuelve el agente entrenado, la curva y el tiempo de entrenamiento.
    """
    n_manos = config["manos_entrenamiento"]
    manos_explorando = max(1, int(fraccion_exploracion * n_manos))
    rng = np.random.default_rng(semilla)
    agente = AGENTES[metodo](alfa, config["gamma"], rng)
    entorno = crear_entorno(semilla)

    listado_recompensas = []
    curva = []          # pares (manos de entrenamiento, retorno de la política)
    tiempo = 0.0        # sin contar las evaluaciones

    for mano in range(n_manos):
        inicio = time.perf_counter()
        progreso = min(1.0, mano / manos_explorando)
        agente.epsilon = config["epsilon_inicial"] + progreso * (
            config["epsilon_final"] - config["epsilon_inicial"])
        listado_recompensas.append(agente.jugar_mano(entorno))
        tiempo += time.perf_counter() - inicio

        if mostrar_cada and (mano + 1) % mostrar_cada == 0:
            media = np.mean(listado_recompensas[-mostrar_cada:])
            print(f"Mano {mano + 1:>7}   recompensa media: {media:+.4f}   ε = {agente.epsilon:.3f}")

        if evaluar_cada and (mano + 1) % evaluar_cada == 0:
            r = evaluar(agente.mejor_accion, config["manos_evaluacion_curva"],
                        config["semilla_evaluacion_curva"] + semilla)
            curva.append((mano + 1, r["retorno_medio"]))

    return agente, curva, tiempo


def entrenar_y_guardar(metodo, semilla, config):
    """Una ejecución del experimento final: entrena, evalúa y guarda la tabla Q."""
    h = config[metodo]
    agente, curva, tiempo = entrenar(metodo, h["alfa"], h["fraccion_exploracion"],
                                     semilla, config, evaluar_cada=config["evaluar_cada"])
    final = evaluar(agente.mejor_accion, config["manos_evaluacion_final"],
                    config["semilla_evaluacion_final"] + semilla)
    Path("modelos").mkdir(exist_ok=True)
    np.save(f"modelos/{metodo}_semilla{semilla}.npy", agente.q_table)
    print(f"{metodo:12s} semilla {semilla}: retorno {final['retorno_medio']:+.4f}  ({tiempo:.0f} s)")
    return {"metodo": metodo, "semilla": semilla, "alfa": h["alfa"],
            "fraccion_exploracion": h["fraccion_exploracion"], "tiempo_s": tiempo,
            "curva": curva, "evaluacion_final": final}


def media_de_semillas(lista):
    """Media entre semillas de las métricas de evaluar()."""
    resumen = {clave: float(np.mean([r[clave] for r in lista])) for clave in lista[0]}
    resumen["desviacion"] = float(np.std([r["retorno_medio"] for r in lista]))
    return resumen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prueba", choices=list(AGENTES),
                        help="entrena una sola semilla mostrando el progreso")
    args = parser.parse_args()
    config = leer_config()

    if args.prueba:
        h = config[args.prueba]
        agente, _, _ = entrenar(args.prueba, h["alfa"], h["fraccion_exploracion"], 0,
                                config, mostrar_cada=50_000)
        r = evaluar(agente.mejor_accion, config["manos_evaluacion_final"],
                    config["semilla_evaluacion_final"])
        print(f"Evaluación sin explorar: retorno medio {r['retorno_medio']:+.4f}")
        return

    semillas = config["semillas"]

    # 1. Políticas de referencia, evaluadas con las mismas manos que los agentes.
    aleatoria = [evaluar(politica_aleatoria(np.random.default_rng(s)),
                         config["manos_evaluacion_final"], config["semilla_evaluacion_final"] + s)
                 for s in semillas]
    plantarse = [evaluar(politica_plantarse_con(config["umbral_plantarse"]),
                         config["manos_evaluacion_final"], config["semilla_evaluacion_final"] + s)
                 for s in semillas]

    # 2. Los dos agentes con todas las semillas, en paralelo (una ejecución por núcleo).
    tareas = [(metodo, s, config) for metodo in AGENTES for s in semillas]
    with Pool(len(tareas)) as pool:
        ejecuciones = pool.starmap(entrenar_y_guardar, tareas)

    resultados = {"aleatoria": media_de_semillas(aleatoria),
                  "plantarse_con_17": media_de_semillas(plantarse),
                  "ejecuciones": ejecuciones}
    Path("resultados").mkdir(exist_ok=True)
    with open("resultados/entrenamiento.json", "w", encoding="utf-8") as f:
        json.dump(resultados, f, indent=2)

    for metodo in AGENTES:
        retornos = [e["evaluacion_final"]["retorno_medio"] for e in ejecuciones
                    if e["metodo"] == metodo]
        print(f"{metodo}: {np.mean(retornos):+.4f} ± {np.std(retornos):.4f}")
    print(f"aleatoria: {resultados['aleatoria']['retorno_medio']:+.4f}   "
          f"plantarse con 17: {resultados['plantarse_con_17']['retorno_medio']:+.4f}")


if __name__ == "__main__":
    main()
