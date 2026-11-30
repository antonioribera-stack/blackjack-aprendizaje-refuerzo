"""Evaluación de una política en modo voraz (sin exploración).

Se juega en un entorno aparte, con su propia semilla, para que la evaluación
no comparta manos con el entrenamiento.

Uso, para evaluar una tabla Q guardada:
    python -m src.evaluar --modelo modelos/q_learning_semilla0.npy
"""
import argparse

import numpy as np

from src.entorno import crear_entorno


def jugar_mano(entorno, politica):
    """Juega una mano completa con la política dada y devuelve su recompensa."""
    estado, _ = entorno.reset()
    recompensa_total = 0.0
    terminado = truncado = False
    while not (terminado or truncado):
        accion = politica(estado)
        estado, recompensa, terminado, truncado, _ = entorno.step(accion)
        recompensa_total += recompensa
    return recompensa_total


def evaluar_politica(politica, n_episodios, semilla):
    """Juega n_episodios manos y devuelve las métricas de la política.

    Devuelve el retorno medio por mano, su desviación típica y el porcentaje
    de manos ganadas, empatadas y perdidas.
    """
    entorno = crear_entorno(semilla)
    recompensas = np.array([jugar_mano(entorno, politica) for _ in range(n_episodios)])
    entorno.close()
    return {
        "retorno_medio": float(recompensas.mean()),
        "desviacion": float(recompensas.std()),
        "victorias": float(np.mean(recompensas > 0) * 100),
        "empates": float(np.mean(recompensas == 0) * 100),
        "derrotas": float(np.mean(recompensas < 0) * 100),
    }


def politica_desde_tabla(q_table):
    """Política voraz: en cada estado, la acción con mayor valor Q."""
    def politica(estado):
        return int(np.argmax(q_table[estado]))
    return politica


def main():
    parser = argparse.ArgumentParser(description="Evalúa una tabla Q guardada en modo voraz.")
    parser.add_argument("--modelo", required=True, help="fichero .npy con la tabla Q")
    parser.add_argument("--episodios", type=int, default=100_000)
    parser.add_argument("--semilla", type=int, default=3_000_000)
    args = parser.parse_args()

    q_table = np.load(args.modelo)
    metricas = evaluar_politica(politica_desde_tabla(q_table), args.episodios, args.semilla)
    print(f"Modelo: {args.modelo} ({args.episodios} manos)")
    print(f"  Retorno medio por mano: {metricas['retorno_medio']:+.4f}")
    print(f"  Victorias / empates / derrotas: {metricas['victorias']:.1f} % / "
          f"{metricas['empates']:.1f} % / {metricas['derrotas']:.1f} %")


if __name__ == "__main__":
    main()
