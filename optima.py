"""Política óptima de Blackjack con iteración de valores (Tema 6).

Los agentes aprenden sin conocer las reglas. Aquí, en cambio, se usan las reglas
para calcular la política perfecta y así saber cuánto les falta a los agentes.
Se puede porque el mazo del entorno es infinito: cada carta del 1 (as) al 9 sale
con probabilidad 1/13 y el 10 con 4/13 (10, J, Q y K).

Uso:
    python optima.py
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from entrenar import evaluar, leer_config

PROB_CARTA = {carta: 1 / 13 for carta in range(1, 10)}
PROB_CARTA[10] = 4 / 13


def valor_mano(suma, tiene_as):
    """Un as cuenta 11 si así la mano no se pasa de 21 (si no, cuenta 1)."""
    if tiene_as and suma + 10 <= 21:
        return suma + 10
    return suma


@lru_cache(maxsize=None)
def final_banca(suma, tiene_as):
    """Probabilidad de cada suma final de la banca (22 = se pasa), sabiendo que
    pide carta mientras su mano valga menos de 17."""
    valor = valor_mano(suma, tiene_as)
    if valor >= 17:
        return {min(valor, 22): 1.0}
    probabilidades = {}
    for carta, p in PROB_CARTA.items():
        for final, q in final_banca(suma + carta, tiene_as or carta == 1).items():
            probabilidades[final] = probabilidades.get(final, 0.0) + p * q
    return probabilidades


def valor_plantarse(suma_jugador, carta_banca):
    """Recompensa media al plantarse: P(ganar) - P(perder)."""
    valor = 0.0
    for final, p in final_banca(carta_banca, carta_banca == 1).items():
        if final == 22 or final < suma_jugador:
            valor += p          # la banca se pasa o se queda por debajo: ganamos
        elif final > suma_jugador:
            valor -= p          # la banca nos supera: perdemos
    return valor


def pedir_carta(suma, as_utilizable, carta):
    """Nuevo estado (suma, as utilizable) del jugador tras una carta, o None si se pasa."""
    if as_utilizable:
        if suma + carta <= 21:
            return suma + carta, 1
        return suma + carta - 10, 0       # el as pasa a contar 1
    if carta == 1 and suma + 11 <= 21:
        return suma + 11, 1               # el as nuevo cuenta 11
    if suma + carta > 21:
        return None
    return suma + carta, 0


def iteracion_de_valores():
    """Aplica la ecuación de Bellman (con γ = 1) hasta que los valores no cambian.

    Devuelve una tabla Q óptima con la misma forma que la de los agentes."""
    q_optima = np.zeros((32, 11, 2, 2))
    V = np.zeros((32, 11, 2))
    estados = [(suma, banca, as_) for suma in range(4, 22) for banca in range(1, 11)
               for as_ in (0, 1) if not (as_ == 1 and suma < 12)]

    while True:
        cambio_maximo = 0.0
        for suma, banca, as_ in estados:
            q_plantarse = valor_plantarse(suma, banca)
            q_pedir = 0.0
            for carta, p in PROB_CARTA.items():
                siguiente = pedir_carta(suma, as_, carta)
                q_pedir += p * (-1.0 if siguiente is None else V[siguiente[0], banca, siguiente[1]])
            q_optima[suma, banca, as_] = [q_plantarse, q_pedir]
            nuevo_valor = max(q_plantarse, q_pedir)
            cambio_maximo = max(cambio_maximo, abs(nuevo_valor - V[suma, banca, as_]))
            V[suma, banca, as_] = nuevo_valor
        if cambio_maximo < 1e-12:
            return q_optima


def imprimir_politica(q_table):
    """La política como en el libro de Sutton y Barto: P = pedir, . = plantarse."""
    for as_, titulo in ((1, "Con as utilizable"), (0, "Sin as utilizable")):
        print(f"\n{titulo}\nSuma   A  2  3  4  5  6  7  8  9 10")
        for suma in range(21, 11, -1):
            fila = ["P" if np.argmax(q_table[suma, banca, as_]) == 1 else "."
                    for banca in range(1, 11)]
            print(f"{suma:>4}   " + "  ".join(fila))


def main():
    config = leer_config()
    q_optima = iteracion_de_valores()
    imprimir_politica(q_optima)
    Path("modelos").mkdir(exist_ok=True)
    np.save("modelos/optima.npy", q_optima)

    # Se evalúa con las mismas manos que los agentes y las políticas de referencia.
    politica = lambda estado: int(np.argmax(q_optima[estado]))
    evaluaciones = [evaluar(politica, config["manos_evaluacion_final"],
                            config["semilla_evaluacion_final"] + s) for s in config["semillas"]]
    resultado = {clave: float(np.mean([e[clave] for e in evaluaciones])) for clave in evaluaciones[0]}
    resultado["desviacion"] = float(np.std([e["retorno_medio"] for e in evaluaciones]))
    print(f"\nRetorno medio de la política óptima: {resultado['retorno_medio']:+.4f}")
    Path("resultados").mkdir(exist_ok=True)
    with open("resultados/optima.json", "w", encoding="utf-8") as f:
        json.dump(resultado, f, indent=2)


if __name__ == "__main__":
    main()
