"""Política óptima de Blackjack-v1 con iteración de valores.

Como el mazo del entorno es infinito (cada carta sale con probabilidad 1/13,
y el 10 con 4/13 porque J, Q y K también valen 10), las transiciones y las
recompensas se pueden escribir exactamente. Con ellas se aplica la ecuación
de optimalidad de Bellman hasta que los valores dejan de cambiar. El
resultado sirve de referencia para saber cuánto se acercan los agentes, que
no conocen estas reglas, a jugar de forma perfecta.

El modelo no incluye la regla del 21 natural de sab=True, que solo afecta a
las manos que empiezan con 21, donde plantarse es siempre lo mejor.

Uso:
    python -m src.optima --config configs/optima.yaml
"""
import argparse
from functools import lru_cache

import numpy as np

from src.baselines import resumir
from src.entorno import FORMA_ESTADOS, N_ACCIONES, PEDIR, PLANTARSE
from src.evaluar import evaluar_politica, politica_desde_tabla
from src.utilidades import CARPETA_MODELOS, guardar_json, leer_config

PROB_CARTA = {carta: 1 / 13 for carta in range(1, 10)}
PROB_CARTA[10] = 4 / 13
SE_PASA = 22


def valor_mano(suma_sin_as, tiene_as):
    """Valor de una mano: un as cuenta 11 si así no se pasa de 21."""
    if tiene_as and suma_sin_as + 10 <= 21:
        return suma_sin_as + 10
    return suma_sin_as


@lru_cache(maxsize=None)
def _final_banca(suma, tiene_as):
    """Distribución de la suma final de la banca a partir de una mano dada.

    La banca pide carta mientras su mano valga menos de 17. Devuelve un
    diccionario {suma final: probabilidad}, con 22 para "se pasa".
    """
    valor = valor_mano(suma, tiene_as)
    if valor >= 17:
        return {SE_PASA if valor > 21 else valor: 1.0}
    distribucion = {}
    for carta, p in PROB_CARTA.items():
        for final, q in _final_banca(suma + carta, tiene_as or carta == 1).items():
            distribucion[final] = distribucion.get(final, 0.0) + p * q
    return distribucion


def distribucion_banca(carta_visible):
    """Distribución de la suma final de la banca según su carta visible."""
    return _final_banca(carta_visible, carta_visible == 1)


def valor_plantarse(suma_jugador, carta_banca):
    """Recompensa esperada al plantarse: P(ganar) - P(perder)."""
    esperado = 0.0
    for final, p in distribucion_banca(carta_banca).items():
        if final == SE_PASA or final < suma_jugador:
            esperado += p
        elif final > suma_jugador:
            esperado -= p
    return esperado


def pedir_carta(suma, as_utilizable, carta):
    """Estado (suma, as utilizable) del jugador tras recibir una carta.

    Devuelve None si el jugador se pasa de 21.
    """
    if as_utilizable:
        nueva = suma + carta
        if nueva <= 21:
            return nueva, 1
        return nueva - 10, 0              # el as pasa a contar 1
    if carta == 1 and suma + 11 <= 21:
        return suma + 11, 1               # el nuevo as cuenta 11
    nueva = suma + carta
    if nueva > 21:
        return None
    return nueva, 0


def iteracion_valores(tolerancia=1e-12):
    """Devuelve la tabla Q óptima (misma forma que la de los agentes).

    En cada barrido calcula para cada estado el valor de plantarse y de pedir
    con la ecuación de Bellman (γ = 1) y se queda con el máximo, hasta que
    ningún valor cambia más que la tolerancia.
    """
    q_optima = np.zeros(FORMA_ESTADOS + (N_ACCIONES,))
    v = np.zeros(FORMA_ESTADOS)
    # Con as utilizable la suma es como mínimo 12 (as + as).
    estados = [(s, d, a) for s in range(4, 22) for d in range(1, 11) for a in (0, 1)
               if not (a == 1 and s < 12)]

    iteraciones = 0
    while True:
        iteraciones += 1
        cambio_maximo = 0.0
        for suma, banca, as_utilizable in estados:
            q_plantarse = valor_plantarse(suma, banca)
            q_pedir = 0.0
            for carta, p in PROB_CARTA.items():
                siguiente = pedir_carta(suma, as_utilizable, carta)
                if siguiente is None:
                    q_pedir += p * -1.0
                else:
                    q_pedir += p * v[siguiente[0], banca, siguiente[1]]
            q_optima[suma, banca, as_utilizable, PLANTARSE] = q_plantarse
            q_optima[suma, banca, as_utilizable, PEDIR] = q_pedir
            nuevo_v = max(q_plantarse, q_pedir)
            cambio_maximo = max(cambio_maximo, abs(nuevo_v - v[suma, banca, as_utilizable]))
            v[suma, banca, as_utilizable] = nuevo_v
        if cambio_maximo < tolerancia:
            return q_optima, iteraciones


def texto_politica(q_table):
    """La política en texto, como en Sutton y Barto: P = pedir, . = plantarse."""
    lineas = []
    for as_utilizable, titulo in ((1, "Con as utilizable"), (0, "Sin as utilizable")):
        lineas.append(f"\n{titulo}")
        lineas.append("Suma   A  " + "  ".join(str(d) for d in range(2, 10)) + " 10")
        for suma in range(21, 11, -1):
            fila = ["P" if np.argmax(q_table[suma, d, as_utilizable]) == PEDIR else "."
                    for d in range(1, 11)]
            lineas.append(f"{suma:>4}   " + "  ".join(fila))
    return "\n".join(lineas)


def main():
    parser = argparse.ArgumentParser(description="Calcula y evalúa la política óptima.")
    parser.add_argument("--config", default="configs/optima.yaml")
    args = parser.parse_args()
    config = leer_config(args.config)

    q_optima, iteraciones = iteracion_valores(config["tolerancia"])
    print(f"Iteración de valores: convergencia en {iteraciones} barridos")
    print(texto_politica(q_optima))

    CARPETA_MODELOS.mkdir(exist_ok=True)
    np.save(CARPETA_MODELOS / "optima.npy", q_optima)

    por_semilla = [evaluar_politica(politica_desde_tabla(q_optima),
                                    config["episodios_evaluacion"],
                                    config["semilla_evaluacion"] + s)
                   for s in config["semillas"]]
    resultado = resumir(por_semilla)
    resultado["iteraciones"] = iteraciones
    print(f"\nRetorno medio de la política óptima: {resultado['retorno_medio']:+.4f} "
          f"± {resultado['desviacion_semillas']:.4f}")
    guardar_json(resultado, "optima.json")


if __name__ == "__main__":
    main()
