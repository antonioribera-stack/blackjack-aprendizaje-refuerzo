"""Creación del entorno Blackjack-v1 y constantes del problema.

El estado que devuelve el entorno es una tupla de tres enteros:
    (suma del jugador, carta visible de la banca, as utilizable)
Las acciones son 0 = plantarse y 1 = pedir carta. La recompensa es +1 si se
gana, 0 si se empata y -1 si se pierde, y solo llega al final de la mano.
"""
import gymnasium as gym

NOMBRE_ENTORNO = "Blackjack-v1"

PLANTARSE = 0
PEDIR = 1
N_ACCIONES = 2

# Tamaño del espacio de observaciones de Blackjack-v1:
# Tuple(Discrete(32), Discrete(11), Discrete(2)). La tabla Q tiene esta forma
# más una última dimensión para las acciones.
FORMA_ESTADOS = (32, 11, 2)


def crear_entorno(semilla=None, render_mode=None):
    """Crea Blackjack-v1 con las reglas de Sutton y Barto (sab=True).

    Si se pasa una semilla, se fija aquí una sola vez: los reset() siguientes
    continúan la misma secuencia aleatoria, así que la serie de manos que sale
    es siempre la misma para una semilla dada.
    """
    entorno = gym.make(NOMBRE_ENTORNO, sab=True, render_mode=render_mode)
    if semilla is not None:
        entorno.reset(seed=semilla)
        entorno.action_space.seed(semilla)
    return entorno


def estados_decision():
    """Los 200 estados en los que la decisión tiene interés.

    Con 11 o menos, pedir carta nunca hace pasarse de 21, así que siempre
    conviene pedir. Quedan las sumas de 12 a 21, las 10 cartas visibles de la
    banca (1 = as) y el as utilizable o no: 10 x 10 x 2 = 200 estados.
    """
    return [(suma, banca, as_utilizable)
            for suma in range(12, 22)
            for banca in range(1, 11)
            for as_utilizable in (0, 1)]
