"""Políticas de referencia (baselines) que los agentes tienen que superar."""
from src.entorno import N_ACCIONES, PEDIR, PLANTARSE


def politica_aleatoria(rng):
    """Pide carta o se planta al azar, con probabilidad 1/2 cada una."""
    def politica(estado):
        return int(rng.integers(N_ACCIONES))
    return politica


def politica_umbral(umbral=17):
    """Regla fija: pedir carta mientras la suma sea menor que el umbral.

    Con umbral 17 es la misma regla que sigue la banca.
    """
    def politica(estado):
        suma_jugador = estado[0]
        return PEDIR if suma_jugador < umbral else PLANTARSE
    return politica
