"""Comprobaciones del modelo exacto y de la política óptima."""
import numpy as np
import pytest

from src.entorno import PEDIR, PLANTARSE, crear_entorno
from src.optima import (distribucion_banca, iteracion_valores, pedir_carta,
                        valor_plantarse)


@pytest.fixture(scope="module")
def q_optima():
    return iteracion_valores()[0]


@pytest.mark.parametrize("carta", range(1, 11))
def test_distribucion_de_la_banca_suma_uno(carta):
    distribucion = distribucion_banca(carta)
    assert sum(distribucion.values()) == pytest.approx(1.0)
    assert set(distribucion) <= {17, 18, 19, 20, 21, 22}


@pytest.mark.parametrize("carta_visible", [1, 6, 10])
def test_distribucion_de_la_banca_coincide_con_el_entorno(carta_visible):
    # Se planta siempre con la carta de la banca fijada y se mira con qué suma
    # acaba la banca del propio entorno. Se compara con la distribución
    # calculada (tolerancia de 4 errores típicos aproximadamente).
    entorno = crear_entorno(semilla=carta_visible).unwrapped
    finales = []
    for _ in range(20_000):
        entorno.reset()
        entorno.dealer[0] = carta_visible
        entorno.step(PLANTARSE)
        total = sum(entorno.dealer)
        if 1 in entorno.dealer and total + 10 <= 21:
            total += 10
        finales.append(min(total, 22))
    finales = np.array(finales)
    calculada = distribucion_banca(carta_visible)
    for suma in range(17, 23):
        assert np.mean(finales == suma) == pytest.approx(calculada.get(suma, 0.0), abs=0.015)


def test_transiciones_del_jugador():
    assert pedir_carta(15, 0, 7) is None                 # 22: se pasa
    assert pedir_carta(15, 1, 7) == (12, 0)              # el as deja de contar 11
    assert pedir_carta(9, 0, 1) == (20, 1)               # el as cuenta 11
    assert pedir_carta(12, 0, 1) == (13, 0)              # el as cuenta 1


def test_plantarse_con_21_casi_siempre_gana():
    assert valor_plantarse(21, 6) > 0.85


def test_politica_optima_coincide_con_sutton_y_barto(q_optima):
    # Figura 5.2 de Sutton y Barto (2018). Columnas: banca A, 2, ..., 10.
    # P = pedir, . = plantarse.
    sin_as = {
        21: "..........", 20: "..........", 19: "..........", 18: "..........",
        17: "..........", 16: "P.....PPPP", 15: "P.....PPPP", 14: "P.....PPPP",
        13: "P.....PPPP", 12: "PPP...PPPP",
    }
    con_as = {
        21: "..........", 20: "..........", 19: "..........", 18: "P.......PP",
        17: "PPPPPPPPPP", 16: "PPPPPPPPPP", 15: "PPPPPPPPPP", 14: "PPPPPPPPPP",
        13: "PPPPPPPPPP", 12: "PPPPPPPPPP",
    }
    for as_utilizable, tabla in ((0, sin_as), (1, con_as)):
        for suma, fila in tabla.items():
            for banca, esperado in zip(range(1, 11), fila):
                pide = np.argmax(q_optima[suma, banca, as_utilizable]) == PEDIR
                assert pide == (esperado == "P"), (suma, banca, as_utilizable)
