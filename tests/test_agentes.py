"""Comprobaciones de las reglas de actualización y de la exploración.

Ejecutar desde la raíz del repositorio:
    python -m pytest
"""
import numpy as np
import pytest

from src.agentes import AgenteMonteCarlo, AgenteQLearning
from src.agentes.baselines import politica_umbral
from src.entorno import PEDIR, PLANTARSE


def crear_agente(clase, **cambios):
    parametros = dict(rng=np.random.default_rng(0), tasa_aprendizaje=0.1,
                      factor_descuento=1.0, epsilon_inicial=1.0, epsilon_final=0.05,
                      episodios_exploracion=100, inicializacion="ceros")
    parametros.update(cambios)
    return clase(**parametros)


class EntornoGuionizado:
    """Entorno falso que devuelve siempre la misma mano, para probar sin azar."""

    def __init__(self, estado_inicial, pasos):
        self.estado_inicial = estado_inicial
        self.pasos = pasos          # lista de (nuevo_estado, recompensa, terminado)

    def reset(self):
        self.indice = 0
        return self.estado_inicial, {}

    def step(self, accion):
        nuevo_estado, recompensa, terminado = self.pasos[self.indice]
        self.indice += 1
        return nuevo_estado, recompensa, terminado, False, {}


def test_actualizacion_q_learning_ejemplo_numerico():
    # Ejemplo de la guía: Q(s, a) = 2, α = 0.1, γ = 0.9, r = -1 y en s' los
    # valores son 3 y 5. Objetivo = -1 + 0.9 · 5 = 3.5 y el nuevo Q = 2.15.
    agente = crear_agente(AgenteQLearning, factor_descuento=0.9)
    s, s2 = (15, 10, 0), (18, 10, 0)
    agente.q_table[s + (PEDIR,)] = 2.0
    agente.q_table[s2] = [3.0, 5.0]
    agente.actualizar(s, PEDIR, -1.0, s2, terminado=False)
    assert agente.q_table[s + (PEDIR,)] == pytest.approx(2.15)


def test_q_learning_no_usa_el_futuro_si_la_mano_termina():
    agente = crear_agente(AgenteQLearning)
    s, s2 = (20, 5, 0), (21, 5, 0)
    agente.q_table[s2] = [100.0, 100.0]            # no debe influir
    agente.actualizar(s, PLANTARSE, 1.0, s2, terminado=True)
    assert agente.q_table[s + (PLANTARSE,)] == pytest.approx(0.1)


def test_monte_carlo_actualiza_con_el_retorno_real():
    # Mano de dos pasos: pide carta (recompensa 0) y se planta (recompensa -1).
    # Con γ = 1 el retorno de los dos pasos es -1 y, con α = 0.1 y Q = 0,
    # las dos casillas pasan a valer -0.1.
    agente = crear_agente(AgenteMonteCarlo)
    s1, s2 = (13, 10, 0), (19, 10, 0)
    agente.actualizar([(s1, PEDIR, 0.0), (s2, PLANTARSE, -1.0)])
    assert agente.q_table[s1 + (PEDIR,)] == pytest.approx(-0.1)
    assert agente.q_table[s2 + (PLANTARSE,)] == pytest.approx(-0.1)


def test_monte_carlo_descuenta_el_retorno():
    agente = crear_agente(AgenteMonteCarlo, tasa_aprendizaje=1.0, factor_descuento=0.5)
    s1, s2 = (13, 10, 0), (19, 10, 0)
    agente.actualizar([(s1, PEDIR, 0.0), (s2, PLANTARSE, 1.0)])
    assert agente.q_table[s2 + (PLANTARSE,)] == pytest.approx(1.0)
    assert agente.q_table[s1 + (PEDIR,)] == pytest.approx(0.5)


def test_monte_carlo_solo_aprende_al_final_de_la_mano():
    agente = crear_agente(AgenteMonteCarlo, epsilon_inicial=0.0, epsilon_final=0.0)
    entorno = EntornoGuionizado((13, 10, 0), [((19, 10, 0), 0.0, False),
                                              ((19, 10, 0), 1.0, True)])
    recompensa = agente.entrenar_episodio(entorno)
    assert recompensa == 1.0
    assert agente.q_table[(13, 10, 0, PLANTARSE)] == pytest.approx(0.1)
    assert agente.q_table[(19, 10, 0, PLANTARSE)] == pytest.approx(0.1)


def test_q_learning_avanza_de_estado_en_el_episodio():
    agente = crear_agente(AgenteQLearning, epsilon_inicial=0.0, epsilon_final=0.0)
    entorno = EntornoGuionizado((13, 10, 0), [((19, 10, 0), 0.0, False),
                                              ((19, 10, 0), 1.0, True)])
    agente.entrenar_episodio(entorno)
    # El segundo paso se ha aprendido en el estado (19, 10, 0), no en el inicial.
    assert agente.q_table[(19, 10, 0, PLANTARSE)] == pytest.approx(0.1)


def test_epsilon_baja_lineal_y_se_queda_en_el_minimo():
    agente = crear_agente(AgenteQLearning, epsilon_inicial=1.0, epsilon_final=0.1,
                          episodios_exploracion=100)
    agente.actualizar_epsilon(0)
    assert agente.epsilon == pytest.approx(1.0)
    agente.actualizar_epsilon(50)
    assert agente.epsilon == pytest.approx(0.55)
    agente.actualizar_epsilon(10_000)
    assert agente.epsilon == pytest.approx(0.1)


def test_epsilon_cero_siempre_elige_la_mejor_accion():
    agente = crear_agente(AgenteQLearning, epsilon_inicial=0.0, epsilon_final=0.0)
    estado = (16, 7, 0)
    agente.q_table[estado] = [-0.5, -0.3]
    assert all(agente.elegir_accion(estado) == PEDIR for _ in range(100))


def test_epsilon_uno_explora_las_dos_acciones():
    agente = crear_agente(AgenteQLearning, epsilon_inicial=1.0, epsilon_final=1.0)
    acciones = {agente.elegir_accion((16, 7, 0)) for _ in range(200)}
    assert acciones == {PLANTARSE, PEDIR}


def test_inicializacion_aleatoria_entre_menos_uno_y_uno():
    agente = crear_agente(AgenteQLearning, inicializacion="aleatoria")
    assert agente.q_table.shape == (32, 11, 2, 2)
    assert agente.q_table.min() >= -1 and agente.q_table.max() <= 1


def test_politica_umbral():
    politica = politica_umbral(17)
    assert politica((16, 10, 0)) == PEDIR
    assert politica((17, 10, 0)) == PLANTARSE
