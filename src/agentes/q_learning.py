"""Agente Q-learning tabular.

Después de cada paso aplica la fórmula de Q-learning:

    Q(s, a) <- Q(s, a) + α · [ r + γ · max_a' Q(s', a') - Q(s, a) ]

    Q(s, a)            valor actual de hacer la acción a en el estado s
    α                  tasa de aprendizaje
    r                  recompensa obtenida al hacer a
    γ                  factor de descuento: cerca de 0 busca recompensas a
                       corto plazo y cerca de 1, a largo plazo
    max_a' Q(s', a')   valor de la mejor acción en el nuevo estado

Es off-policy: actúa con ε-greedy, pero por el máximo del objetivo aprende
el valor de la política voraz.
"""
import numpy as np

from src.agentes.base import AgenteTabular


class AgenteQLearning(AgenteTabular):

    def entrenar_episodio(self, entorno):
        estado, _ = entorno.reset()
        recompensa_total = 0.0
        terminado = truncado = False

        while not (terminado or truncado):
            accion = self.elegir_accion(estado)
            nuevo_estado, recompensa, terminado, truncado, _ = entorno.step(accion)
            self.actualizar(estado, accion, recompensa, nuevo_estado, terminado)

            # Hay que pasar al nuevo estado: si no, el agente actualizaría
            # siempre la misma casilla de la tabla.
            estado = nuevo_estado
            recompensa_total += recompensa

        return recompensa_total

    def actualizar(self, estado, accion, recompensa, nuevo_estado, terminado):
        valor_actual = self.q_table[estado + (accion,)]

        # Si la mano ha terminado no hay estado siguiente: su valor es 0.
        if terminado:
            valor_futuro = 0.0
        else:
            valor_futuro = np.max(self.q_table[nuevo_estado])

        objetivo = recompensa + self.factor_descuento * valor_futuro
        nuevo_valor = valor_actual + self.tasa_aprendizaje * (objetivo - valor_actual)
        self.q_table[estado + (accion,)] = nuevo_valor
