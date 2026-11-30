"""Agente Monte Carlo control (every-visit, con tasa de aprendizaje constante).

No aprende durante la mano: la juega entera guardando la trayectoria y, al
terminar, la recorre hacia atrás calculando el retorno real de cada paso,
G_t = r_{t+1} + γ · G_{t+1}, y acercando Q(s_t, a_t) a ese retorno:

    Q(s, a) <- Q(s, a) + α · [ G - Q(s, a) ]

No usa estimaciones del futuro (no hace bootstrapping) y es on-policy:
estima los valores de la política ε-greedy que está siguiendo.

En Blackjack un estado no se puede repetir dentro de una mano (la suma solo
sube, salvo una vez al dejar de contar el as como 11), así que every-visit y
first-visit son lo mismo.
"""
from src.agentes.base import AgenteTabular


class AgenteMonteCarlo(AgenteTabular):

    def entrenar_episodio(self, entorno):
        estado, _ = entorno.reset()
        trayectoria = []
        terminado = truncado = False

        while not (terminado or truncado):
            accion = self.elegir_accion(estado)
            nuevo_estado, recompensa, terminado, truncado, _ = entorno.step(accion)
            trayectoria.append((estado, accion, recompensa))
            estado = nuevo_estado

        # La tabla solo se actualiza cuando la mano ha terminado.
        self.actualizar(trayectoria)
        return sum(recompensa for _, _, recompensa in trayectoria)

    def actualizar(self, trayectoria):
        retorno = 0.0
        for estado, accion, recompensa in reversed(trayectoria):
            retorno = recompensa + self.factor_descuento * retorno
            valor_actual = self.q_table[estado + (accion,)]
            self.q_table[estado + (accion,)] = (
                valor_actual + self.tasa_aprendizaje * (retorno - valor_actual))
