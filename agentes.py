"""Los agentes que aprenden a jugar (Monte Carlo, Q-learning y Expected SARSA)
y las dos políticas de referencia con las que se comparan.

El estado que da el entorno es una tupla de tres números:
    (suma del jugador, carta visible de la banca, as utilizable)
Las acciones son 0 = plantarse y 1 = pedir carta.
"""
import numpy as np

PLANTARSE = 0
PEDIR = 1


class AgenteTabular:
    """Lo que tienen en común los tres agentes: la tabla Q y la política ε-greedy."""

    def __init__(self, alfa, gamma, rng):
        self.alfa = alfa        # tasa de aprendizaje
        self.gamma = gamma      # factor de descuento
        self.rng = rng          # generador de números aleatorios del agente
        self.epsilon = 1.0      # probabilidad de explorar; se va bajando al entrenar

        # Tabla Q: una casilla por cada estado y acción, q_table[suma, banca, as, accion].
        # 32 x 11 x 2 es el tamaño del espacio de estados de Blackjack-v1. Como en el
        # vídeo, la tabla empieza con valores aleatorios entre -1 y 1.
        self.q_table = rng.uniform(low=-1, high=1, size=(32, 11, 2, 2))

    def elegir_accion(self, estado):
        """Política ε-greedy: con probabilidad ε explora, si no, la mejor según Q."""
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(2))             # acción al azar
        return int(np.argmax(self.q_table[estado]))      # acción con mayor Q

    def mejor_accion(self, estado):
        """La política aprendida, sin explorar. Es la que se evalúa."""
        return int(np.argmax(self.q_table[estado]))


class AgenteQLearning(AgenteTabular):
    """Q-learning: aprende después de cada paso con la fórmula

        Q(s, a) <- Q(s, a) + α · [ r + γ · max Q(s', ·) - Q(s, a) ]
    """

    def jugar_mano(self, entorno):
        """Juega una mano aprendiendo de cada paso. Devuelve la recompensa."""
        estado, _ = entorno.reset()
        recompensa_total = 0.0
        terminado = truncado = False

        while not (terminado or truncado):
            accion = self.elegir_accion(estado)
            nuevo_estado, recompensa, terminado, truncado, _ = entorno.step(accion)

            # Fórmula de Q-learning. Si la mano ha terminado, no hay futuro (vale 0).
            valor_actual = self.q_table[estado][accion]
            valor_futuro = 0.0 if terminado else np.max(self.q_table[nuevo_estado])
            objetivo = recompensa + self.gamma * valor_futuro
            self.q_table[estado][accion] = valor_actual + self.alfa * (objetivo - valor_actual)

            estado = nuevo_estado          # pasar al estado nuevo
            recompensa_total += recompensa

        return recompensa_total


class AgenteMonteCarlo(AgenteTabular):
    """Monte Carlo: juega la mano entera y solo al final aprende, usando el
    retorno real G que se obtuvo desde cada paso:

        Q(s, a) <- Q(s, a) + α · [ G - Q(s, a) ]
    """

    def jugar_mano(self, entorno):
        """Juega una mano y aprende de ella al terminar. Devuelve la recompensa."""
        estado, _ = entorno.reset()
        pasos = []                         # lista de (estado, accion, recompensa)
        terminado = truncado = False

        while not (terminado or truncado):
            accion = self.elegir_accion(estado)
            nuevo_estado, recompensa, terminado, truncado, _ = entorno.step(accion)
            pasos.append((estado, accion, recompensa))
            estado = nuevo_estado

        # Al acabar la mano se recorre hacia atrás: G = r + γ · G del paso siguiente.
        G = 0.0
        for estado, accion, recompensa in reversed(pasos):
            G = recompensa + self.gamma * G
            valor_actual = self.q_table[estado][accion]
            self.q_table[estado][accion] = valor_actual + self.alfa * (G - valor_actual)

        return sum(recompensa for _, _, recompensa in pasos)


class AgenteExpectedSarsa(AgenteTabular):
    """Expected SARSA (método no visto en clase; van Seijen et al., 2009, y
    Sutton y Barto, sección 6.6). Aprende después de cada paso, como Q-learning,
    pero en vez del máximo usa la MEDIA de Q(s', ·), pesando cada acción con la
    probabilidad que le da la política ε-greedy que está siguiendo:

        Q(s, a) <- Q(s, a) + α · [ r + γ · Σ π(a'|s') · Q(s', a') - Q(s, a) ]
    """

    def valor_esperado(self, estado):
        """Σ π(a|s) · Q(s, a) con la política ε-greedy: cada acción tiene
        probabilidad ε/2 de salir al explorar, y la mejor recibe además 1 - ε."""
        q = self.q_table[estado]
        probabilidades = np.full(len(q), self.epsilon / len(q))
        probabilidades[np.argmax(q)] += 1 - self.epsilon
        return float(np.dot(probabilidades, q))

    def jugar_mano(self, entorno):
        """Juega una mano aprendiendo de cada paso. Devuelve la recompensa."""
        estado, _ = entorno.reset()
        recompensa_total = 0.0
        terminado = truncado = False

        while not (terminado or truncado):
            accion = self.elegir_accion(estado)
            nuevo_estado, recompensa, terminado, truncado, _ = entorno.step(accion)

            # Igual que Q-learning, salvo el valor del futuro: la media en vez del máximo.
            valor_actual = self.q_table[estado][accion]
            valor_futuro = 0.0 if terminado else self.valor_esperado(nuevo_estado)
            objetivo = recompensa + self.gamma * valor_futuro
            self.q_table[estado][accion] = valor_actual + self.alfa * (objetivo - valor_actual)

            estado = nuevo_estado
            recompensa_total += recompensa

        return recompensa_total


# ------------------------------------------------- políticas de referencia

def politica_aleatoria(rng):
    """Pide carta o se planta al azar, con probabilidad 1/2."""
    return lambda estado: int(rng.integers(2))


def politica_plantarse_con(umbral):
    """Pide carta mientras la suma sea menor que el umbral (con 17, igual que la banca)."""
    return lambda estado: PEDIR if estado[0] < umbral else PLANTARSE
