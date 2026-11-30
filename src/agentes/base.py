"""Lo que comparten los dos agentes: la tabla Q y la política ε-greedy."""
import numpy as np

from src.entorno import FORMA_ESTADOS, N_ACCIONES


class AgenteTabular:
    """Agente con tabla Q y exploración ε-greedy.

    La tabla Q es un array de NumPy con una dimensión por cada componente del
    estado y una última para la acción:
        q_table[suma_jugador, carta_banca, as_utilizable, accion]
    Como el estado de Blackjack ya es una tupla de enteros, sirve
    directamente como índice: q_table[estado] es la fila con el valor de las
    dos acciones. A diferencia de entornos continuos como Mountain Car, aquí
    no hace falta discretizar el estado.

    ε baja de forma lineal desde epsilon_inicial hasta epsilon_final durante
    los primeros episodios_exploracion episodios y después se queda fijo.
    Con epsilon_inicial = epsilon_final, ε es constante.
    """

    def __init__(self, rng, tasa_aprendizaje, factor_descuento, epsilon_inicial,
                 epsilon_final, episodios_exploracion, inicializacion="aleatoria"):
        self.rng = rng
        self.tasa_aprendizaje = tasa_aprendizaje
        self.factor_descuento = factor_descuento
        self.epsilon_inicial = epsilon_inicial
        self.epsilon_final = epsilon_final
        self.episodios_exploracion = max(1, int(episodios_exploracion))
        self.epsilon = epsilon_inicial

        forma_tabla = FORMA_ESTADOS + (N_ACCIONES,)
        if inicializacion == "aleatoria":
            # Valores aleatorios pequeños entre -1 y 1, el mismo rango que
            # las recompensas del juego.
            self.q_table = rng.uniform(low=-1, high=1, size=forma_tabla)
        elif inicializacion == "ceros":
            self.q_table = np.zeros(forma_tabla)
        else:
            raise ValueError(f"Inicialización desconocida: {inicializacion}")

    def elegir_accion(self, estado):
        """Política ε-greedy: con probabilidad ε explora, si no explota."""
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(N_ACCIONES))     # acción al azar
        return int(np.argmax(self.q_table[estado]))       # mejor acción según Q

    def actualizar_epsilon(self, episodio):
        """Fija ε para el episodio dado (decaimiento lineal)."""
        progreso = min(1.0, episodio / self.episodios_exploracion)
        self.epsilon = self.epsilon_inicial + progreso * (self.epsilon_final - self.epsilon_inicial)

    def politica_voraz(self):
        """La política aprendida sin exploración (ε = 0), para evaluarla."""
        q_table = self.q_table

        def politica(estado):
            return int(np.argmax(q_table[estado]))
        return politica

    def entrenar_episodio(self, entorno):
        """Juega una mano aprendiendo de ella y devuelve la recompensa obtenida."""
        raise NotImplementedError
