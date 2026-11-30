from src.agentes.monte_carlo import AgenteMonteCarlo
from src.agentes.q_learning import AgenteQLearning

AGENTES = {
    "monte_carlo": AgenteMonteCarlo,
    "q_learning": AgenteQLearning,
}

NOMBRES = {
    "monte_carlo": "Monte Carlo",
    "q_learning": "Q-learning",
}
