# Aprendizaje por refuerzo en Blackjack: Monte Carlo, Q-learning y Expected SARSA

Trabajo de la asignatura *Introducción a la Inteligencia Artificial* (Grado en Ciencia de
Datos e Inteligencia Artificial, UMH, curso 2026/27).

Tres agentes tabulares aprenden a jugar al Blackjack en el entorno `Blackjack-v1` de
Gymnasium sin conocer sus reglas: **Monte Carlo** y **Q-learning**, vistos en clase, y
**Expected SARSA** (van Seijen et al., 2009), un método no visto en clase. Se comparan con dos políticas de
referencia (jugar al azar y «plantarse con 17») y con la política óptima, calculada con
iteración de valores.

## El problema como MDP

| Pieza | En Blackjack-v1 (`sab=True`) |
|---|---|
| Estados | (suma del jugador, carta visible de la banca, as utilizable). Ya son discretos: no hace falta discretizar. |
| Acciones | 0 = plantarse, 1 = pedir carta |
| Recompensa | +1 si se gana, 0 si se empata, −1 si se pierde; solo al final de la mano |
| Descuento | γ = 1: las manos son cortas y siempre terminan |
| Fin | La mano termina al plantarse o al pasarse de 21 |

## Archivos

| Archivo | Qué hace |
|---|---|
| `config.yaml` | Todos los hiperparámetros y semillas |
| `agentes.py` | Los agentes Monte Carlo, Q-learning y Expected SARSA (tabla Q + ε-greedy) y las políticas de referencia |
| `entrenar.py` | Bucle de entrenamiento, evaluación sin explorar y experimento final |
| `optima.py` | Política óptima con iteración de valores (referencia) |
| `barrido.py` | Barrido de hiperparámetros: 5 valores de α × 5 de exploración |
| `graficas.py` | Figuras y tabla final |
| `demo.py` | El agente entrenado jugando unas manos en la consola |
| `interfaz.py` | Ventana para ver jugar a cada agente: cartas, notas Q y decisión en cada paso |

Los resultados se guardan en `resultados/` (JSON y CSV), las tablas Q entrenadas en
`modelos/` y las figuras en `figuras/`.

## Instalación y uso

```bash
pip install -r requirements.txt

python entrenar.py --prueba q_learning   # una semilla, mostrando cómo aprende (~1 min)
                                         # (también monte_carlo o expected_sarsa)
python optima.py                         # política óptima
python barrido.py                        # barrido de hiperparámetros (30-60 min con 18 núcleos)
python entrenar.py                       # experimento final: 5 semillas por método (~3 min)
python graficas.py                       # figuras y tabla final
python demo.py --manos 5 --pausa 1       # el agente jugando
python interfaz.py                       # ventana para ver jugar a cada agente
```

Las semillas están fijadas en `config.yaml`, así que cada comando da siempre el mismo resultado.

## Resultados

Evaluación sin explorar (ε = 0), 5 semillas × 100 000 manos, las mismas manos para todas las
políticas. Hiperparámetros elegidos en el barrido: ε bajando de 1 a 0,05 durante todo el
entrenamiento (500 000 manos) y α = 0,01 para Monte Carlo y Q-learning y 0,03 para Expected
SARSA.

| Política | Retorno por mano | Victorias / empates / derrotas | Igual a la óptima | Manos hasta −0,06 |
|---|---|---|---|---|
| Aleatoria | −0,394 | 28,3 % / 4,1 % / 67,6 % | - | - |
| Plantarse con 17 | −0,076 | 41,1 % / 10,1 % / 48,8 % | - | - |
| Monte Carlo | −0,053 ± 0,002 | 43,1 % / 8,6 % / 48,3 % | 91,3 % | 294 000 |
| Q-learning | −0,046 ± 0,003 | 43,1 % / 9,1 % / 47,7 % | 93,5 % | 196 000 |
| Expected SARSA | −0,052 ± 0,003 | 43,0 % / 8,8 % / 48,2 % | 93,1 % | 246 000 |
| Óptima | −0,041 | 43,4 % / 9,1 % / 47,5 % | 100 % | - |

En Blackjack la banca siempre tiene ventaja, así que lo mejor posible es perder poco. Los tres
agentes superan con claridad a las políticas de referencia. Q-learning se acerca más a la
óptima y aprende más rápido. Expected SARSA queda al nivel de Monte Carlo en retorno, aunque
coincide con la óptima en casi tantos estados como Q-learning.

![Curvas de aprendizaje](figuras/curvas_aprendizaje.png)

![Barrido de hiperparámetros](figuras/barrido_hiperparametros.png)

![Políticas aprendidas](figuras/politicas_aprendidas.png)

## Referencias

- R. S. Sutton y A. G. Barto. *Reinforcement Learning: An Introduction*, 2.ª ed. MIT Press, 2018.
- C. J. Watkins y P. Dayan. Q-learning. *Machine Learning*, 8:279–292, 1992.
- H. van Seijen, H. van Hasselt, S. Whiteson y M. Wiering. A theoretical and empirical analysis
  of Expected Sarsa. *IEEE Symposium on Adaptive Dynamic Programming and Reinforcement
  Learning*, 2009.
- I. García-Ferreira. *Q-Learning y el aprendizaje por refuerzo: Teoría y práctica con Python*
  (vídeo). https://www.youtube.com/watch?v=Vyty4dbag4w
