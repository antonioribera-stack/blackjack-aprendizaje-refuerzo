"""El agente entrenado jugando unas manos en la consola (para el vídeo de la exposición).

Uso:
    python demo.py
    python demo.py --modelo modelos/monte_carlo_semilla0.npy --manos 10 --pausa 1.5
"""
import argparse
import time

import numpy as np

from entrenar import crear_entorno

RESULTADO = {1.0: "GANA", 0.0: "EMPATA", -1.0: "PIERDE"}


def cartas(mano):
    return " ".join("A" if c == 1 else str(c) for c in mano)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", default="modelos/q_learning_semilla0.npy")
    parser.add_argument("--manos", type=int, default=5)
    parser.add_argument("--pausa", type=float, default=0.0, help="segundos entre jugadas")
    args = parser.parse_args()

    q_table = np.load(args.modelo)
    entorno = crear_entorno(semilla=7)
    juego = entorno.unwrapped        # para poder ver las cartas del jugador y de la banca
    balance = 0.0

    for numero in range(1, args.manos + 1):
        estado, _ = entorno.reset()
        print(f"\n=== Mano {numero} ===   La banca enseña: {cartas(juego.dealer[:1])}")
        terminado = False
        while not terminado:
            q_plantarse, q_pedir = q_table[estado]
            accion = int(np.argmax(q_table[estado]))
            print(f"Jugador: {cartas(juego.player)} (suma {estado[0]})   "
                  f"Q(plantarse) = {q_plantarse:+.2f}   Q(pedir) = {q_pedir:+.2f}   "
                  f"-> {'PIDE' if accion == 1 else 'SE PLANTA'}")
            time.sleep(args.pausa)
            estado, recompensa, terminado, _, _ = entorno.step(accion)
        if sum(juego.player) > 21:
            print(f"Jugador: {cartas(juego.player)} -> se pasa de 21 y PIERDE")
        else:
            print(f"Banca: {cartas(juego.dealer)} -> el jugador {RESULTADO[recompensa]}")
        balance += recompensa
        time.sleep(args.pausa)

    print(f"\nBalance tras {args.manos} manos: {balance:+.0f}")


if __name__ == "__main__":
    main()
