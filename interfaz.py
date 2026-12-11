"""Ventana para ver jugar al agente entrenado (para la exposición y el vídeo).

Uso:
    python interfaz.py

Se elige el agente (Q-learning, Monte Carlo, Expected SARSA o la política óptima) y
se le ve jugar paso a paso: sus cartas, la carta visible de la banca, las notas Q de
cada acción y lo que decide. Juega sin explorar (ε = 0), igual que en la evaluación,
con las tablas Q guardadas en modelos/ y el mismo entorno del entrenamiento
(Blackjack-v1 con sab=True). Solo usa tkinter, que viene incluido con Python.

El entorno solo da el valor de cada carta (del 1 al 10). El palo y si un 10 se
dibuja como 10, J, Q o K se eligen al azar solo para que se vea como una baraja:
no cambian nada del juego.
"""
import random
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import numpy as np
from gymnasium.envs.toy_text.blackjack import sum_hand

from entrenar import crear_entorno

AGENTES = {          # nombre en pantalla -> fichero de modelos/ (sin la semilla)
    "Q-learning": "q_learning",
    "Monte Carlo": "monte_carlo",
    "Expected SARSA": "expected_sarsa",
    "Política óptima": "optima",
}
SEMILLA_MESA = 7     # semilla de las cartas; al cambiar de agente se vuelve a empezar
PLANTARSE, PEDIR = 0, 1
NOMBRE_ACCION = {PLANTARSE: "PLANTARSE", PEDIR: "PEDIR"}
PAUSAS_MS = {1: 1600, 2: 1100, 3: 700, 4: 350, 5: 120}   # velocidad de «Jugar solo»

# Colores
TAPETE, TAPETE_OSCURO = "#1f6f43", "#185a36"
CARTA, REVERSO, ROJO, NEGRO = "#fdfdfb", "#2a4d8f", "#c8102e", "#1b1b1b"
COLOR_ACCION = {PLANTARSE: "#e0a100", PEDIR: "#2a78d6"}
FUENTE = "Segoe UI"


def retornos_de_referencia():
    """Retorno de cada política en la evaluación final (resultados/tabla_final.csv)."""
    ruta = Path("resultados/tabla_final.csv")
    if not ruta.exists():
        return {}
    referencia = {}
    for linea in ruta.read_text(encoding="utf-8").splitlines()[1:]:
        politica, retorno = linea.split(",")[:2]
        referencia[politica] = retorno.replace(".", ",")
    referencia["Política óptima"] = referencia.get("Óptima", "")
    return referencia


def rectangulo_redondeado(lienzo, x1, y1, x2, y2, radio, **opciones):
    puntos = [x1 + radio, y1, x2 - radio, y1, x2, y1, x2, y1 + radio,
              x2, y2 - radio, x2, y2, x2 - radio, y2, x1 + radio, y2,
              x1, y2, x1, y2 - radio, x1, y1 + radio, x1, y1]
    return lienzo.create_polygon(puntos, smooth=True, **opciones)


class Interfaz:
    def __init__(self, raiz):
        self.raiz = raiz
        self.referencia = retornos_de_referencia()
        self.azar_dibujo = random.Random(0)   # solo para palos y figuras
        self.jugando_solo = False
        self.construir_ventana()
        self.cambiar_agente()

    # ------------------------------------------------------------------ ventana
    def construir_ventana(self):
        self.raiz.title("Blackjack: así juega el agente")
        self.raiz.configure(bg="#f4f4f2")
        self.raiz.resizable(False, False)

        self.mesa = tk.Canvas(self.raiz, width=640, height=500, bg=TAPETE,
                              highlightthickness=0)
        self.mesa.grid(row=0, column=0, padx=14, pady=14, sticky="n")

        panel = tk.Frame(self.raiz, bg="#f4f4f2")
        panel.grid(row=0, column=1, padx=(0, 14), pady=14, sticky="n")

        # Elección del agente
        caja = ttk.LabelFrame(panel, text=" Agente ", padding=8)
        caja.pack(fill="x")
        self.agente = tk.StringVar(value="Q-learning")
        for nombre in AGENTES:
            ttk.Radiobutton(caja, text=nombre, value=nombre, variable=self.agente,
                            command=self.cambiar_agente).pack(anchor="w")
        fila = tk.Frame(caja)
        fila.pack(anchor="w", pady=(6, 0))
        ttk.Label(fila, text="Semilla del entrenamiento:").pack(side="left")
        self.semilla = ttk.Combobox(fila, values=[0, 1, 2, 3, 4], width=3, state="readonly")
        self.semilla.set(0)
        self.semilla.bind("<<ComboboxSelected>>", lambda _: self.cambiar_agente())
        self.semilla.pack(side="left", padx=4)

        # Lo que ve y lo que piensa
        caja = ttk.LabelFrame(panel, text=" Lo que ve y lo que piensa ", padding=8)
        caja.pack(fill="x", pady=10)
        self.texto_estado = ttk.Label(caja, font=(FUENTE, 10))
        self.texto_estado.pack(anchor="w")
        self.notas = tk.Canvas(caja, width=300, height=118, bg="white",
                               highlightthickness=0)
        self.notas.pack(pady=(6, 0))

        # Botones
        caja = ttk.LabelFrame(panel, text=" Controles ", padding=8)
        caja.pack(fill="x")
        ttk.Button(caja, text="Siguiente jugada", command=self.pulsar_siguiente).pack(fill="x")
        self.boton_solo = ttk.Button(caja, text="▶  Jugar solo", command=self.alternar_solo)
        self.boton_solo.pack(fill="x", pady=4)
        fila = tk.Frame(caja)
        fila.pack(fill="x")
        ttk.Label(fila, text="Velocidad:").pack(side="left")
        self.velocidad = tk.IntVar(value=2)
        ttk.Scale(fila, from_=1, to=5, variable=self.velocidad,
                  command=lambda v: self.velocidad.set(round(float(v)))).pack(
            side="left", fill="x", expand=True, padx=4)
        ttk.Button(caja, text="Jugar 1000 manos de golpe",
                   command=lambda: self.jugar_muchas(1000)).pack(fill="x", pady=(4, 0))

        # Marcador
        caja = ttk.LabelFrame(panel, text=" Marcador ", padding=8)
        caja.pack(fill="x", pady=10)
        self.texto_marcador = ttk.Label(caja, font=(FUENTE, 10), justify="left", width=44)
        self.texto_marcador.pack(anchor="w")

    # ------------------------------------------------------------------ juego
    def cambiar_agente(self):
        """Carga la tabla Q del agente elegido y empieza de cero con las mismas cartas."""
        self.parar_solo()
        nombre = AGENTES[self.agente.get()]
        if nombre == "optima":
            self.semilla.configure(state="disabled")
            fichero = "modelos/optima.npy"
        else:
            self.semilla.configure(state="readonly")
            fichero = f"modelos/{nombre}_semilla{self.semilla.get()}.npy"
        self.q_table = np.load(fichero)

        self.entorno = crear_entorno(SEMILLA_MESA)
        self.juego = self.entorno.unwrapped   # para ver todas las cartas
        self.manos = self.balance = 0
        self.ganadas = self.empatadas = self.perdidas = 0
        self.mano_en_curso = False
        self.mensaje = "Pulsa «Siguiente jugada» para repartir"
        self.dibujar_mesa(revelar=False)
        self.dibujar_notas()
        self.actualizar_marcador()

    def pulsar_siguiente(self):
        self.parar_solo()
        self.siguiente()

    def siguiente(self):
        """Un paso: repartir una mano nueva o ejecutar la decisión que se está mostrando."""
        if not self.mano_en_curso:
            self.empezar_mano()
            return
        accion = self.decision
        self.estado, recompensa, terminado, _, _ = self.entorno.step(accion)
        if terminado:
            self.terminar_mano(accion, recompensa)
        else:
            self.completar_vista(self.vista_jugador, self.juego.player)
            self.mostrar_decision(f"Ha pedido carta: sale un {self.vista_jugador[-1][0]}")

    def empezar_mano(self):
        self.estado, _ = self.entorno.reset()
        self.vista_jugador, self.vista_banca = [], []
        self.mano_en_curso = True
        self.mostrar_decision(f"Mano {self.manos + 1}: se reparten las cartas")

    def mostrar_decision(self, que_ha_pasado):
        self.decision = int(np.argmax(self.q_table[self.estado]))   # voraz: ε = 0
        self.mensaje = f"{que_ha_pasado}\nVa a {NOMBRE_ACCION[self.decision]}"
        self.dibujar_mesa(revelar=False)
        self.dibujar_notas()

    def terminar_mano(self, accion, recompensa):
        self.mano_en_curso = False
        self.anotar(recompensa)
        jugador, banca = sum_hand(self.juego.player), sum_hand(self.juego.dealer)
        if accion == PEDIR:
            como = f"Pide y se pasa ({jugador})"
        elif banca > 21:
            como = f"Se planta con {jugador}; la banca se pasa ({banca})"
        else:
            como = f"Se planta con {jugador}; la banca hace {banca}"
        resultado = {1: "GANA  +1", 0: "EMPATA  0", -1: "PIERDE  −1"}[int(recompensa)]
        self.mensaje = f"{como}\n{resultado}"
        self.dibujar_mesa(revelar=True)
        self.dibujar_notas()
        self.actualizar_marcador()

    def anotar(self, recompensa):
        self.manos += 1
        self.balance += recompensa
        if recompensa > 0:
            self.ganadas += 1
        elif recompensa < 0:
            self.perdidas += 1
        else:
            self.empatadas += 1

    def jugar_muchas(self, n):
        """Juega n manos seguidas sin dibujarlas, para ver la media a largo plazo."""
        self.parar_solo()
        while self.mano_en_curso:              # primero se acaba la mano empezada
            self.siguiente()
        for _ in range(n):
            self.estado, _ = self.entorno.reset()
            terminado = False
            while not terminado:
                accion = int(np.argmax(self.q_table[self.estado]))
                self.estado, recompensa, terminado, _, _ = self.entorno.step(accion)
            self.anotar(recompensa)
        self.vista_jugador, self.vista_banca = [], []
        self.mensaje = f"{n} manos jugadas de golpe\n(se ve la última)"
        self.dibujar_mesa(revelar=True)
        self.estado = None
        self.dibujar_notas()
        self.actualizar_marcador()

    # ------------------------------------------------------------------ jugar solo
    def alternar_solo(self):
        if self.jugando_solo:
            self.parar_solo()
        else:
            self.jugando_solo = True
            self.boton_solo.configure(text="❚❚  Pausa")
            self.bucle_solo()

    def parar_solo(self):
        self.jugando_solo = False
        if hasattr(self, "boton_solo"):
            self.boton_solo.configure(text="▶  Jugar solo")

    def bucle_solo(self):
        if not self.jugando_solo:
            return
        self.siguiente()
        pausa = PAUSAS_MS[self.velocidad.get()]
        if not self.mano_en_curso:            # al acabar una mano, algo más de pausa
            pausa = int(pausa * 1.8)
        self.raiz.after(pausa, self.bucle_solo)

    # ------------------------------------------------------------------ dibujo
    def vista_de(self, valor):
        """Cómo se dibuja una carta: (texto, palo). Solo decorativo."""
        palo = self.azar_dibujo.choice("♠♥♦♣")
        if valor == 1:
            return "A", palo
        if valor == 10:
            return self.azar_dibujo.choice(["10", "J", "Q", "K"]), palo
        return str(valor), palo

    def completar_vista(self, vista, mano):
        while len(vista) < len(mano):
            vista.append(self.vista_de(mano[len(vista)]))

    def dibujar_carta(self, x, y, texto, palo, oculta=False):
        m = self.mesa
        rectangulo_redondeado(m, x + 4, y + 4, x + 78, y + 112, 10, fill=TAPETE_OSCURO)
        if oculta:
            rectangulo_redondeado(m, x, y, x + 74, y + 108, 10, fill=REVERSO, outline="white")
            m.create_rectangle(x + 8, y + 8, x + 66, y + 100, outline="#7f9fd6")
            m.create_text(x + 37, y + 54, text="?", fill="#c9d7f0", font=(FUENTE, 26, "bold"))
            return
        color = ROJO if palo in "♥♦" else NEGRO
        rectangulo_redondeado(m, x, y, x + 74, y + 108, 10, fill=CARTA, outline="#d0d0cc")
        m.create_text(x + 8, y + 6, text=texto, anchor="nw", fill=color, font=(FUENTE, 13, "bold"))
        m.create_text(x + 37, y + 58, text=palo, fill=color, font=(FUENTE, 30))
        m.create_text(x + 66, y + 102, text=texto, anchor="se", fill=color,
                      font=(FUENTE, 13, "bold"))

    def dibujar_fila(self, vista, y, ocultar_segunda=False):
        paso = 84 if len(vista) <= 7 else (600 - 74) / (len(vista) - 1)   # se solapan si no caben
        x = 320 - ((len(vista) - 1) * paso + 74) / 2
        for i, (texto, palo) in enumerate(vista):
            self.dibujar_carta(x + i * paso, y, texto, palo, oculta=ocultar_segunda and i == 1)

    def dibujar_mesa(self, revelar):
        m = self.mesa
        m.delete("all")
        m.create_text(320, 22, text="BANCA", fill="white", font=(FUENTE, 12, "bold"))
        m.create_text(320, 478, text="AGENTE", fill="white", font=(FUENTE, 12, "bold"))
        rectangulo_redondeado(m, 70, 198, 570, 300, 16, fill=TAPETE_OSCURO)
        m.create_text(320, 249, text=self.mensaje, fill="white", justify="center",
                      font=(FUENTE, 15, "bold"))

        if not hasattr(self, "vista_jugador") or self.manos == 0 and not self.mano_en_curso:
            return
        self.completar_vista(self.vista_banca, self.juego.dealer)
        self.completar_vista(self.vista_jugador, self.juego.player)

        self.dibujar_fila(self.vista_banca, 42, ocultar_segunda=not revelar)
        if revelar:
            texto_banca = f"Suma de la banca: {sum_hand(self.juego.dealer)}"
        else:
            texto_banca = f"La banca enseña: {self.vista_banca[0][0]}  (la otra está boca abajo)"
        m.create_text(320, 172, text=texto_banca, fill="#e6f2ea", font=(FUENTE, 11))

        self.dibujar_fila(self.vista_jugador, 342)
        suma = sum_hand(self.juego.player)
        as_util = " (as utilizable: cuenta como 11)" if 1 in self.juego.player and \
            sum(self.juego.player) + 10 <= 21 else ""
        m.create_text(320, 322, text=f"Suma del agente: {suma}{as_util}", fill="#e6f2ea",
                      font=(FUENTE, 11))

    def dibujar_notas(self):
        """Las dos notas Q del estado actual como barras, de −1 a +1."""
        c = self.notas
        c.delete("all")
        if not self.mano_en_curso or self.estado is None:
            self.texto_estado.configure(text="Estado: (esperando una mano)")
            c.create_text(150, 59, text="Aquí se verán las notas Q\nde pedir y de plantarse",
                          fill="#888", justify="center", font=(FUENTE, 10))
            return
        suma, banca, as_util = self.estado
        self.texto_estado.configure(
            text=f"Estado: (suma {suma}, banca {'A' if banca == 1 else banca}, "
                 f"as {'sí' if as_util else 'no'})")
        x0, ancho = 150, 120                        # el 0 en el centro; ±1 en los bordes
        c.create_line(x0, 8, x0, 98, fill="#bbb")
        c.create_text(x0 - ancho, 108, text="−1", fill="#888", font=(FUENTE, 8))
        c.create_text(x0, 108, text="0", fill="#888", font=(FUENTE, 8))
        c.create_text(x0 + ancho, 108, text="+1", fill="#888", font=(FUENTE, 8))
        for fila, accion in enumerate((PLANTARSE, PEDIR)):
            q = float(self.q_table[self.estado][accion])
            y = 16 + fila * 44
            elegida = accion == self.decision
            x1 = x0 + max(-1.0, min(1.0, q)) * ancho
            c.create_rectangle(min(x0, x1), y + 12, max(x0, x1), y + 30,
                               fill=COLOR_ACCION[accion] if elegida else "#cfd6de", width=0)
            etiqueta = f"Q({NOMBRE_ACCION[accion].lower()}) = {q:+.2f}"
            if elegida:
                etiqueta += "   ← la mayor"
            c.create_text(6, y, text=etiqueta, anchor="w", fill="#222",
                          font=(FUENTE, 9, "bold" if elegida else "normal"))

    def actualizar_marcador(self):
        n = self.manos
        if n == 0:
            texto = "Todavía no ha jugado ninguna mano."
        else:
            texto = (f"Manos jugadas: {n}\n"
                     f"Gana {100 * self.ganadas / n:.1f} %  ·  "
                     f"empata {100 * self.empatadas / n:.1f} %  ·  "
                     f"pierde {100 * self.perdidas / n:.1f} %\n"
                     f"Balance: {self.balance:+.0f}   "
                     f"retorno medio: {self.balance / n:+.3f} por mano".replace(".", ","))
        referencia = self.referencia.get(self.agente.get())
        if referencia:
            texto += f"\n\nEn la evaluación final (100 000 manos × 5 semillas):\n{referencia} por mano"
        texto += "\nJuega sin explorar (ε = 0): elige la mayor Q."
        self.texto_marcador.configure(text=texto)


def main():
    raiz = tk.Tk()
    Interfaz(raiz)
    raiz.mainloop()


if __name__ == "__main__":
    main()
